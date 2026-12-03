import csv
import hashlib
import io
import json
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch

from experiments import cross_site_prsa_data as study
from experiments import cross_site_prsa_release as release
from src.evaluators.mathematics import jacobian


def aligned(label, length):
    hours = study.hour_index(label)
    return hours + (-hours) % length


def fixture_member(site, length):
    origin = datetime.fromisoformat(study.ANCHOR)
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(study.FIELDS)
    if site not in study.FIT_SITES:
        stream.write("1,2013,3,1,0,unreadable excluded concentration\n")
    starts = [aligned(study.DEVELOPMENT_START, length), aligned(study.RESERVE_START, length)]
    if site in study.FIT_SITES:
        starts.insert(0, 0)
    for start in starts:
        for offset in range(length):
            stamp = origin + timedelta(hours=start + offset)
            writer.writerow([1, stamp.year, stamp.month, stamp.day, stamp.hour, 20, 25, 30, 40, 100, 50,
                             8, 999, 2, 0, "N", 1, site])
    return stream.getvalue().encode("ascii")


def build_fixture(path, length):
    nested = io.BytesIO()
    sites = {*study.FIT_SITES, *study.UNSEEN_DEVELOPMENT_SITES, *study.RESERVE_SITES}
    with ZipFile(nested, "w") as archive:
        for site in sorted(sites):
            archive.writestr(study.MEMBER_STEM + site + study.MEMBER_SUFFIX, fixture_member(site, length))
    with ZipFile(path, "w") as archive:
        archive.writestr(study.INNER_ARCHIVE, nested.getvalue())
        archive.writestr("test.csv", "not the declared station archive")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_routing(path, length):
    archive_path = path / "invented.zip"
    receipt = path / "eligibility.json"
    digest = build_fixture(archive_path, length)
    opened = []
    original_open = ZipFile.open

    def observe(archive, name, mode="r", pwd=None, *, force_zip64=False):
        opened.append(name.filename if hasattr(name, "filename") else name)
        return original_open(archive, name, mode, pwd, force_zip64=force_zip64)

    with patch.object(study, "SOURCE_SHA256", digest), patch.object(study, "LENGTHS", (length,)):
        with patch.object(ZipFile, "open", observe):
            audit = study.screen(archive_path)
        assert all(not any(site in entry for entry in opened) for site in study.RESERVE_SITES)
        assert not any(entry == "test.csv" for entry in opened)
        expected = {"train": len(study.FIT_SITES), "development_seen": len(study.FIT_SITES),
                    "development_unseen": len(study.UNSEEN_DEVELOPMENT_SITES)}
        counts = {name: cell["eligible_windows"] for name, cell in audit["results"][length]["cells"].items()}
        assert counts == expected
        receipt.write_text(json.dumps(audit), encoding="utf-8")
        try:
            release.load_prospective(verify_lock=lambda: True, length=length, cache=path / "absent.zip",
                                     receipt=path / "absent.json")
        except PermissionError:
            pass
        else:
            raise AssertionError("an unverified truthy callback opened the release")
        locked = release.release_scope() | {"eligibility_sha256": hashlib.sha256(receipt.read_bytes()).hexdigest()}
        try:
            release.load_prospective(verify_lock=lambda: locked | {"eligibility_sha256": "0" * 64},
                                     length=length, cache=path / "absent.zip", receipt=receipt)
        except ValueError as error:
            assert "eligibility receipt" in str(error)
        else:
            raise AssertionError("the altered receipt passed the release")
        prospective, evidence = release.load_prospective(verify_lock=lambda: locked, length=length,
                                                         cache=archive_path, receipt=receipt)
        for name, (_, _, sites) in study.RESERVE_PARTS.items():
            state = prospective[name]["windows"]
            assert state.shape == (len(sites), length, 4)
            assert torch.equal(state, torch.tensor([20, 30, 40, 50], dtype=state.dtype).expand_as(state))
            assert set(prospective[name]["station"]) == set(sites)
        assert evidence["same_period_common_start_count"] == 1
        assert all(evidence["site_raw_lines"][site]["hash_matches_prelock_routing"] for site in study.FIT_SITES)
        assert all(not evidence["site_raw_lines"][site]["hash_matches_prelock_routing"] for site in study.RESERVE_SITES)
    return counts


def check_chart():
    source = torch.tensor([[0.0, -0.5, 20, 5], [4, 200, -0.25, 65], [9, 0.0, 10, 0.2]], dtype=torch.float64)
    chart = study.PhysicalConcentrationChart([12, 4, 21, 31])
    y = torch.tensor([[0.5, 2.0, 3.0, -0.1], [1.0, 0, 0, 2.0], [1.0, 4.0, -0.2, 0.0]], dtype=torch.float64)
    encoded, ld = chart.forward(source)
    closed, ild = chart.inverse(encoded)
    latent, other = chart.inverse(y)
    independent, opposite = chart.forward(latent)
    df = jacobian(chart.forward, source)
    di = jacobian(chart.inverse, y)
    det_error = max(float((torch.linalg.slogdet(df).logabsdet - ld).abs()),
                    float((torch.linalg.slogdet(di).logabsdet - other).abs()))
    assert det_error < 2e-14 and torch.allclose(closed, source) and torch.allclose(independent, y)
    assert float((ld + ild).abs()) < 2e-14 and float((other + opposite).abs()) < 2e-14
    jittered = study.jitter(source, study.TRAIN_JITTER_SEEDS[0])
    assert torch.equal(jittered, study.jitter(source, study.TRAIN_JITTER_SEEDS[0]))
    assert float((jittered - source).abs().max()) <= study.JITTER_HALF_WIDTH
    assert np.isfinite(jittered.numpy()).all()
    return det_error


def run():
    with TemporaryDirectory() as work:
        counts = check_routing(Path(work), study.LENGTHS[0])
    print({"invented_open_cell_windows": counts, "fp64_chart_logdet_ad_error": check_chart()})


if __name__ == "__main__":
    run()
