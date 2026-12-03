import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch

from experiments import uci_electricity_data as data
from experiments.uci_electricity_release import load_confirmation


def _write_archive(path, withheld):
    with ZipFile(path, "w") as archive:
        leading = b'"";"MT_001";"MT_002"\n"2013-12-31 23:45:00";700,0;800,0\n'
        archive.writestr(data.MEMBER, leading + withheld)


def _fixture(cache):
    origin = np.datetime64(data.HOLD_FROM, "h")
    offset = int((origin - data.ANCHOR).astype(np.int64))
    start = origin + np.timedelta64((-offset) % data.LENGTHS[0], "h")
    raw = [b'"2014-01-01 00:00:00";900,0;999,0\n']
    for quarter in range(data.LENGTHS[0] * 4):
        end = start + np.timedelta64(15 * (quarter + 1), "m")
        stamp = np.datetime_as_string(end, unit="s").replace("T", " ")
        raw.append(f'"{stamp}";{20 + quarter % 4},0;{40 + quarter % 4},0\n'.encode("ascii"))
    raw.append(b'"2015-01-01 00:00:00";-900,0;-999,0\n')
    held = b"".join(raw)
    source = cache / data.ARCHIVE
    _write_archive(source, held)
    receipt = {"dataset": data.DATASET, "source_url": data.URL, "member": data.MEMBER,
               "archive_sha256": data._file_sha256(source), "archive_bytes": source.stat().st_size,
               "confirmation_intended": [data.HOLD_FROM, data.HOLD_UNTIL], "evaluated_lengths": list(data.LENGTHS),
               "panel": {"selected_meters": ["MT_002", "MT_001"], "selected_median_training_kw": [9.5, 3.75]},
               "partitions": {"confirmation": {"raw_rows": len(raw), "first_raw_label": "2014-01-01 00:00:00",
                                                "last_raw_label": "2015-01-01 00:00:00",
                                                "raw_line_sha256": hashlib.sha256(held).hexdigest()}}}
    return start, source, held, receipt


def main():
    with TemporaryDirectory() as directory:
        cache = Path(directory)
        manifest_path = cache / "eligibility.json"
        with patch.object(data, "OUTPUT", manifest_path):
            try:
                load_confirmation(verify_lock=lambda: False, cache=cache)
            except PermissionError:
                pass
            else:
                raise AssertionError("an unapproved call must stop before any file read")
            start, source, held, receipt = _fixture(cache)
            manifest_path.write_text(json.dumps(receipt), encoding="utf-8")
            for length in data.LENGTHS:
                cohort, checked = load_confirmation(verify_lock=lambda: {"invented_lock": True}, cache=cache, length=length)
                expected_count = data.LENGTHS[0] // length
                assert cohort["windows"].shape == (expected_count, length, 2)
                assert torch.equal(cohort["windows"], torch.tensor((41.5, 21.5)).expand(expected_count, length, 2))
                assert cohort["pair_ids"].tolist() == ["MT_002/MT_001"] * expected_count
                np.testing.assert_array_equal(cohort["median_training_kw"], [[9.5, 3.75]])
                assert cohort["starts_local"][0] == start
                assert checked["verified_before_decoding"] == receipt["partitions"]["confirmation"]
                assert checked["hourly_parsing"]["raw_boundary_rows_embargoed"] == 2
                assert set(cache.iterdir()) == {manifest_path, source}
            tampered = held.replace(b";20,0;40,0", b";\xff;40,0", 1)
            _write_archive(source, tampered)
            receipt.update(archive_sha256=data._file_sha256(source), archive_bytes=source.stat().st_size)
            manifest_path.write_text(json.dumps(receipt), encoding="utf-8")
            try:
                load_confirmation(verify_lock=lambda: {"invented_lock": True}, cache=cache)
            except ValueError as outcome:
                assert "differs before parsing" in str(outcome)
            else:
                raise AssertionError("corrupted held bytes passed their original digest")
    print("Invented UCI release fixture passed authorization, pre-decode digest, boundaries, frozen panel and both lengths")


if __name__ == "__main__":
    main()
