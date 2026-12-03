import copy
import io
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from experiments import cross_site_naps_confirmation as confirmation
from experiments import cross_site_naps_data as data
from experiments import cross_site_naps_fit as study
from experiments import cross_site_naps_replay as replay
from experiments import cross_site_naps_screen as screen


OUTPUT = Path(__file__).parent / "results" / "cross_site_naps_confirmation_checks.json"


def must_reject(operation, exception, fragment):
    try:
        operation()
    except exception as error:
        if fragment not in str(error):
            raise AssertionError(str(error)) from error
        return True
    raise AssertionError(f"expected rejection containing {fragment}")


def check_lock(directory):
    fixture_path = directory / "committed_lock.json"
    bytes_payload = b'{"schema":"invented","source_commit":"source"}\n'
    fixture_path.write_bytes(bytes_payload)
    source_files = {"sources": set(), "receipts": set(), "checkpoints": set(), "calibrations": set()}
    committed = json.loads(bytes_payload) | {name: {} for name in source_files}
    bytes_payload = json.dumps(committed).encode()
    fixture_path.write_bytes(bytes_payload)

    def invented_git(command):
        if command[0] == "show":
            return bytes_payload
        if command[0] == "log":
            return b"evaluation\n"
        assert command == ("merge-base", "--is-ancestor", "source", "evaluation")
        return b""

    with patch.object(confirmation, "LOCK", fixture_path), patch.object(confirmation, "relative", lambda path: path.name), \
            patch.object(confirmation, "git", invented_git), patch.object(confirmation, "design", lambda: {"schema": "invented"}), \
            patch.object(confirmation, "required_paths", lambda commit: source_files), \
            patch.object(confirmation, "text_hashes_from_git", lambda commit, paths: {}):
        locked = confirmation.verify_lock()
        assert locked["lock_commit"] == "evaluation" and locked["lock_sha256"] == confirmation.sha(bytes_payload)
        fixture_path.write_bytes(bytes_payload + b" ")
        changed = must_reject(confirmation.verify_lock, ValueError, "differs from the committed lock")
        fixture_path.write_bytes(bytes_payload)
        with patch.object(confirmation, "required_paths", lambda commit: source_files | {"checkpoints": {"absent.pt"}}):
            missing = must_reject(confirmation.verify_lock, ValueError, "registered checkpoints")
    return {"verifies_matching_commit_identity": True, "rejects_local_lock_drift": changed, "rejects_missing_checkpoint": missing}


def check_release(directory):
    path = directory / "one_shot" / "claim.json"
    lock = {"source_commit": "source", "lock_commit": "commit", "eligibility_sha256": "receipt", "lock_sha256": "lock",
            "prospective_year": 2024}
    manifest = {"cells": {"future_seen": [[2024, ["fixture-visible"]]], "future_unseen": [[2024, ["fixture-unseen"]]]},
                "all_four_channel_eligible_site_years": {"2024": {"fixture-visible": {}, "fixture-unseen": {}}},
                "complete_window_counts": {cell: {str(length): 1 for length in screen.LENGTHS} for cell in data.FUTURE_CELLS}}

    def invented_reader(year, sites, receipt):
        assert path.is_file() and year == 2024 and sites == ["fixture-unseen", "fixture-visible"] and receipt is manifest
        assert json.loads(path.read_bytes()) == {key: lock[key] for key in ("source_commit", "lock_commit", "lock_sha256")}
        return {}

    with patch.object(confirmation, "CLAIM", path), patch.object(data, "receipt", lambda: (manifest, "receipt")), \
            patch.object(data, "_selected_values", side_effect=invented_reader) as reader, \
            patch.object(data, "assemble_cell", lambda annual, intervals, receipt, length: {"windows": [length]}):
        with patch.object(confirmation, "verify_lock", return_value={}):
            mismatch = must_reject(lambda: confirmation._release_2024(lock), ValueError, "lock changed")
            assert not path.exists() and not reader.called
        with patch.object(confirmation, "verify_lock", return_value=lock):
            cohorts, reload = confirmation._release_2024(lock)
            assert reload is manifest and set(cohorts) == set(screen.LENGTHS)
            duplicate = must_reject(lambda: confirmation._release_2024(lock), FileExistsError, "claim.json")
            assert reader.call_count == 1
    return {"lock_mismatch_rejected_before_claim_and_reader": mismatch, "exclusive_claim_before_reader": True,
            "second_release_rejected": duplicate}


def check_physical_score(directory):
    torch.manual_seed(51206)
    torch.set_num_threads(2)
    generator = torch.Generator().manual_seed(12037)
    raw = torch.randn((32, 8, study.FEATURES), dtype=torch.float64, generator=generator).mul_(2).add_(0.5)
    chart, prior = study.restore_calibration(study.fit_calibration(raw))
    prior = prior.float()
    arm = study.MODEL
    path = directory / "invented_checkpoint.pt"
    model = study.build(arm)
    torch.save(model.state_dict(), path)
    scorer = confirmation.PhysicalScore(path, arm, chart, prior, "cpu", confirmation.sha(path.read_bytes()))
    value = data.jitter(raw[:4], 51021)
    with torch.no_grad():
        latent, encoded_logdet = model.inverse(chart.forward(value)[0].float())
        direct = prior.log_density(latent).double() + encoded_logdet.double() + chart.forward(value)[1]
        difference = float((scorer.score(value) - direct).abs().max())
    closure = confirmation.checked_closure(scorer, value)
    tamper = must_reject(lambda: confirmation.PhysicalScore(path, arm, chart, prior, "cpu", "bad"), ValueError, "committed lock")
    assert difference <= 1e-12 and closure["closure_pass"]
    return {"physical_log_density_max_difference": difference, "closure": closure, "rejects_bad_checkpoint_bytes": tamper}


def check_archive_replay():
    year = 2024
    start = np.datetime64("2024-01-01T00", "h")
    end = np.datetime64("2025-01-01T00", "h")
    hours = int((end - start).astype(np.int64))
    fit, unseen = ["fixture-seen"], ["fixture-a", "fixture-b"]
    sites = fit + unseen
    masks = {site: np.ones(hours, dtype=bool) for site in sites}
    masks[unseen[0]][300:650] = False
    masks[unseen[1]][-850:-2] = False
    manifest = {"cells": {"future_seen": [[year, fit]], "future_unseen": [[year, unseen]]},
                "station_selections": {"future_unseen": unseen},
                "selected_site_metadata": {site: {"province": f"fixture{index}"} for index, site in enumerate(sites)},
                "eligibility_floors": {"primary_windows": 36, "occupied_months": 10, "windows_per_quarter": 4},
                "all_four_channel_eligible_site_years": {str(year): {site: {"windows": {str(length): screen.get_window_counts(
                    masks[site], year, length) for length in screen.LENGTHS}} for site in sites}}, "complete_window_counts": {}}
    rng = np.random.default_rng(7441)
    profiles, archive = {}, {}
    for length in screen.LENGTHS:
        origin = int((start - screen.ANCHOR).astype(np.int64))
        lattice = np.arange((-origin) % length, hours - length + 1, length)
        profiles[str(length)] = {}
        for cell, (_, selected) in ((cell, intervals[0]) for cell, intervals in manifest["cells"].items()):
            offsets = [(int(offset), site) for site in selected for offset in lattice if masks[site][offset:offset + length].all()]
            ordering = sorted(offsets)
            times = start + np.asarray([offset for offset, _ in ordering]).astype("timedelta64[h]")
            names = np.asarray([name for _, name in ordering])
            months = times.astype("datetime64[M]").astype(str)
            manifest["complete_window_counts"].setdefault(cell, {})[str(length)] = len(ordering)
            cohort = {"start": times, "station": names, "months": months}
            meta = {"start": times.astype(str).tolist(), "station": names.tolist(), "months": months.tolist(),
                    "closure_positions": confirmation.spaced_windows(cohort).tolist(), "jitter_seed": data.EVALUATION_JITTER[cell],
                    "raw_sha256_le_f64": "0" * 64, "jittered_sha256_le_f64": "1" * 64}
            cell_values, closures, summaries = {}, {}, {}
            for budget in study.BUDGETS:
                noise = rng.normal(1.0, 0.01, size=(len(study.SEEDS), len(names)))
                by_arm = {arm: noise + 0.001 * index + rng.normal(0, 1e-4, size=noise.shape)
                          for index, arm in enumerate(study.MODELS)}
                summaries[budget] = study.architecture.compare_cell(by_arm, cohort)
                summaries[budget]["province_sensitivity"] = confirmation.province_sensitivity(by_arm, names, manifest)
                for arm, scores in by_arm.items():
                    for seed, row in zip(study.SEEDS, scores, strict=True):
                        key = confirmation.score_key(length, cell, budget, arm, seed)
                        cell_values[key] = -row * (length * study.FEATURES)
                        closures[key] = {"physical_relative": 1e-5, "latent_absolute": 2e-6, "calibrated_absolute": 3e-6,
                                         "physical_logdet": 2e-5, "latent_logdet": 1e-5, "closure_pass": True}
            profiles[str(length)][cell] = {"metadata": meta, "summaries": summaries, "closures": closures,
                                           "log_density_hashes": {key: confirmation.array_sha(value) for key, value in cell_values.items()}}
            archive.update(cell_values)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **archive)
    payload = buffer.getvalue()
    lock, design = {"fixture": "committed"}, {"fixture": "invented"}
    record = {"design": design, "provenance": lock, "log_density_archive_sha256": confirmation.sha(payload),
              "lengths": profiles, "decision": confirmation.decide(profiles, manifest)}
    checked = replay.replay(record, payload, lock, manifest, design)
    assert checked["decision"]["passes_all_primary"] and checked["checked_log_density_arrays"] == 120
    altered = copy.deepcopy(record)
    altered["lengths"]["64"]["future_unseen"]["metadata"]["start"][0] = "2023-12-31T23"
    chronology = must_reject(lambda: replay.replay(altered, payload, lock, manifest, design), ValueError, "UTC geometry")
    tamper = must_reject(lambda: replay.replay(record, payload + b"changed", lock, manifest, design), ValueError, "density archive")
    return {"replayed_paired_score_arrays": checked["checked_log_density_arrays"], "registered_decision_reproduced": True,
            "wrong_chronology_rejected": chronology, "changed_archive_rejected": tamper}


def main():
    with tempfile.TemporaryDirectory() as name:
        directory = Path(name)
        result = {"git_lock_fixture": check_lock(directory), "one_shot_fixture": check_release(directory),
                  "physical_scorer_fixture": check_physical_score(directory), "archive_fixture": check_archive_replay(),
                  "physical_data_scope": "invented values only; no ECCC prospective decoding"}
    study.write(OUTPUT, result)
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
