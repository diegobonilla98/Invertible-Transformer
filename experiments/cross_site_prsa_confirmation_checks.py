import copy
import hashlib
import io
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from experiments import cross_site_prsa_confirmation as confirmation
from experiments import cross_site_prsa_data as data
from experiments import cross_site_prsa_fit as study
from experiments import cross_site_prsa_replay as replay


def must_fail(operation, category, fragment):
    try:
        operation()
    except category as error:
        assert fragment in str(error), error
    else:
        raise AssertionError(f"the invented verifier accepted {fragment}")


def verify_invented_lock(root):
    local = {"fit.py": b"frozen fit\n", "eligible.json": b'{"frozen": true}\n',
             "model.pt": b"opaque model bytes", "calibration.pt": b"opaque calibration bytes"}
    for path, body in local.items():
        (root / path).write_bytes(body)
    paths = {"sources": {"fit.py"}, "receipts": {"eligible.json"}, "checkpoints": {"model.pt"},
             "calibrations": {"calibration.pt"}}
    fit_commit, lock_commit = "1" * 40, "2" * 40
    lock_file = root / "lock.json"
    written = [None]
    record = confirmation.design() | {"source_commit": fit_commit, "eligibility_sha256": confirmation.sha(local["eligible.json"])}
    for kind, members in paths.items():
        record[kind] = {file: confirmation.sha(local[file]) for file in members}

    def publish(value):
        body = json.dumps(value, sort_keys=True).encode("utf-8")
        written[0] = body
        lock_file.write_bytes(body)

    def frozen_git(command, input_data=None):
        if command == ("show", "HEAD:lock.json"):
            if written[0] is None:
                raise subprocess.CalledProcessError(128, command, stderr=b"uncommitted")
            return written[0]
        if command == ("log", "-1", "--format=%H", "--", "lock.json"):
            return lock_commit.encode("ascii")
        if command == ("merge-base", "--is-ancestor", fit_commit, lock_commit):
            return b""
        if command == ("cat-file", "--batch"):
            requests = input_data.decode("ascii").splitlines()
            contents = [local[entry.removeprefix(fit_commit + ":")] for entry in requests]
            return b"".join(f"{fit_commit} blob {len(body)}\n".encode("ascii") + body + b"\n" for body in contents)
        raise AssertionError(command)

    with patch.object(confirmation, "LOCK", lock_file), patch.object(study, "ROOT", root), patch.object(
        data, "OUTPUT", root / "eligible.json"
    ), patch.object(confirmation, "git", frozen_git), patch.object(confirmation, "required_paths", return_value=paths):
        lock_file.write_text(json.dumps(record), encoding="utf-8")
        must_fail(confirmation.verify_lock, subprocess.CalledProcessError, "128")
        publish(record)
        verified = confirmation.verify_lock()
        assert verified["lock_commit"] == lock_commit
        incomplete = copy.deepcopy(record)
        incomplete["checkpoints"].clear()
        publish(incomplete)
        must_fail(confirmation.verify_lock, ValueError, "complete registered checkpoints")
        publish(record)
        (root / "model.pt").write_bytes(b"edited")
        must_fail(confirmation.verify_lock, ValueError, "differ from their prospective lock")
        (root / "model.pt").write_bytes(local["model.pt"])
        inserted = copy.deepcopy(record)
        inserted["sources"]["fit.py"] = confirmation.sha(b"edited\n")
        (root / "fit.py").write_bytes(b"edited\n")
        publish(inserted)
        must_fail(confirmation.verify_lock, ValueError, "fitted Git blobs")
        (root / "fit.py").write_bytes(local["fit.py"])
        publish(record | {"minimum_site_windows": 1})
        must_fail(confirmation.verify_lock, ValueError, "prospective design")
        publish(record | {"eligibility_sha256": "0" * 64})
        must_fail(confirmation.verify_lock, ValueError, "raw eligibility receipt")
    return verified


def synthetic_cell(cell, length):
    start, end, sites = data.RESERVE_PARTS[cell]
    months = np.arange(np.datetime64(start, "M"), np.datetime64(end, "M"), np.timedelta64(1, "M"))
    keys = []
    for position, month in enumerate(months):
        index = data.hour_index(str(month) + "-01T00")
        index += (-index) % length
        for offset in range(3):
            hour = np.datetime64(data.ANCHOR, "h") + np.timedelta64(index + offset * length, "h")
            keys.extend((hour, site) for j, site in enumerate(sites) if offset != 2 or (j + position) % 2 == 0)
    timestamps = np.asarray([row[0] for row in keys])
    names = np.asarray([row[1] for row in keys])
    cohort = {"start": timestamps, "station": names, "months": timestamps.astype("datetime64[M]").astype(str)}
    metadata = {"start": timestamps.astype(str).tolist(), "station": names.tolist(), "months": cohort["months"].tolist(),
                "closure_positions": confirmation.spaced_windows(cohort).tolist(), "jitter_seed": data.FUTURE_JITTER_SEEDS[cell],
                "raw_sha256_le_f64": "3" * 64, "jittered_sha256_le_f64": "4" * 64}
    source = np.sin(np.arange(len(keys))) / 25 + 2.5
    snapshots, summaries, closure, digests = {}, {}, {}, {}
    for budget in study.BUDGETS:
        one_budget = {}
        for arm_index, name in enumerate(study.MODELS):
            models = []
            for seed_index, seed in enumerate(study.SEEDS):
                loss = source + seed_index / 100 + arm_index * np.cos(np.arange(len(keys)) / 11) / 1000
                key = confirmation.score_key(length, cell, budget, name, seed)
                physical = -loss * (length * study.FEATURES)
                snapshots[key] = physical
                digests[key] = confirmation.array_sha(physical)
                closure[key] = {"physical_relative": 1e-6, "latent_absolute": 1e-6, "physical_logdet": 1e-5,
                                "latent_logdet": 1e-5, "closure_pass": True}
                models.append(loss)
            one_budget[name] = np.stack(models)
        summaries[budget] = study.compare_cell(one_budget, cohort)
    eligibility = {"eligible_windows": len(timestamps), "distinct_time_blocks": len(np.unique(timestamps)),
                   "per_site": {site: {"eligible_windows": int((names == site).sum())} for site in sites}}
    return {"metadata": metadata, "summaries": summaries, "closures": closure, "log_density_hashes": digests}, snapshots, eligibility


def verify_invented_replay(verified):
    nested, bundled = {}, {}
    for length in data.LENGTHS:
        cells, eligible = {}, {}
        for cell in data.RESERVE_PARTS:
            data_cell, snapshots, eligibility = synthetic_cell(cell, length)
            cells[cell], eligible[cell] = data_cell, eligibility
            bundled.update(snapshots)
        seen = set(cells["future_seen"]["metadata"]["start"])
        unseen = set(cells["future_unseen"]["metadata"]["start"])
        site_lines = {site: {"future_rows": 8760, "future_raw_line_sha256": "5" * 64,
                             "hash_matches_prelock_routing": site in data.FIT_SITES}
                      for site in (*data.FIT_SITES, *data.RESERVE_SITES)}
        nested[str(length)] = {"cells": cells, "receipt": {"window_length": length, "archive_sha256": data.SOURCE_SHA256,
                                                           "eligibility_sha256": verified["eligibility_sha256"],
                                                           "site_raw_lines": site_lines, "eligibility": eligible,
                                                           "same_period_common_start_count": len(seen & unseen)}}
    stream = io.BytesIO()
    np.savez_compressed(stream, **bundled)
    payload = stream.getvalue()
    record = {"design": confirmation.design(), "provenance": verified, "lengths": nested,
              "log_density_archive_sha256": hashlib.sha256(payload).hexdigest(),
              "decision": confirmation.decide(nested)}
    audit = replay.replay(record, payload, verified)
    corrupted = copy.deepcopy(record)
    corrupted["lengths"]["64"]["cells"]["future_unseen"]["summaries"]["updates"]["arms"][study.MODEL]["nll"] += 0.01
    must_fail(lambda: replay.replay(corrupted, payload, verified), ValueError, "mean")
    must_fail(lambda: replay.replay(record, payload + b"oops", verified), ValueError, "paired log-density archive")
    assert audit["decision"]["passes_all_primary"] and audit["checked_log_density_arrays"] == 120
    return audit["checked_log_density_arrays"]


def main():
    with TemporaryDirectory() as work:
        lock = verify_invented_lock(Path(work))
    print({"invented_lock_and_git_rejections_passed": True, "invented_field_score_arrays_replayed": verify_invented_replay(lock)})


if __name__ == "__main__":
    main()
