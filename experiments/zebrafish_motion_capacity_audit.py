import copy
import hashlib
import subprocess
from pathlib import Path

import numpy as np
import torch

from experiments import zebrafish_motion_capacity as capacity
from experiments import zebrafish_motion_fit as fit
from experiments import zebrafish_motion_release as release
from experiments.zebrafish_motion_audit import (
    ROOT,
    _arm_and_pair_error,
    _calibration,
    _common,
    _file_sha256,
    _load_cases,
    _locked_source_metadata,
    _read,
    _score_and_match,
    _validate_config,
    _verify_lock,
    _write_once,
)
from experiments.zebrafish_physical_replay import RawVelocityReplay


OUTPUT = capacity.ROOT / "independent_zebrafish_capacity_audit.json"
SCORES = capacity.ROOT / "scores_capacity.npz"
REPORT = capacity.ROOT / "held_capacity.json"
PAIRS = {
    "pre_phase_wide_minus_pre_temporal", "pre_phase_wide_minus_post_temporal",
    "post_phase_wide_minus_post_temporal", "pre_phase_wide_minus_post_phase_wide",
    "pre_temporal_minus_post_temporal", "pre_phase_wide_minus_pre_phase",
}


def _lock(parent_sha, rows):
    path = capacity.ROOT / "lock.json"
    local = path.read_bytes().replace(b"\r\n", b"\n")
    head = subprocess.check_output(("git", "-C", str(ROOT), "show", "HEAD:" + path.relative_to(ROOT).as_posix()))
    if local != head:
        raise ValueError("the capacity-checkpoint lock must be committed before independent held parsing")
    result = _read(path)
    if result["settings"] != _read(capacity.ROOT / "config.json") or result["settings"]["parent_lock_sha256"] != parent_sha:
        raise ValueError("the capacity lock does not bind the primary experiment's fitted checkpoints")
    source = Path(capacity.__file__)
    pinned = subprocess.check_output(("git", "-C", str(ROOT), "show",
                                      result["source_commit"] + ":" + source.relative_to(ROOT).as_posix()))
    hashes = {"source_sha256_lf": hashlib.sha256(pinned).hexdigest(), "protocol_sha256": _file_sha256(capacity.PROTOCOL)}
    if hashes["source_sha256_lf"] != _file_sha256(source, canonical_lf=True):
        raise ValueError("the independently checked capacity scorer differs from the pre-held source")
    if any(result["settings"][key] != value for key, value in hashes.items()):
        raise ValueError("the capacity source and protocol receipt changed")
    if result["ledger_sha256_lf"] != _file_sha256(capacity.ROOT / "runs.jsonl", canonical_lf=True):
        raise ValueError("the capacity fit ledger changed")
    keys = [(row["budget"], row["name"], row["seed"]) for row in rows]
    checkpoints = {row["local_checkpoint"]: row["checkpoint_sha256"] for row in rows}
    if set(keys) != capacity.expected_keys() or len(set(keys)) != len(rows) or checkpoints != result["checkpoints"]:
        raise ValueError("the capacity fit receipt has missing or repeated checkpoints")
    return hashlib.sha256(local).hexdigest()


def _model_bundle(row, bundle, chart, common):
    path = capacity.ROOT / row["local_checkpoint"]
    if path.resolve().parent != capacity.ROOT.resolve() or _file_sha256(path) != row["checkpoint_sha256"]:
        raise ValueError(f"unmatched original capacity checkpoint {path.name}")
    model, base = capacity.build(row["name"], row["seed"], bundle, exact=True)
    model.correction.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    for key, expected in common.state_dict().items():
        torch.testing.assert_close(model.common.state_dict()[key], expected, atol=0, rtol=0)
    for key, value in model.chart.state_dict().items():
        torch.testing.assert_close(value, bundle[key], atol=0, rtol=0)
    for key, value in base.state_dict().items():
        torch.testing.assert_close(value, bundle["mixture"][key], atol=0, rtol=0)
    before = row["name"].startswith("pre_")
    if model.before != before or model.scale != bundle["rms_m_s"]:
        raise ValueError("capacity placement or physical conjugation differs from the registered treatment")
    independent = RawVelocityReplay(chart, common, copy.deepcopy(model.correction), bundle["rms_m_s"], before)
    return independent, model


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    config = _read(fit.OUTPUT / "config.json")
    _validate_config(config)
    baseline = _read(fit.OUTPUT / "common_fits.json")
    parent_sha = _verify_lock(config, fit.ledger(), baseline)
    launch = capacity.ledger()
    capacity_sha = _lock(parent_sha, launch)
    primary = _read(release.RESULT)
    report = _read(REPORT)
    if primary["fit_lock_sha256"] != parent_sha or primary["score_archive_sha256"] != _file_sha256(release.SCORES):
        raise ValueError("the primary held score archive changed")
    if report["parent_score_sha256"] != primary["score_archive_sha256"] or report["capacity_lock_sha256"] != capacity_sha:
        raise ValueError("the held capacity report does not bind the two frozen experiments")
    if report["score_archive_sha256"] != _file_sha256(SCORES):
        raise ValueError("the held capacity score archive changed")
    _, trials, archive = _locked_source_metadata()
    held, physical, design, data_receipt = _load_cases("held", trials, archive, lock_path=fit.OUTPUT / "lock.json")
    for tag in ("raw", "jittered"):
        key = f"{tag}_velocity_sha256_le_f64"
        if data_receipt[key] != primary[key]:
            raise ValueError("capacity physical windows do not match the primary dataset bytes")
    if len(physical) != report["windows"] or len(physical) != primary["windows"]:
        raise ValueError("held primary and capacity window counts differ")
    bundle = fit.read_bundle()
    chart, _ = _calibration(bundle)
    common = _common(baseline)
    keys = {"trial": held.trial_ids, "fish": held.fish_indices, "start_frame": held.start_frames,
            "group_size": held.group_sizes, "illumination": held.illuminations}
    rec = {}
    with np.load(SCORES) as scores, np.load(release.SCORES) as upstream:
        for column, values in keys.items():
            if not np.array_equal(scores[column], values) or not np.array_equal(upstream[column], values):
                raise ValueError(f"held archive {column} differs from the independent key order")
        for budget in fit.BUDGETS:
            for arm in capacity.BASELINES:
                label = f"{budget}__{arm}"
                if not np.array_equal(scores[label], upstream[label]):
                    raise ValueError(f"reused score columns differ from the primary experiment: {label}")
        for row in launch:
            budget, arm, seed = row["budget"], row["name"], row["seed"]
            label = f"{budget}/{arm}/{seed}"
            replay, actual = _model_bundle(row, bundle, chart, common[seed])
            recorded = scores[f"{budget}__{arm}"][list(fit.SEEDS).index(seed)]
            expected = report["checkpoint_audits"][label]["mean_nll_nats_per_vector"]
            rec[label] = _score_and_match(replay, actual, physical, bundle["mixture"], recorded, expected)
            print(label, rec[label]["largest_per_vector_nll_error"], flush=True)
        error, by_pair = _arm_and_pair_error(scores, design, report["adjudication"], (*capacity.NAMES, *capacity.BASELINES), PAIRS)
    output = {"device": "cpu", "held_windows": len(physical), "capacity_checkpoint_count": len(rec),
              "primary_and_capacity_archive_order_match": True, "parent_lock_sha256_lf": parent_sha,
              "capacity_lock_sha256_lf": capacity_sha, "held_input": data_receipt,
              "largest_per_vector_nll_error": max(run["largest_per_vector_nll_error"] for run in rec.values()),
              "largest_trial_summary_error": error, "trial_summary_errors": by_pair, "per_checkpoint": rec}
    _write_once(OUTPUT, output)


if __name__ == "__main__":
    main()
