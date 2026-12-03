import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from experiments import zebrafish_motion_capacity as capacity
from experiments import zebrafish_motion_data as data
from experiments import zebrafish_motion_fit as fit
from experiments import temporal_bivariate_checks as prior_checks


ROOT = Path(__file__).resolve().parents[3]
OUTPUT = Path(__file__).with_name("archive_replay.json")
IMAGE_ARMS = ("anchor_full", "dense_coupling")
BUDGETS = ("updates", "wall_time")


def image_replay():
    directory = ROOT / "experiments/results/stage_d_anchor_capacity_fit_v1"
    rows = [json.loads(line) for line in (directory / "runs.jsonl").read_text().splitlines()]
    result = {}
    for budget in BUDGETS:
        summary = {}
        scores = {}
        for arm in IMAGE_ARMS:
            chosen = sorted((r for r in rows if r["budget"] == budget and r["name"] == arm), key=lambda r: r["seed"])
            scores[arm] = np.asarray([r["per_image_bpd"] for r in chosen])
            assert scores[arm].shape == (3, 6000)
            summary[arm] = {"bits_per_dimension": float(scores[arm].mean()), "parameters": chosen[0]["parameters"],
                            "mean_updates": float(np.mean([r["completed_updates"] for r in chosen])),
                            "mean_setup_seconds": float(np.mean([r["capture_setup_seconds"] for r in chosen]))}
        summary["anchor_minus_dense_each_seed"] = (scores["anchor_full"] - scores["dense_coupling"]).mean(-1).tolist()
        result[budget] = summary
    return result


def balanced_contrast(delta, archive):
    trials = archive["trial"].astype(str)
    cells = {}
    for trial in np.unique(trials):
        indices = np.flatnonzero(trials == trial)
        cell = (int(archive["group_size"][indices[0]]), str(archive["illumination"][indices[0]]))
        cells.setdefault(cell, []).append(float(delta[:, indices].mean()))
    assert len(cells) == 6 and len(np.unique(trials)) == 16
    return float(np.mean([np.mean(trial_means) for trial_means in cells.values()]))


def independent_log_score(model, state, bundle):
    jacobian = torch.autograd.functional.jacobian(lambda v: model(v)[0], state, vectorize=True).reshape(32, 32)
    sign, log_abs = torch.linalg.slogdet(jacobian)
    latent, claimed = model(state)
    mixture = bundle["mixture"]
    variance = mixture["variances"].double()
    logs = mixture["log_weights"].double() - 16 * (math.log(2 * math.pi) + variance.log()) - latent.square().sum() / (2 * variance)
    score = float((-(torch.logsumexp(logs, 0) + log_abs) / 16).detach())
    return score, float((log_abs - claimed).abs().detach()), float(sign)


def held_replay():
    bundle = fit.read_bundle()
    primary = np.load(fit.OUTPUT / "held_scores.npz", allow_pickle=False)
    wider = np.load(capacity.ROOT / "scores_capacity.npz", allow_pickle=False)
    records = {}
    for budget in BUDGETS:
        prefix = budget + "__"
        records[budget] = {
            "narrow_phase_minus_post_temporal": balanced_contrast(primary[prefix + "pre_phase"] - primary[prefix + "post_temporal"], primary),
            "wide_phase_minus_pre_temporal": balanced_contrast(wider[prefix + "pre_phase_wide"] - wider[prefix + "pre_temporal"], wider),
            "wide_phase_minus_post_temporal": balanced_contrast(wider[prefix + "pre_phase_wide"] - wider[prefix + "post_temporal"], wider)}
    split = data.load_split("held", lock_path=fit.OUTPUT / "lock.json")
    states = fit.jitter(split.velocities, "held")
    assert np.array_equal(split.trial_ids.astype(str), wider["trial"].astype(str)) and len(states) == 12589
    _, first = np.unique(split.trial_ids, return_index=True)
    scores = {}
    for arm in ("pre_phase_wide", "pre_temporal"):
        seed = fit.SEEDS[0]
        model = capacity.build(arm, seed, bundle)[0]
        checkpoint = capacity.ROOT / f"updates_{arm}_{seed}.pt"
        model.correction.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        scores[arm] = []
        for index in first:
            reference = float(wider["updates__" + arm][0, index])
            score, ld_error, sign = independent_log_score(model, states[int(index)], bundle)
            assert sign == 1 and abs(score - reference) < 1e-10 and ld_error < 1e-10
            scores[arm].append({"row": int(index), "ambient_logdet_error": ld_error, "nll_error": abs(score - reference)})
    return {"cohort": {"seeds": 3, "held_trials": 16, "windows": len(states)}, "contrasts": records,
            "one_full_jacobian_per_trial_seed_4511": scores}


def main():
    torch.manual_seed(727713)
    torch.set_num_threads(3)
    fitted, calibration = prior_checks.calibration_check()
    with sdpa_kernel(SDPBackend.MATH):
        result = {"fashion": image_replay(), "fish": held_replay(), "historical_calibration_check": calibration,
                  "historical_temporal_ambient_checks_after_fix": prior_checks.ambient_check(fitted)}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
