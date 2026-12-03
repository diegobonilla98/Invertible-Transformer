import json

import numpy as np
import torch

from experiments import zebrafish_motion_data as data
from experiments import zebrafish_motion_fit as fit
from experiments import zebrafish_motion_release as release
from experiments.noaa_ndbc_confirmation import _array_sha256, file_sha256


OUTPUT = fit.OUTPUT / "phase_fixed_weight_bypasses.json"
MODES = ("mean_energy_off", "detail_energy_and_mean_angle_off", "detail_angle_off", "remote_off")


@torch.no_grad()
def bypass(model, mode):
    indices = {"mean_energy_off": slice(0, 1), "detail_energy_and_mean_angle_off": slice(1, 2),
               "detail_angle_off": slice(2, 4)}
    for arm in model.correction.layers:
        action = arm.transport
        if mode == "remote_off":
            action.value_kind = "local"
            continue
        rows = indices[mode]
        action.local.weight[rows].zero_()
        action.local.bias[rows].zero_()
        action.remote.weight[rows].zero_()


def main():
    torch.set_num_threads(3)
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    lock, lock_sha, _ = release.verify_lock()
    report = json.loads(release.RESULT.read_text(encoding="utf-8"))
    if lock_sha != report["fit_lock_sha256"] or file_sha256(release.SCORES) != report["score_archive_sha256"]:
        raise ValueError("the primary held results changed")
    batch = data.load_split("held", lock_path=fit.OUTPUT / "lock.json")
    physical = fit.jitter(batch.velocities, "held")
    if _array_sha256(physical.numpy(), "<f8") != report["jittered_velocity_sha256_le_f64"]:
        raise ValueError("the paired held data changed")
    trials, index, sizes, members, draws = release.trial_design(batch)
    checkpoints = {(r["budget"], r["name"], r["seed"]): r for r in fit.ledger()}
    bundle = fit.read_bundle()
    differences, audits = {}, {}
    with np.load(release.SCORES) as scores:
        if not (np.array_equal(scores["trial"], batch.trial_ids)
                and np.array_equal(scores["fish"], batch.fish_indices)
                and np.array_equal(scores["start_frame"], batch.start_frames)):
            raise ValueError("the score order changed")
        expected = scores["updates__pre_phase"]
        replay_max = 0.
        for i, seed in enumerate(fit.SEEDS):
            reference, prior = fit.build("pre_phase", seed, bundle)
            row = checkpoints["updates", "pre_phase", seed]
            release.load_correction(reference, row, lock)
            errors = np.asarray(fit.evaluate(reference, prior, physical)["window_losses"]) - expected[i]
            replay_max = max(replay_max, float(np.max(np.abs(errors))))
            if replay_max > 1e-11:
                raise ValueError("the fitted phase checkpoint does not match the held scores")
        for mode in MODES:
            changed, validations = [], []
            for i, seed in enumerate(fit.SEEDS):
                model, prior = fit.build("pre_phase", seed, bundle)
                release.load_correction(model, checkpoints["updates", "pre_phase", seed], lock)
                bypass(model, mode)
                score = fit.evaluate(model, prior, physical)
                changed.append(np.asarray(score.pop("window_losses")) - expected[i])
                validations.append(score)
            delta = np.asarray(changed).mean(axis=0)
            trials_mean = np.bincount(index, weights=delta, minlength=len(sizes)) / sizes
            differences[mode] = release.paired_statistic(trials_mean, members, draws, trials)
            audits[mode] = validations
    result = {"scope": "post-release fixed-weight descriptive intervention using exact two-way scoring maps",
              "lock_sha256_lf": lock_sha, "held_archive_sha256": report["score_archive_sha256"],
              "baseline_window_loss_max_replay_gap": replay_max, "windows": len(physical), "paired_penalties": differences,
              "inverse_checks": audits}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
