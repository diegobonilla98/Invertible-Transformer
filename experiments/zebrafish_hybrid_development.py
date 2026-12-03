import gc
import json
from pathlib import Path

import numpy as np
import torch

from experiments import stage_e_noaa_wind as io
from experiments import zebrafish_motion_capacity as capacity
from experiments import zebrafish_motion_data as data
from experiments import zebrafish_motion_fit as fit
from experiments import zebrafish_motion_release as release
from experiments.noaa_monomial_placement import Correction
from experiments.noaa_ndbc_confirmation import file_sha256
from src.candidates.coherent_phase_hybrid import CoherentHybridPhaseWindowTransport


ROOT = Path(__file__).parent / "results" / "stage_e_zebrafish_hybrid_v1"
ARMS = {
    "pre_circular_tied": ("circular", False, 22),
    "pre_circular_independent": ("circular", True, 21),
    "pre_radial_tied": ("radial", False, 22),
    "pre_radial_independent": ("radial", True, 21),
}
CONTROLS = ("pre_phase_wide", "pre_temporal", "post_temporal")
SOURCE = fit.ROOT / "src/candidates/coherent_phase_hybrid.py"


def build(arm, seed, bundle, exact=True):
    baseline, prior = fit.build("frozen", seed, bundle)
    geometry, independent, width = ARMS[arm]
    correction = Correction(
        fit.AdjacentPass(CoherentHybridPhaseWindowTransport(width=width, detail_scale=.01,
                                                            independent_axes=independent, antipodal=geometry),
                         shifted=bool(stage))
        for stage in range(2)
    )
    model = fit.MotionDensity(baseline.chart, baseline.common, correction, bundle["rms_m_s"], before=True)
    return (model.double().eval(), prior.double().eval()) if exact else (model.cuda().float(), prior.cuda().float())


def summarize(rows, original, batch):
    trials, index, sizes, members, draws = release.trial_design(batch)
    scores = {}
    for arm in (*ARMS, *CONTROLS):
        source = rows if arm in ARMS else original
        by_seed = {row["seed"]: row["validation"]["window_losses"] for row in source if row["name"] == arm}
        mean = np.array([by_seed[seed] for seed in fit.SEEDS]).mean(axis=0)
        scores[arm] = np.bincount(index, weights=mean, minlength=len(sizes)) / sizes
    contrasts = [(arm, control) for arm in ARMS for control in CONTROLS]
    contrasts.extend([("pre_circular_independent", "pre_circular_tied"),
                      ("pre_radial_independent", "pre_radial_tied")])
    return {
        "scope": "reused development trials only",
        "budget": "600 updates",
        "parameters": {arm: next(row["parameters"] for row in rows + original if row["name"] == arm)
                       for arm in scores},
        "nll": {arm: release.observed(loss, members) for arm, loss in scores.items()},
        "paired": {f"{arm}_minus_{control}": release.paired_statistic(scores[arm] - scores[control],
                                                                      members, draws, trials)
                   for arm, control in contrasts},
    }


def main():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    ROOT.mkdir(exist_ok=True, parents=True)
    summary = ROOT / "summary.json"
    if summary.exists():
        raise FileExistsError(summary)
    _, parent_hash, _ = release.verify_lock()
    _, capacity_hash = capacity.verify_lock()
    settings = {
        "source_sha256": file_sha256(SOURCE),
        "runner_sha256": file_sha256(Path(__file__)),
        "primary_lock_sha256": parent_hash,
        "capacity_lock_sha256": capacity_hash,
        "arms": {arm: list(config) for arm, config in ARMS.items()},
        "scope": "train and development only",
    }
    config = ROOT / "config.json"
    if config.exists() and json.loads(config.read_text(encoding="utf-8")) != settings:
        raise ValueError("the hybrid screen was resumed with different source or arms")
    io.write(config, settings)
    bundle = fit.read_bundle()
    train, development = data.load_split("train"), data.load_split("development")
    physical = fit.jitter(train.velocities, "train").cuda().float()
    weights = fit.sampling_weights(train).cuda().float()
    validation = fit.jitter(development.velocities, "development")
    ledger = ROOT / "runs.jsonl"
    rows = [json.loads(row) for row in ledger.read_text(encoding="utf-8").splitlines()] if ledger.exists() else []
    seen = {(r["name"], r["seed"]) for r in rows}
    if len(seen) != len(rows) or not seen <= {(arm, seed) for arm in ARMS for seed in fit.SEEDS}:
        raise ValueError("the hybrid ledger contains duplicate or unregistered fits")
    for row in rows:
        if file_sha256(ROOT / row["local_checkpoint"]) != row["checkpoint_sha256"]:
            raise ValueError("a saved hybrid checkpoint changed")
    for seed in fit.SEEDS:
        for arm in ARMS:
            if (arm, seed) in seen:
                continue
            torch.manual_seed(seed + 81173)
            network, base = build(arm, seed, bundle, exact=False)
            details = fit.optimize(network, base, physical, weights, seed, "updates")
            model, prior = build(arm, seed, bundle)
            state = {key: value.detach().cpu() for key, value in network.correction.state_dict().items()}
            model.correction.load_state_dict(state)
            scores = fit.evaluate(model, prior, validation)
            checkpoint = f"{arm}_{seed}.pt"
            torch.save(state, ROOT / checkpoint)
            row = details | {"name": arm, "seed": seed, "validation": scores, "local_checkpoint": checkpoint,
                             "checkpoint_sha256": file_sha256(ROOT / checkpoint),
                             "parameters": sum(p.numel() for p in model.correction.parameters())}
            rows.append(row)
            with ledger.open("a", encoding="utf-8") as file:
                file.write(json.dumps(row, allow_nan=False) + "\n")
            print(seed, arm, scores["mean_nll_nats_per_vector"], flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    original = [row for row in fit.ledger() + capacity.ledger() if row["budget"] == "updates"]
    io.write(summary, summarize(rows, original, development))


if __name__ == "__main__":
    main()
