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
from src.candidates.coherent_phase_anisotropic import CoherentAnisotropicPhaseWindowTransport


ROOT = Path(__file__).parent / "results" / "stage_e_zebrafish_anisotropic_v1"
CONTROLS = {
    "pre_anisotropic": "pre_phase", "post_anisotropic": "post_phase",
    "pre_anisotropic_wide": "pre_phase_wide", "post_anisotropic_wide": "post_phase_wide",
}


def build(name, seed, bundle, exact=True):
    baseline, prior = fit.build("frozen", seed, bundle)
    width = 22 if name.endswith("_wide") else 8
    correction = Correction(fit.AdjacentPass(CoherentAnisotropicPhaseWindowTransport(width=width, detail_scale=.01),
                                            shifted=bool(stage)) for stage in range(2))
    model = fit.MotionDensity(baseline.chart, baseline.common, correction, bundle["rms_m_s"],
                              before=name.startswith("pre_"))
    return (model.double().eval(), prior.double().eval()) if exact else (model.cuda().float(), prior.cuda().float())


def summarize(rows, original, batch):
    trials, index, sizes, members, draws = release.trial_design(batch)
    all_scores = {}
    for arm in (*CONTROLS, *CONTROLS.values(), "post_temporal", "pre_temporal"):
        entries = [r for r in (rows if arm in CONTROLS else original) if r["name"] == arm]
        indexed = {row["seed"]: row["validation"]["window_losses"] for row in entries}
        mean = np.asarray([indexed[seed] for seed in fit.SEEDS]).mean(axis=0)
        all_scores[arm] = np.bincount(index, weights=mean, minlength=len(sizes)) / sizes
    report = {"scope": "reused development trials only", "nll": {arm: release.observed(loss, members)
                                                                 for arm, loss in all_scores.items()}, "paired": {}}
    for arm, original_name in CONTROLS.items():
        for control in (original_name, "post_temporal", "pre_temporal"):
            delta = all_scores[arm] - all_scores[control]
            report["paired"][f"{arm}_minus_{control}"] = release.paired_statistic(delta, members, draws, trials)
    return report


def main():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    ROOT.mkdir(exist_ok=True, parents=True)
    result = ROOT / "summary.json"
    if result.exists():
        raise FileExistsError(result)
    _, parent_hash, _ = release.verify_lock()
    _, extra_hash = capacity.verify_lock()
    source = fit.ROOT / "src/candidates/coherent_phase_anisotropic.py"
    settings = {"candidate_sha256": file_sha256(source), "primary_lock_sha256": parent_hash,
                "capacity_lock_sha256": extra_hash, "scope": "train and development only"}
    path = ROOT / "config.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != settings:
        raise ValueError("the anisotropic development source changed")
    io.write(path, settings)
    bundle = fit.read_bundle()
    train, development = data.load_split("train"), data.load_split("development")
    physical = fit.jitter(train.velocities, "train").cuda().float()
    weights = fit.sampling_weights(train).cuda().float()
    validation = fit.jitter(development.velocities, "development")
    source = ROOT / "runs.jsonl"
    rows = [json.loads(row) for row in source.read_text(encoding="utf-8").splitlines()] if source.exists() else []
    seen = {(r["name"], r["seed"]) for r in rows}
    if len(seen) != len(rows) or not seen <= {(n, s) for n in CONTROLS for s in fit.SEEDS}:
        raise ValueError("duplicated or unregistered checkpoint")
    for row in rows:
        if file_sha256(ROOT / row["local_checkpoint"]) != row["checkpoint_sha256"]:
            raise ValueError("a saved anisotropic checkpoint changed")
    for seed in fit.SEEDS:
        for name in CONTROLS:
            if (name, seed) in seen:
                continue
            torch.manual_seed(seed + 81173)
            network, base = build(name, seed, bundle, exact=False)
            details = fit.optimize(network, base, physical, weights, seed, "updates")
            model, prior = build(name, seed, bundle)
            state = {key: value.detach().cpu() for key, value in network.correction.state_dict().items()}
            model.correction.load_state_dict(state)
            scores = fit.evaluate(model, prior, validation)
            checkpoint = f"{name}_{seed}.pt"
            torch.save(state, ROOT / checkpoint)
            row = details | {"name": name, "seed": seed, "validation": scores, "local_checkpoint": checkpoint,
                             "checkpoint_sha256": file_sha256(ROOT / checkpoint),
                             "parameters": sum(p.numel() for p in model.correction.parameters())}
            rows.append(row)
            with source.open("a", encoding="utf-8") as file:
                file.write(json.dumps(row, allow_nan=False) + "\n")
            print(seed, name, scores["mean_nll_nats_per_vector"], flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    original = [row for row in fit.ledger() + capacity.ledger() if row["budget"] == "updates"]
    io.write(result, summarize(rows, original, development))


if __name__ == "__main__":
    main()
