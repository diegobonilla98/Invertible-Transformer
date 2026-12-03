import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiments import noaa_monomial_placement as placement
from experiments import noaa_ndbc_data as data
from experiments import stage_e_noaa_wind as wind
from experiments.captured_flow_update import CapturedFlowUpdate
from experiments.noaa_ndbc_confirmation import _intervals, file_sha256
from src.candidates.coherent_mean_detail import CoherentMeanDetailTransport


ROOT = Path(__file__).parent / "results"
OUTPUT = ROOT / "noaa_coherent_development_v1"
METHODS = ("pre_coherent", "pre_axis", "pre_fixed_mean", "post_coherent")
MATCHED = {"old_pre_signed": "pre_signed", "old_post_signed": "post_signed", "old_pre_affine": "pre_affine"}
BOOTSTRAP_SEED = 3716


def build(name, seed, scale, *, exact):
    chart, prior, prefix = placement.calibration()
    value_kind = "axis" if name == "pre_axis" else "signed"
    beta = 0.0 if name == "pre_fixed_mean" else 0.55
    correction = placement.Correction(CoherentMeanDetailTransport(beta=beta, width=8, shift=stage,
                                                                  value_kind=value_kind) for stage in range(2))
    model = placement.PlacedDensity(placement.PhysicalChart(chart), prefix, placement.build_downstream(seed),
                                    correction, scale, before=name.startswith("pre_"))
    if exact:
        return model.double().eval(), prior.double().eval()
    return model.cuda().float(), prior.cuda().float()


def summarizes(runs, previous, baseline, months):
    indexes = np.searchsorted(np.unique(months), months)
    sizes = np.bincount(indexes)
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(len(sizes), size=(10000, len(sizes)))
    scores = {}
    for arm in METHODS:
        scores[arm] = np.asarray([row["validation"]["window_losses"] for row in runs if row["name"] == arm])
    for label, arm in MATCHED.items():
        scores[label] = np.asarray([row["validation"]["window_losses"] for row in previous
                                   if row["budget"] == "updates" and row["name"] == arm])
    scores["frozen"] = np.asarray([baseline[str(seed)] for seed in placement.SEEDS])
    mean = {arm: x.mean(axis=0) for arm, x in scores.items()}
    return {"arm_mean_nll": {arm: float(x.mean()) for arm, x in mean.items()},
            "pre_coherent_minus": {arm: _intervals(mean["pre_coherent"] - x, indexes, sizes, draws)
                                   for arm, x in mean.items() if arm != "pre_coherent"}}


def fit_one(name, seed, scale, training, validation):
    torch.manual_seed(seed + 81001)
    model, base = build(name, seed, scale, exact=False)
    update = CapturedFlowUpdate(model, training[:placement.BATCH], placement.LEARNING_RATE, 0.,
                                placement.DIMENSION, base.log_density)
    start = time.perf_counter()
    random = torch.Generator(device="cuda").manual_seed(seed + 81701)
    for _ in range(0, placement.UPDATES, 8):
        indexes = torch.randint(len(training), (8, placement.BATCH), device="cuda", generator=random)
        for batch in training[indexes].unbind(0):
            update(batch)
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    del update
    exact, prior = build(name, seed, scale, exact=True)
    state = {key: value.detach().cpu() for key, value in model.correction.state_dict().items()}
    exact.correction.load_state_dict(state)
    validation_scores = placement.evaluate(exact, prior, validation)
    destination = OUTPUT / f"{name}_{seed}.pt"
    torch.save(state, destination)
    return {"name": name, "seed": seed, "updates": placement.UPDATES, "seconds": seconds,
            "parameters": sum(parameter.numel() for parameter in exact.correction.parameters()),
            "validation": validation_scores, "checkpoint_sha256": file_sha256(destination)}


def main():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    OUTPUT.mkdir(exist_ok=True, parents=True)
    destination = OUTPUT / "summary.json"
    if destination.exists():
        raise FileExistsError(destination)
    cohorts, receipt = data.load_development()
    if json.loads(json.dumps(receipt)) != json.loads(data.AUDIT.read_text(encoding="utf-8")):
        raise ValueError("the historical input material changed")
    settings = json.loads((placement.OUTPUT / "config.json").read_text(encoding="utf-8"))
    for location, checksum in settings["downstream_sha256"].items():
        if file_sha256(placement.BASE / location) != checksum:
            raise ValueError("the frozen downstream material changed")
    candidate = placement.ROOT / "src" / "candidates" / "coherent_mean_detail.py"
    settings = {"scale_m_s": settings["scale_m_s"], "candidate_sha256": file_sha256(candidate),
                "seeds": list(placement.SEEDS), "models": list(METHODS), "updates": placement.UPDATES,
                "data_study": "reused 2020–2021 only"}
    config_path = OUTPUT / "config.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != settings:
        raise ValueError("the exploratory protocol or candidate changed")
    wind.write(config_path, settings)
    scale = settings["scale_m_s"]
    expected = json.loads((placement.OUTPUT / "identity_audit.json").read_text(encoding="utf-8"))["baseline_window_losses"]
    raw_training = cohorts["train"]["windows"]
    training = torch.cat([wind.jitter(raw_training, seed) for seed in wind.TRAIN_JITTER]).cuda()
    validation = wind.jitter(cohorts["development"]["windows"], wind.DEVELOPMENT_JITTER).double()
    for method in METHODS:
        model, prior = build(method, placement.SEEDS[0], scale, exact=True)
        eval_identity = placement.evaluate(model, prior, validation)
        if np.max(np.abs(np.asarray(eval_identity["window_losses"]) - expected[str(placement.SEEDS[0])])) > 5e-12:
            raise ValueError(f"{method} initialization changed the fixed density")
    log = OUTPUT / "runs.jsonl"
    runs = [json.loads(row) for row in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
    completed = {(row["seed"], row["name"]) for row in runs}
    if len(completed) != len(runs) or not completed <= {(seed, name) for seed in placement.SEEDS for name in METHODS}:
        raise ValueError("duplicate or unrelated fit recorded")
    for row in runs:
        checkpoint = OUTPUT / f"{row['name']}_{row['seed']}.pt"
        if file_sha256(checkpoint) != row["checkpoint_sha256"]:
            raise ValueError("the resumed fit archive changed")
    for seed in placement.SEEDS:
        for name in METHODS:
            if (seed, name) in completed:
                continue
            row = fit_one(name, seed, scale, training, validation)
            runs.append(row)
            with log.open("a", encoding="utf-8") as file:
                file.write(json.dumps(row, allow_nan=False) + "\n")
            print(seed, name, row["validation"]["mean_nll_nats_per_coord"], flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    results = summarizes(runs, placement.rows(), expected, cohorts["development"]["months"])
    wind.write(destination, results)


if __name__ == "__main__":
    main()
