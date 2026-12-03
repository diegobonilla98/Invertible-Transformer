import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiments import noaa_coherent_prospective_fit as prospective
from experiments import noaa_monomial_placement as placement
from experiments import noaa_ndbc_data as data
from experiments import stage_e_noaa_wind as wind
from experiments.captured_flow_update import CapturedFlowUpdate
from experiments.noaa_ndbc_confirmation import _intervals, file_sha256
from src.candidates.coherent_mean_detail import CoherentMeanDetailTransport
from src.candidates.coherent_phase_window import CoherentPhaseWindowTransport
from src.candidates.multiresolution_coherent import MultiresolutionCoherentTransport


ROOT = Path(__file__).parent / "results" / "noaa_multiresolution_development_v1"
ARMS = ("no_feedback", "feedback")
MATCHED = ("pre_detail_only", "pre_window_phase", "pre_affine", "post_monomial")
STRENGTH = .9


def build(name, seed, scale, *, exact=True):
    chart, prior, prefix = placement.calibration()
    fine = CoherentMeanDetailTransport(beta=0., width=8)
    coarse = CoherentPhaseWindowTransport(width=8, detail_scale=.01)
    transform = MultiresolutionCoherentTransport(fine=fine, coarse=coarse,
                                                feedback_strength=STRENGTH if name == "feedback" else 0.)
    model = placement.PlacedDensity(placement.PhysicalChart(chart), prefix, placement.build_downstream(seed),
                                    transform, scale, before=True)
    if exact:
        return model.double().eval(), prior.double().eval()
    return model.cuda().float(), prior.cuda().float()


def fit_once(name, seed, scale, training, validation):
    torch.manual_seed(seed + 81001)
    flow, prior = build(name, seed, scale, exact=False)
    captured = CapturedFlowUpdate(flow, training[:placement.BATCH], placement.LEARNING_RATE, 0.,
                                  placement.DIMENSION, prior.log_density)
    rng = torch.Generator(device="cuda").manual_seed(seed + 81701)
    start = time.perf_counter()
    for _ in range(0, placement.UPDATES, 8):
        indexes = torch.randint(len(training), (8, placement.BATCH), generator=rng, device="cuda")
        for batch in training[indexes].unbind(0):
            captured(batch)
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    del captured
    weights = {k: v.detach().cpu() for k, v in flow.correction.state_dict().items()}
    exact, prior = build(name, seed, scale)
    exact.correction.load_state_dict(weights)
    result = placement.evaluate(exact, prior, validation)
    path = ROOT / f"{name}_{seed}.pt"
    torch.save(weights, path)
    return {"name": name, "seed": seed, "updates": placement.UPDATES, "seconds": seconds,
            "parameters": sum(parameter.numel() for parameter in exact.correction.parameters()),
            "validation": result, "checkpoint_sha256": file_sha256(path)}


def summaries(rows, comparable, months):
    outcomes = {}
    for name in (*ARMS, *MATCHED):
        source = rows if name in ARMS else comparable
        by_seed = {row["seed"]: row["validation"]["window_losses"] for row in source if row["name"] == name}
        outcomes[name] = np.asarray([by_seed[s] for s in placement.SEEDS]).mean(axis=0)
    _, indexes, counts = np.unique(months, return_inverse=True, return_counts=True)
    draws = np.random.default_rng(9071).integers(len(counts), size=(10000, len(counts)))
    head = outcomes["feedback"]
    return {"arm_mean_nll": {arm: float(values.mean()) for arm, values in outcomes.items()},
            "feedback_minus": {arm: _intervals(head - values, indexes, counts, draws)
                               for arm, values in outcomes.items() if arm != "feedback"}}


def main():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    ROOT.mkdir(exist_ok=True, parents=True)
    summary_path = ROOT / "summary.json"
    if summary_path.exists():
        raise FileExistsError(summary_path)
    cohorts, report = data.load_development()
    if json.loads(json.dumps(report)) != json.loads(data.AUDIT.read_text(encoding="utf-8")):
        raise ValueError("the train and development archive changed")
    config = json.loads((prospective.OUTPUT / "config.json").read_text(encoding="utf-8"))
    prospective.verify_fit(config)
    scale = config["scale_m_s"]
    location = ROOT / "config.json"
    frozen = {"source_sha256": file_sha256(placement.ROOT / "src/candidates/multiresolution_coherent.py"),
              "scale_m_s": scale, "feedback_strength": STRENGTH, "parent_lock_sha256": config["parent_lock_sha256"],
              "parameters_per_arm": 808, "updates": placement.UPDATES, "scope": "reused 2020–2021 only"}
    if location.exists() and json.loads(location.read_text(encoding="utf-8")) != frozen:
        raise ValueError("the multi-resolution trial changed")
    wind.write(location, frozen)
    validation = wind.jitter(cohorts["development"]["windows"], wind.DEVELOPMENT_JITTER).double()
    inherited = json.loads((placement.OUTPUT / "identity_audit.json").read_text(encoding="utf-8"))["baseline_window_losses"]
    for name in ARMS:
        model, prior = build(name, placement.SEEDS[0], scale)
        observed = placement.evaluate(model, prior, validation)["window_losses"]
        if np.max(np.abs(np.asarray(observed) - inherited[str(placement.SEEDS[0])])) > 5e-12:
            raise ValueError(f"{name} changes the identity density")
    training = torch.cat([wind.jitter(cohorts["train"]["windows"], seed) for seed in wind.TRAIN_JITTER]).cuda()
    log = ROOT / "runs.jsonl"
    records = [json.loads(row) for row in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
    seen = {(row["seed"], row["name"]) for row in records}
    if len(seen) != len(records) or not seen <= {(s, x) for s in placement.SEEDS for x in ARMS}:
        raise ValueError("duplicate or unrelated fit recorded")
    for row in records:
        path = ROOT / f"{row['name']}_{row['seed']}.pt"
        if file_sha256(path) != row["checkpoint_sha256"]:
            raise ValueError("a saved fit changed")
    for seed in placement.SEEDS:
        for name in ARMS:
            if (seed, name) in seen:
                continue
            row = fit_once(name, seed, scale, training, validation)
            records.append(row)
            with log.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            print(seed, name, row["validation"]["mean_nll_nats_per_coord"], flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    output = summaries(records, [row for row in prospective.rows() if row["budget"] == "updates"],
                       cohorts["development"]["months"])
    wind.write(summary_path, output)


if __name__ == "__main__":
    main()
