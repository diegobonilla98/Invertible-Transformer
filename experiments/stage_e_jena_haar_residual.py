import copy
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from experiments import stage_e_jena_odds_transformer as temporal
from experiments.captured_flow_update import CapturedFlowUpdate, apply_training_update
from experiments.jena_phase_after_odds_diagnostic import evaluate, fit_moment
from experiments.jena_wind_dependency_decomposition import load_development, monthly_bootstrap
from experiments.stage_d_feature_backend import use_fused_feature_evaluator
from src.architectures.fit import SequenceFlow
from src.architectures.spline_transport import SplineFeatureTransport
from src.candidates.energy_odds_tree import EnergyOddsTree
from src.candidates.haar_energy_calibration import HaarConjugate
from src.candidates.harmonic_phase_edges import HarmonicPhaseEdges
from src.candidates.pair_metric_cycle_phase import FixedPairMetricCyclePhase, PairMetricCyclePhase


ROOT = Path(__file__).parent / "results"
OUTPUT = ROOT / "stage_e_jena_haar_residual_v1"
REFERENCE = ROOT / "jena_post_odds_exact_haar.json"
CONFIG = {"seeds": [2411, 2417, 2423], "steps": 600, "seconds": 8.0, "batch": 96, "lr": 0.0025,
          "bootstrap_draws": 4000, "bootstrap_seed": 24809}
MODELS = ("lag_joint", "lag_local", "metric_joint", "metric_fixed", "shared_dense_spline", "shared_linear_affine")
BUDGETS = ("updates", "wall_time")
DEVICE = "cuda"
ACTIVE_SEED = None


class FrozenPrefix(nn.Module):
    def __init__(self, odds, haar):
        super().__init__()
        self.odds, self.haar = odds, haar

    def forward(self, inputs):
        state, first = self.odds(inputs)
        out, second = self.haar(state)
        return out, first + second

    def inverse(self, outputs):
        state, first = self.haar.inverse(outputs)
        out, second = self.odds.inverse(state)
        return out, first + second


class PairReflection(nn.Module):
    def __init__(self, transform):
        super().__init__()
        self.transform = transform

    def _relayout(self, x):
        return x.unflatten(-2, (-1, 2)).flip(-2).flatten(-3, -2)

    def forward(self, x):
        y, ld = self.transform(self._relayout(x))
        return self._relayout(y), ld

    def inverse(self, y):
        x, ld = self.transform.inverse(self._relayout(y))
        return self._relayout(x), ld


def build(name):
    if name.startswith("shared_"):
        return temporal.build(name)
    levels = iter(range(2))

    def mixer():
        level = next(levels)
        if name.startswith("lag_"):
            return HarmonicPhaseEdges(topology="adjacent", level=level, order=1, heads=2, width=40,
                                      conditioning="attention" if name == "lag_joint" else "local")
        kind = PairMetricCyclePhase if name == "metric_joint" and level else FixedPairMetricCyclePhase
        layer = kind(width=22, positional=True)
        return PairReflection(layer) if level else layer

    def feature(width):
        return SplineFeatureTransport(width, bins=8, bound=4.0)

    return use_fused_feature_evaluator(SequenceFlow(2, mixer, 2, feature_factory=feature))


@torch.no_grad()
def prepare(windows):
    temporal.DEVICE = DEVICE
    train, validation, correction, base, odds, _, _ = temporal.prepare_data(windows)
    archive = json.loads(REFERENCE.read_text(encoding="utf-8"))
    reference = next(arm for arm in archive["arms"] if arm["name"] == "haar_odds")
    layer = EnergyOddsTree(2, group_size=128).set_strengths(tuple(reference["strengths"])).requires_grad_(False)
    prefix = FrozenPrefix(odds, HaarConjugate(layer.to(DEVICE)))
    train, _ = temporal.transform_batch(prefix, train)
    held, ld = temporal.transform_batch(prefix, validation)
    scores = (-(base.log_density(held) + ld + correction) / (held.shape[-2] * held.shape[-1])).double().cpu()
    assert abs(float(scores.mean()) - reference["nll"]) < 2e-6
    decoded, reverse = prefix.inverse(held[:32])
    closure = {"state": float((decoded - validation[:32]).abs().max()), "logdet": float((reverse + ld[:32]).abs().max())}
    assert closure["state"] < 1e-4 and closure["logdet"] < 1e-3
    calibration = {"static_nll": float(scores.mean()), "static_window_losses": scores.tolist(), "closure": closure,
                   "haar_strengths": reference["strengths"], "reference_fp64": reference["nll"]}
    return train, validation, held, correction, base, prefix, calibration


def audit(name, data, base, factory=build):
    torch.manual_seed(82719)
    eager = temporal.ScoreDirection(factory(name).to(DEVICE))
    replay = copy.deepcopy(eager)
    dim = data.shape[-2] * data.shape[-1]
    opt = torch.optim.AdamW(eager.parameters(), lr=CONFIG["lr"], weight_decay=0, capturable=True)
    batch = CONFIG["batch"]
    updater = CapturedFlowUpdate(replay, data[:batch], CONFIG["lr"], 0.0, dim, base.log_density)
    difference = []
    for samples in data[:3 * batch].split(batch):
        opt.zero_grad(set_to_none=True)
        expected = apply_training_update(eager, opt, samples, dim, base.log_density)
        observed = updater(samples)
        difference.append(float((expected - observed).abs()))
    with torch.no_grad():
        expected, ld = eager(data[:24])
        observed, replay_ld = replay(data[:24])
    report = {"loss_max": max(difference), "state_max": float((observed - expected).abs().max()),
              "logdet_max": float((ld - replay_ld).abs().max())}
    assert max(report.values()) < 2e-4, report
    return report


def fit(name, budget, seed, training, validation, correction, prior, prefix, factory=build, output=OUTPUT):
    torch.manual_seed(seed)
    model = factory(name).to(DEVICE)
    batch = CONFIG["batch"]
    dim = validation.shape[-2] * validation.shape[-1]
    updater = CapturedFlowUpdate(temporal.ScoreDirection(model), training[:batch], CONFIG["lr"], 0.0, dim,
                                 prior.log_density)
    random = torch.Generator(device=DEVICE).manual_seed(seed + 6607)
    count, elapsed = 0, 0.0
    start = time.perf_counter()
    while (count < CONFIG["steps"] if budget == "updates" else elapsed < CONFIG["seconds"]):
        steps = min(8, CONFIG["steps"] - count) if budget == "updates" else 8
        indices = torch.randint(len(training), (steps, batch), device=DEVICE, generator=random)
        for data in training[indices].unbind(0):
            updater(data)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        count += steps
    setup, loss = updater.setup_seconds, float(updater.loss)
    del updater
    held = temporal.score(temporal.FrozenOddsFlow(prefix, model), validation, correction, prior,
                          torch.Generator(device=DEVICE).manual_seed(24919))
    assert np.isfinite(held["window_losses"]).all() and held["state_closure_max"] < 2e-4 and held["logdet_closure_max"] < 1e-2
    checkpoint = f"{budget}_{name}_{seed}.pt"
    torch.save(model.state_dict(), output / checkpoint)
    return {"name": name, "seed": seed, "budget": budget, "updates": count, "setup_seconds": setup,
            "training_seconds": elapsed, "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "training_loss": loss, "validation": held, "local_checkpoint": checkpoint}


def summarize(runs, months, calibration, models=MODELS, budgets=BUDGETS):
    random = np.random.default_rng(CONFIG["bootstrap_seed"])
    size = len(np.unique(months))
    draws = random.integers(size, size=(CONFIG["bootstrap_draws"], size))
    result = {}
    for budget in budgets:
        rows = [row for row in runs if row["budget"] == budget]
        scores = {name: np.asarray([row["validation"]["window_losses"] for row in rows if row["name"] == name])
                  for name in models}
        references = scores | {"static_haar": np.asarray([calibration["static_window_losses"]])}
        result[budget] = {
            name: {"validation_nll": float(score.mean()), "seed_sd": float(score.mean(axis=-1).std(ddof=1)),
                   "paired": {key: monthly_bootstrap(score.mean(axis=0), ref.mean(axis=0), months, draws)
                              for key, ref in references.items()}}
            for name, score in scores.items()
        }
    return result


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main(factory=build, models=MODELS, output=OUTPUT, audit_names=("lag_joint", "metric_joint"),
         phase_probe=True, active_seed=None, budgets=BUDGETS):
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    output.mkdir(parents=True, exist_ok=True)
    windows = load_development()
    start = time.perf_counter()
    train, validation, held, correction, base, prefix, calibration = prepare(windows)
    calibration["prepare_seconds"] = time.perf_counter() - start
    config = CONFIG | {"models": list(models), "budgets": list(budgets), "dataset_sha256": temporal.SHA256,
                       "development_windows": len(validation), "gpu": torch.cuda.get_device_name()}
    config_path = output / "config.json"
    if config_path.is_file():
        assert json.loads(config_path.read_text(encoding="utf-8")) == config
        earlier = json.loads((output / "calibration.json").read_text(encoding="utf-8"))
        assert abs(earlier["static_nll"] - calibration["static_nll"]) < 1e-8
    else:
        write(config_path, config)
        write(output / "calibration.json", calibration)
    probe_file = output / "phase_probe.json"
    if phase_probe and not probe_file.is_file():
        original_train = train[:len(windows["train"][0])].cpu().double()
        remaining = held.cpu().double()
        probe = {layout: evaluate(remaining, layout, fit_moment(original_train, layout))
                 for layout in ("adjacent", "adjacent_offset", "banked", "random_matching")}
        write(probe_file, probe)
    audit_file = output / "capture_audit.json"
    if not audit_file.is_file():
        write(audit_file, {name: audit(name, train, base, factory) for name in audit_names})
    print("static", calibration["static_nll"], flush=True)
    path = output / "runs.jsonl"
    runs = [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines()] if path.is_file() else []
    seen = {(row["seed"], row["budget"], row["name"]) for row in runs}
    selected_seed = ACTIVE_SEED if active_seed is None else active_seed
    for seed in CONFIG["seeds"] if selected_seed is None else [selected_seed]:
        turn = seed % len(models)
        for budget in budgets:
            for name in models[turn:] + models[:turn]:
                if (seed, budget, name) in seen:
                    continue
                row = fit(name, budget, seed, train, validation, correction, base, prefix, factory, output)
                with path.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(row, allow_nan=False) + "\n")
                runs.append(row)
                print(seed, budget, name, row["validation"]["mean_nll_nats_per_coord"], flush=True)
                gc.collect()
                torch.cuda.empty_cache()
    if len(runs) == len(CONFIG["seeds"]) * len(budgets) * len(models):
        months = windows["validation"][1].astype("datetime64[M]")
        write(output / "summary.json", summarize(runs, months, calibration, models, budgets))


if __name__ == "__main__":
    main()
