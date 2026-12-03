import gc
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from experiments.captured_flow_update import CapturedFlowUpdate
from src.baselines.coupling import AttentionSplineCoupling
from src.candidates.pair_metric_cycle_phase import FixedPairMetricCyclePhase, PairMetricCyclePhase
from src.evaluators.changed_layout_cycle_teacher import ChangedLayoutCycleTeacher


OUTPUT = Path(__file__).parent / "results" / "stage_e_pair_metric_density_v1"
CONFIG = {"seeds": [6679, 6691, 6703], "training_length": 32, "test_lengths": [32, 128, 512],
          "train_examples": 8192, "held_examples": 1536, "batch": 96, "updates": 1000, "wall_time": 8.0,
          "lr": 0.006, "teacher_seed": 4851, "held_seed": 15499, "quadrature_rows": 32, "bootstrap_seed": 41317}
MODELS = ("adaptive_joint", "adaptive_local", "fixed_cross", "fixed_same", "dense_coupling")
BUDGETS = ("updates", "wall_time")
DEVICE = "cuda"
ACTIVE_SEED = None


def reverse_within_pairs(state):
    return state.unflatten(-2, (-1, 2)).flip(-2).flatten(-3, -2)


class TwoCycleEncoder(nn.Module):
    def __init__(self, mode):
        super().__init__()
        adaptive = mode.startswith("adaptive_")
        kind = PairMetricCyclePhase if adaptive else FixedPairMetricCyclePhase
        context = "local" if mode == "adaptive_local" else "factored"
        settings = {"width": 8, "limit": 0.97, "floor": 0.15, "damping": 0.08,
                    "positional": True, "context": context}
        self.first = kind(**settings)
        self.second = FixedPairMetricCyclePhase(**settings)
        self.use_cross_layout = mode != "fixed_same"

    def _first(self, state, inverse):
        if self.use_cross_layout:
            state = reverse_within_pairs(state)
        state, ld = self.first.inverse(state) if inverse else self.first(state)
        if self.use_cross_layout:
            state = reverse_within_pairs(state)
        return state, ld

    def forward(self, state):
        coded, ld = self._first(state, True)
        out, ld_second = self.second.inverse(coded)
        return out, ld + ld_second

    def inverse(self, latent):
        decoded, ld = self.second(latent)
        out, ld_first = self._first(decoded, False)
        return out, ld + ld_first


class PairedSplineEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(AttentionSplineCoupling(4, width=4, heads=2, positional=True, bins=4, bound=5.0)
                                    for _ in range(3))

    def _transform(self, state, inverse):
        groups = state.unflatten(-2, (-1, 2))
        ld = state.new_zeros(state.shape[:-2])
        indices = reversed(range(len(self.layers))) if inverse else range(len(self.layers))
        for i in indices:
            if i % 2:
                groups = groups.flip(-2)
            transform = self.layers[i] if inverse else self.layers[i].inverse
            groups, term = transform(groups.flatten(-2))
            groups = groups.unflatten(-1, (2, 2))
            if i % 2:
                groups = groups.flip(-2)
            ld = ld + term
        return groups.flatten(-3, -2), ld

    def forward(self, state):
        return self._transform(state, False)

    def inverse(self, latent):
        return self._transform(latent, True)


def model_for(name):
    return PairedSplineEncoder() if name == "dense_coupling" else TwoCycleEncoder(name)


@torch.no_grad()
def held_data(teacher, archived):
    sampled = {}
    controls = {}
    for length in CONFIG["test_lengths"]:
        generator = torch.Generator().manual_seed(CONFIG["held_seed"] + 31 * length)
        exact = teacher.sample(CONFIG["held_examples"], length, generator=generator, dtype=torch.float64)
        data = exact.float()
        truth = teacher.log_density(data.double())
        independent = teacher.sample_base(24, length, generator=generator, dtype=torch.float32)
        sampled[length] = (data.to(DEVICE), truth, independent.to(DEVICE))
        if archived is None:
            radii_rng = torch.Generator().manual_seed(4361 + length)
            radii = teacher.sample_radii(CONFIG["quadrature_rows"], length, generator=radii_rng)
            bounds = teacher.population_floor(radii, nodes=64)
            dim = 2 * length
            controls[length] = {
                "population_factorized_lower": float(bounds["product_kl_lower"].mean()) / dim,
                "population_same_layout_lower": float(bounds["same_layout_kl_lower"].mean()) / dim,
                "population_factorized_quadrature": float(bounds["product_kl_quadrature"].mean()) / dim,
                "held_matched_teacher_fixed": float((truth - teacher.control_log_density(data.double())).mean()) / dim,
                "held_product_quadrature": float((truth - teacher.control_log_density(data.double(), "product")).mean()) / dim,
            }
    return sampled, controls


@torch.no_grad()
def score(model, teacher, held):
    summary = {}
    for length, (data, truth, independent) in held.items():
        estimates = []
        for batch in data.split(96):
            latent, ld = model(batch)
            estimates.append((teacher.base_log_density(latent) + ld).double().cpu())
        excess = (truth - torch.cat(estimates)) / (length * 2)
        x = data[:len(independent)]
        y, fwd = model(x)
        closed_x, inv = model.inverse(y)
        auxiliary, before = model.inverse(independent)
        closed_y, after = model(auxiliary)
        relative = max(float(((x - closed_x).abs() / (1 + x.abs())).max()),
                       float(((independent - closed_y).abs() / (1 + independent.abs())).max()))
        closures = max(float((fwd + inv).abs().max()), float((before + after).abs().max()))
        assert excess.isfinite().all() and relative < 8e-5 and closures < 5e-3, (length, relative, closures)
        summary[length] = {"excess_nats_per_coord": float(excess.mean()), "excess_per_sample": excess.tolist(),
                           "logdet_closure_max": closures, "scaled_state_closure_max": relative}
    return summary


def fit(name, budget, seed, teacher, training, held):
    torch.manual_seed(seed)
    model = model_for(name).to(DEVICE)
    batch = CONFIG["batch"]
    updater = CapturedFlowUpdate(model, training[:batch], CONFIG["lr"], 0.0, training.shape[-2] * 2,
                                 density=teacher.base_log_density)
    random = torch.Generator(device=DEVICE).manual_seed(seed + 8047)
    count = 0
    elapsed = 0.0
    start = time.perf_counter()
    while (count < CONFIG["updates"] if budget == "updates" else elapsed < CONFIG["wall_time"]):
        steps = min(8, CONFIG["updates"] - count) if budget == "updates" else 8
        indices = torch.randint(len(training), (steps, batch), device=DEVICE, generator=random)
        for inputs in training[indices].unbind(0):
            updater(inputs)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        count += steps
    setup, loss = updater.setup_seconds, float(updater.loss)
    del updater
    metrics = score(model, teacher, held)
    return {"name": name, "budget": budget, "seed": seed, "updates": count, "setup_seconds": setup,
            "training_seconds": elapsed, "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "training_loss": loss, "held": metrics}


def summarize(runs):
    rng = np.random.default_rng(CONFIG["bootstrap_seed"])
    size = CONFIG["held_examples"]
    bootstrap = rng.integers(size, size=(1600, size))
    result = {}
    for budget in BUDGETS:
        rows = [row for row in runs if row["budget"] == budget]
        result[budget] = {}
        for length in CONFIG["test_lengths"]:
            key = str(length)
            records = {name: sorted((row for row in rows if row["name"] == name), key=lambda row: row["seed"])
                       for name in MODELS}
            arrays = {name: np.asarray([row["held"][key]["excess_per_sample"] for row in group])
                      for name, group in records.items()}
            layout = {}
            for name, scores in arrays.items():
                difference = (scores - arrays["adaptive_joint"]).mean(axis=0)
                draws = difference[bootstrap].mean(axis=-1)
                layout[name] = {"excess_nats_per_coord": float(scores.mean()),
                                "seed_sd": float(scores.mean(axis=-1).std(ddof=1)),
                                "minus_adaptive_joint": float(difference.mean()),
                                "paired_held_95": np.quantile(draws, (0.025, 0.975)).tolist(),
                                "mean_updates": statistics.mean(row["updates"] for row in records[name])}
            result[budget][key] = layout
    return result


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    OUTPUT.mkdir(parents=True, exist_ok=True)
    configuration = CONFIG | {"models": list(MODELS), "budgets": list(BUDGETS),
                              "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__)}
    settings = OUTPUT / "config.json"
    if settings.exists():
        assert json.loads(settings.read_text(encoding="utf-8")) == configuration
    else:
        write(settings, configuration)
    teacher = ChangedLayoutCycleTeacher(CONFIG["teacher_seed"])
    controls_path = OUTPUT / "controls.json"
    held, controls = held_data(teacher, controls_path if controls_path.exists() else None)
    if controls:
        write(controls_path, controls)
    path = OUTPUT / "runs.jsonl"
    runs = [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    seen = {(row["seed"], row["budget"], row["name"]) for row in runs}
    for seed in CONFIG["seeds"] if ACTIVE_SEED is None else [ACTIVE_SEED]:
        generator = torch.Generator().manual_seed(seed + 9121)
        training = teacher.sample(CONFIG["train_examples"], CONFIG["training_length"], generator=generator,
                                  dtype=torch.float32).to(DEVICE)
        for budget in BUDGETS:
            for name in MODELS:
                if (seed, budget, name) in seen:
                    continue
                row = fit(name, budget, seed, teacher, training, held)
                with path.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(row, allow_nan=False) + "\n")
                runs.append(json.loads(json.dumps(row)))
                print(seed, budget, name, row["updates"], row["held"][512]["excess_nats_per_coord"], flush=True)
                gc.collect()
                torch.cuda.empty_cache()
    if len(runs) == len(CONFIG["seeds"]) * len(BUDGETS) * len(MODELS):
        write(OUTPUT / "summary.json", summarize(runs))


if __name__ == "__main__":
    main()
