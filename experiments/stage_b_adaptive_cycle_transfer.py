import hashlib
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch import nn

from src.candidates.adaptive_overlap_cycle_phase import AdaptiveOverlapCyclePhase


FOLDER = Path(__file__).parent
PROTOCOL = FOLDER.parent / "research" / "adaptive_cycle_stage_b_protocol.md"
OUTPUT = FOLDER / "results" / "stage_b_adaptive_cycle_transfer_v1"
CONFIG = {"seeds": (6539, 6571, 6599), "train_length": 64, "test_lengths": (64, 256, 512),
          "train_examples": 4096, "held_examples": 384, "batch_size": 32, "width": 8,
          "steps": 200, "learning_rate": 0.012, "cpu_threads": 2, "floor": 0.15, "tail": 0.1}
MODELS = ("adaptive_one", "fixed_one", "fixed_two_same", "fixed_two_shifted")


class FixedAllocationCycle(AdaptiveOverlapCyclePhase):
    def _phase_lift(self, log_weight, positive, negative, log_mass, rhs_ratio):
        delta = log_mass.exp() * rhs_ratio
        neighbor = delta.roll(-1, dims=-1)
        return torch.stack((delta + neighbor, delta - neighbor), dim=-1) / 4


class TwoCycles(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.first = layer(FixedAllocationCycle, CONFIG["width"] // 2)
        self.second = layer(FixedAllocationCycle, CONFIG["width"] // 2)
        self.shift = shift

    def forward(self, inputs):
        y, first_ld = self.first(inputs)
        y, second_ld = self.second(y.roll(self.shift, dims=-2))
        return y.roll(-self.shift, dims=-2), first_ld + second_ld

    def inverse(self, outputs):
        x, second_ld = self.second.inverse(outputs.roll(self.shift, dims=-2))
        x, first_ld = self.first.inverse(x.roll(-self.shift, dims=-2))
        return x, first_ld + second_ld


def layer(cls, width):
    return cls(width=width, floor=CONFIG["floor"], damping=CONFIG["tail"],
               geometry="adjacent", positional=False, context="factored")


def build(name):
    if name == "adaptive_one":
        return layer(AdaptiveOverlapCyclePhase, CONFIG["width"])
    if name == "fixed_one":
        return layer(FixedAllocationCycle, CONFIG["width"])
    return TwoCycles(1 if name == "fixed_two_shifted" else 0)


def dense_characters(count):
    result = np.zeros((count, 2 * count))
    for head in range(count):
        previous = (head - 1) % count
        result[head, 2 * head:2 * head + 2] = (1, 1)
        result[head, 2 * previous:2 * previous + 2] = (1, -1)
    return result


def thomas_woodbury(diagonal, edge, rhs):
    diagonal = diagonal.copy()
    batch, count = diagonal.shape
    reduced = np.zeros((batch, count, 3))
    reduced[..., 0] = rhs
    reduced[:, 0, 1] = edge[:, -1]
    reduced[:, -1, 2] = edge[:, -1]
    for vertex in range(1, count):
        ratio = edge[:, vertex - 1] / diagonal[:, vertex - 1]
        diagonal[:, vertex] -= ratio * edge[:, vertex - 1]
        reduced[:, vertex] -= ratio[:, None] * reduced[:, vertex - 1]
    reduced[:, -1] /= diagonal[:, -1, None]
    for vertex in range(count - 2, -1, -1):
        reduced[:, vertex] = (reduced[:, vertex] - edge[:, vertex, None] * reduced[:, vertex + 1]) / diagonal[:, vertex, None]
    solution, first, last = np.moveaxis(reduced, -1, 0)
    a, b = 1 + first[:, -1], last[:, -1]
    c, d = first[:, 0], 1 + last[:, 0]
    determinant = a * d - b * c
    first_factor = (d * solution[:, -1] - b * solution[:, 0]) / determinant
    last_factor = (a * solution[:, 0] - c * solution[:, -1]) / determinant
    return solution - first * first_factor[:, None] - last * last_factor[:, None]


def weights_to_cycle(weights):
    plus, minus = np.moveaxis(weights, -1, 0)
    totals = plus + minus
    return totals + np.roll(totals, 1, axis=-1), plus - minus


def teacher_center(energies):
    plus, minus = np.moveaxis(energies, -1, 0)
    previous_plus = np.roll(plus, 1, axis=-1)
    previous_minus = np.roll(minus, 1, axis=-1)
    global_energy = 0.5 * (plus + minus).mean(axis=-1, keepdims=True)
    real = (0.8 + 0.45 * np.cos(2 * math.pi * (plus - previous_minus))
            + 0.55 * np.tanh(4 * (global_energy - 0.45)) + 0.30 * (minus - previous_plus))
    imaginary = (-0.42 + 0.55 * np.sin(math.pi * (plus + previous_plus - 1))
                 + 0.45 * (minus - previous_minus))
    return 0.9 * (real + 1j * imaginary) / np.sqrt(1 + real**2 + imaginary**2)


def teacher_parameters(radius):
    energy = radius**2 / (1 + radius**2)
    weights = (CONFIG["floor"]**2 + radius**2)**-1
    positive, negative = np.moveaxis(weights, -1, 0)
    local = positive + negative
    diagonal = local + np.roll(local, 1, axis=-1)
    harmonic = 2 * positive * negative / local
    mass = harmonic + np.roll(harmonic, 1, axis=-1)
    soft_pair = (radius * np.sqrt(weights)).prod(axis=-1)
    guard = np.sqrt(mass / diagonal) * mass / (mass + CONFIG["tail"])
    amplitude = teacher_center(energy) * guard * soft_pair * np.roll(soft_pair, 1, axis=-1)
    mean_bank_energy = energy.mean(axis=-2)
    mixing = 0.84 + 0.10 * np.sin(math.pi * (mean_bank_energy[:, 0] - mean_bank_energy[:, 1]))
    return amplitude, weights, mixing


def polar_teacher(states, direction, allocation="teacher"):
    radius = abs(states).reshape(len(states), -1, 2)
    theta = np.angle(states).reshape(radius.shape)
    plus, minus = np.moveaxis(theta, -1, 0)
    q = np.exp(1j * (plus + minus + np.roll(plus - minus, 1, axis=-1)))
    amplitude, learner_weights, mixing = teacher_parameters(radius)
    factor = 1 + direction * amplitude.conj() * q
    delta = -2 * np.angle(factor)
    neighbor = np.roll(delta, -1, axis=-1)
    fixed_shift = 0.25 * np.stack((delta + neighbor, delta - neighbor), axis=-1)
    if allocation == "fixed":
        shift = fixed_shift
    else:
        weights = (0.27**2 + radius**2)**-1.22 if allocation == "teacher" else learner_weights
        diagonal, edge = weights_to_cycle(weights)
        dual = thomas_woodbury(diagonal, edge, delta)
        neighbor = np.roll(dual, -1, axis=-1)
        shift = weights * np.stack((dual + neighbor, dual - neighbor), axis=-1)
        if allocation == "teacher":
            shift = mixing[:, None, None] * shift + (1 - mixing[:, None, None]) * fixed_shift
    new = states * np.exp(1j * shift.reshape(states.shape))
    logdet = (np.log1p(-abs(amplitude)**2) - 2 * np.log(abs(factor))).sum(axis=-1)
    return new, logdet


def as_tensor(states):
    return torch.from_numpy(np.stack((states.real, states.imag), axis=-1)).float()


def sample_base(count, length, seed):
    generator = np.random.default_rng(seed)
    common = generator.uniform(-0.25, 0.25, size=(count, 1, 1))
    log_radius = generator.normal(0, 0.55, size=(count, length // 2, 2)) + common + np.array((-0.25, 0.25))
    phase = generator.uniform(-math.pi, math.pi, size=(count, length))
    return np.exp(log_radius.reshape(count, length) + 1j * phase)


def paired_data(count, length, seed, direction):
    bases = sample_base(count, length, seed)
    targets, logdet = polar_teacher(bases, direction)
    return bases, as_tensor(bases), as_tensor(targets), torch.from_numpy(logdet)


def teacher_checks():
    records = []
    for heads in (2, 3, 5, 16, 32, 128):
        raw = sample_base(16, 2 * heads, 1813 + heads)
        radii = abs(raw).reshape(len(raw), heads, 2)
        w = (0.27**2 + radii**2)**-1.22
        d, ed = weights_to_cycle(w)
        rhs = np.tanh(np.angle(raw[:, :heads]))
        solution = thomas_woodbury(d, ed, rhs)
        k = dense_characters(heads)
        dense = (k[None] * w.reshape(len(raw), 1, -1)) @ k.T
        expected = np.linalg.solve(dense, rhs[..., None]).squeeze(-1)
        error = float(abs(solution - expected).max())
        assert error < 1e-12
        errors, determinants = [], []
        for direction in (1, -1):
            mapped, ld = polar_teacher(raw, direction)
            restored, ild = polar_teacher(mapped, -direction)
            errors.append(float(abs(restored - raw).max()))
            determinants.append(float(abs(ld + ild).max()))
        assert max(*errors, *determinants) < 3e-12
        records.append({"heads": heads, "solver_comparison": error, "both_roundtrips": errors,
                        "both_determinant_closures": determinants})
    return records


def normalized_squared_error(estimate, target):
    return (estimate - target).square().sum(dim=(-2, -1)) / target.square().sum(dim=(-2, -1))


def character_angles(inputs):
    planes = torch.atan2(inputs[..., 1], inputs[..., 0]).unflatten(-1, (-1, 2))
    plus, minus = planes.unbind(dim=-1)
    difference = (plus - minus).roll(1, dims=-1)
    pair = plus + minus
    return pair + difference, pair - difference


def circle_error(delta):
    return 2 * (0.5 * delta).sin().abs()


def metrics(predicted, target, actual_ld, true_ld):
    predicted, target = predicted.double(), target.double()
    actual_head, actual_gauge = character_angles(predicted)
    target_head, target_gauge = character_angles(target)
    difference = (actual_ld.double() - true_ld) / target.shape[-2]
    return {"relative_cartesian_rmse": float(normalized_squared_error(predicted, target).sqrt().mean()),
            "logdet_rmse_nats_per_token": float(difference.square().mean().sqrt()),
            "logdet_bias_nats_per_token": float(difference.mean()),
            "quotient_rmse": float(circle_error(actual_head - target_head).square().mean().sqrt()),
            "gauge_rmse": float(circle_error(actual_gauge - target_gauge).square().mean().sqrt())}


def fixed_floor(inputs, targets):
    inputs, targets = inputs.double(), targets.double()
    _, base_gauge = character_angles(inputs)
    _, target_gauge = character_angles(targets)
    phase_gap = circle_error(base_gauge - target_gauge)
    pair_inverse_r2 = inputs.square().sum(dim=-1).reciprocal().unflatten(-1, (-1, 2)).sum(dim=-1)
    gauge_lip_squared = pair_inverse_r2 + pair_inverse_r2.roll(1, dims=-1)
    absolute_floor_squared = 0.5 * (phase_gap.square() / gauge_lip_squared).sum(dim=-1)
    return float((absolute_floor_squared / targets.square().sum(dim=(-2, -1))).sqrt().mean())


@torch.no_grad()
def predict(model, inputs, inverse):
    transform = model.inverse if inverse else model
    batch = min(96, max(24, 8192 // inputs.shape[-2]))
    outputs = [transform(part) for part in inputs.split(batch)]
    values, terms = zip(*outputs, strict=True)
    return torch.cat(values), torch.cat(terms)


@torch.no_grad()
def evaluate(model, forward_data, inverse_data):
    _, x, y, ld = forward_data
    _, other_y, other_x, other_ld = inverse_data
    moved, computed = predict(model, x, False)
    reversed_pair, paired_computed = predict(model, y, True)
    reversed_independent, independent_computed = predict(model, other_y, True)
    reconstructed, reconstructed_ld = predict(model, moved, True)
    return {"forward": metrics(moved, y, computed, ld),
            "paired_inverse": metrics(reversed_pair, x, paired_computed, -ld),
            "independent_inverse": metrics(reversed_independent, other_x, independent_computed, other_ld),
            "self_relative_roundtrip_error": float(normalized_squared_error(reconstructed, x).sqrt().mean()),
            "self_logdet_closure_max": float((computed + reconstructed_ld).abs().max())}


def oracle(forward_data, inverse_data):
    raw_x, x, y, ld = forward_data
    raw_y, other_y, other_x, other_ld = inverse_data
    reports = [{"allocation": "same_layout_floor", "forward": fixed_floor(x, y),
                "independent_inverse": fixed_floor(other_y, other_x)}]
    for allocation in ("native", "fixed"):
        estimate, computed = polar_teacher(raw_x, 1, allocation)
        inverse_estimate, inverse_computed = polar_teacher(raw_y, -1, allocation)
        reports.append({"allocation": allocation,
                        "forward": metrics(as_tensor(estimate), y, torch.from_numpy(computed), ld),
                        "independent_inverse": metrics(as_tensor(inverse_estimate), other_x,
                                                       torch.from_numpy(inverse_computed), other_ld)})
    return reports


def train(name, seed, data, held):
    torch.manual_seed(seed)
    model = build(name)
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["learning_rate"])
    rng = torch.Generator(device="cpu").manual_seed(seed + 5003)
    _, x, y, _ = data
    trace, history = [], []
    start = time.perf_counter()
    for step in range(1, CONFIG["steps"] + 1):
        indices = torch.randint(len(x), (CONFIG["batch_size"],), generator=rng)
        current_x, current_y = x[indices], y[indices]
        move, _ = model(current_x)
        restore, _ = model.inverse(current_y)
        loss = 0.5 * (normalized_squared_error(move, current_y).mean() + normalized_squared_error(restore, current_x).mean())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        trace.append(float(loss.detach()))
        if step % 50 == 0:
            history.append({"step": step, "recent_mean_loss": statistics.mean(trace[-50:])})
    elapsed = time.perf_counter() - start
    results = {str(length): evaluate(model, *datasets) for length, datasets in held.items()}
    return {"mode": name, "seed": seed, "learnable_parameters": sum(parameter.numel() for parameter in model.parameters()),
            "training_seconds": elapsed, "trace": history, "metrics": results}


def summarize(trials):
    summary = {}
    for length in CONFIG["test_lengths"]:
        selected = {}
        for name in MODELS:
            paired = [value["metrics"][str(length)]["forward"]["relative_cartesian_rmse"]
                      for value in trials if value["mode"] == name]
            adaptive = [value["metrics"][str(length)]["forward"]["relative_cartesian_rmse"]
                        for value in trials if value["mode"] == "adaptive_one"]
            delta = [a - b for a, b in zip(paired, adaptive, strict=True)]
            selected[name] = {"mean": statistics.mean(paired), "sample_sd": statistics.stdev(paired),
                              "paired_error_difference_from_adaptive_mean": statistics.mean(delta),
                              "paired_error_difference_from_adaptive_sample_sd": statistics.stdev(delta)}
        summary[str(length)] = selected
    return summary


def run():
    if OUTPUT.exists():
        raise FileExistsError(f"existing v1 evidence at {OUTPUT}")
    torch.set_num_threads(CONFIG["cpu_threads"])
    torch.set_num_interop_threads(CONFIG["cpu_threads"])
    checks = teacher_checks()
    OUTPUT.mkdir(parents=True, exist_ok=False)
    files = (Path(__file__), PROTOCOL, FOLDER.parent / "src" / "candidates" / "adaptive_overlap_cycle_phase.py")
    metadata = {"config": CONFIG, "device": "cpu", "torch": torch.__version__, "numpy": np.__version__,
                "protocol_source_sha256": {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in files},
                "teacher_checks": checks}
    (OUTPUT / "protocol_snapshot.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    trials = []
    all_oracles = {}
    for seed in CONFIG["seeds"]:
        data = paired_data(CONFIG["train_examples"], CONFIG["train_length"], seed + 10009, 1)
        held = {length: (paired_data(CONFIG["held_examples"], length, seed + 100003 + length, 1),
                         paired_data(CONFIG["held_examples"], length, seed + 200003 + length, -1))
                for length in CONFIG["test_lengths"]}
        all_oracles[str(seed)] = {str(length): oracle(*datasets) for length, datasets in held.items()}
        for name in MODELS:
            trial = train(name, seed, data, held)
            trials.append(trial)
            (OUTPUT / f"{name}_{seed}.json").write_text(json.dumps(trial, indent=2) + "\n", encoding="utf-8")
            primary = trial["metrics"]["256"]["forward"]["relative_cartesian_rmse"]
            print(f"{name} seed {seed} forward_256={primary:.6g} fit_seconds={trial['training_seconds']:.2f}", flush=True)
    report = {**metadata, "seeds": trials, "oracles": all_oracles, "forward_relative_rmse": summarize(trials)}
    (OUTPUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    with threadpool_limits(limits=CONFIG["cpu_threads"]):
        run()
