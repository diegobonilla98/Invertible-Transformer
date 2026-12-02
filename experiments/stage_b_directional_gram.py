import json
import math
import statistics
import time
from pathlib import Path

import torch

from src.candidates.directional_gram import DirectionalGramAttention
from src.candidates.gram_adaptive import GramAdaptive
from src.evaluators.mathematics import directional_check, examine


ROOT = Path(__file__).parent / "results"
OUTPUT = ROOT / "stage_b_directional_gram_v1"
CONFIG = {
    "features": 6, "tokens": 12, "larger_tokens": 24, "steps": 400, "batch_size": 96,
    "train_size": 4096, "test_size": 768, "learning_rate": 0.006,
    "seeds": [113, 227, 349], "models": ["constant", "pool", "linear", "softmax"],
}


@torch.no_grad()
def dense_teacher(x):
    n = x.shape[-2]
    z = x[..., 0]
    s = z.square().sum(dim=-1)
    total = x.square().sum(dim=(-2, -1))
    unit = z * (n / s.clamp_min(1e-12)).sqrt()[..., None]
    angle = (torch.arange(n, device=x.device, dtype=x.dtype) + 0.5) * (2 * math.pi / n)
    query = (1 + 0.75 * angle.sin()) * (1.7 * unit).tanh()
    key = (0.25 + 0.75 * angle.cos()) * (1.9 * unit).tanh()
    value = (0.25 + (2 * angle).cos()) * (0.7 * unit + 0.3).tanh()
    weights = (3.2 * query[..., :, None] * key[..., None, :]).softmax(dim=-1)
    contrast = (weights @ value[..., None]).squeeze(-1).mean(dim=-1) - value.mean(dim=-1)
    gain = 0.78 * (9 * contrast).tanh()
    stretch = (1 + gain * s / (1 + total)).sqrt()
    outer = z[..., :, None] * z[..., None, :]
    perturbation = ((gain / ((1 + total) * (1 + stretch)))[..., None, None] * outer) @ x
    return x + perturbation, gain


def samples(count, tokens, seed):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(count, tokens, CONFIG["features"], generator=generator)
    x[..., 0] *= 2.4
    target, gain = dense_teacher(x)
    return x, target, gain


def build_model(name):
    features = CONFIG["features"]
    if name == "constant":
        return GramAdaptive(features, strength=0.0, trainable_direction=False)
    return DirectionalGramAttention(features, kernel=name, trainable_direction=False, positional=True)


@torch.no_grad()
def evaluate(model, data):
    x, expected, gain = data
    output, ld = model(x)
    inverse, ild = model.inverse(output)
    expected_preimage, _ = model.inverse(expected)
    z = x[..., 0]
    projected = z / (1 + x.square().sum(dim=(-2, -1))).sqrt()[..., None]
    prediction = model._strength(projected, projected.square().sum(dim=-1))
    return {
        "relative_target_displacement_mse": float((expected - output).square().sum() /
                                                  (expected - x).square().sum()),
        "relative_inverse_target_displacement_mse": float((expected_preimage - x).square().sum() /
                                                          (expected - x).square().sum()),
        "gain_rmse": float((prediction - gain).square().mean().sqrt()),
        "teacher_gain_standard_deviation": float(gain.std()),
        "mean_absolute_logdet_closure": float((ld + ild).abs().mean()),
        "max_relative_roundtrip_per_example": float(((inverse - x).norm(dim=(-2, -1)) /
                                                     x.norm(dim=(-2, -1))).max()),
    }


def train(name, seed, training, test, longer):
    torch.manual_seed(seed)
    model = build_model(name)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["learning_rate"], weight_decay=1e-4)
    generator = torch.Generator().manual_seed(4200 + seed)
    starts, targets, _ = training
    baseline = (targets - starts).square().mean()
    started = time.perf_counter()
    for _ in range(CONFIG["steps"]):
        indices = torch.randint(len(starts), (CONFIG["batch_size"],), generator=generator)
        prediction, _ = model(starts[indices])
        normalized_loss = (prediction - targets[indices]).square().mean() / baseline
        optimizer.zero_grad(set_to_none=True)
        normalized_loss.backward()
        optimizer.step()
    return {"model": name, "seed": seed, "parameters": sum(p.numel() for p in model.parameters()),
            "training_seconds": time.perf_counter() - started, "test": evaluate(model, test),
            "double_length": evaluate(model, longer)}


def verify():
    torch.manual_seed(3661)
    records = []
    for kernel in ("softmax", "linear", "pool"):
        for tokens, features, case in ((5, 3, "generic"), (3, 5, "wide"), (4, 3, "near_zero_probe"),
                                      (4, 3, "zero_probe"), (1, 3, "singleton")):
            model = DirectionalGramAttention(features, kernel=kernel, trainable_direction=False).double()
            x = torch.randn(tokens, features, dtype=torch.float64)
            y = torch.randn_like(x)
            if case == "near_zero_probe":
                x[..., 0] *= 1e-10
            if case == "zero_probe":
                x[..., 0] = 0
            check = examine(model, x, y)
            for key in ("inverse_forward_relative", "forward_inverse_independent_relative",
                        "forward_logdet_error", "inverse_logdet_error", "inverse_jacobian_product_error"):
                assert check[key] < 2e-12, (kernel, case, key, check[key])
            if case in ("generic", "wide"):
                for direction, state in ((1, x), (-1, y)):
                    finite_difference = directional_check(model, state, direction)
                    assert max(finite_difference.values()) < 2e-7, (kernel, case, direction, finite_difference)
            records.append({"kernel": kernel, "case": case, **check})
    (OUTPUT / "jacobians.json").write_text(json.dumps(records, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    torch.set_num_threads(2)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "config.json").write_text(json.dumps({**CONFIG, "torch": torch.__version__, "device": "cpu"},
                                                    indent=2) + "\n", encoding="utf-8")
    verify()
    results = OUTPUT / "runs.jsonl"
    rows = [json.loads(line) for line in results.read_text(encoding="utf-8").splitlines()] if results.exists() else []
    completed = {(row["seed"], row["model"]) for row in rows}
    with results.open("a", encoding="utf-8", buffering=1) as log:
        for seed in CONFIG["seeds"]:
            training = samples(CONFIG["train_size"], CONFIG["tokens"], seed + 10000)
            test = samples(CONFIG["test_size"], CONFIG["tokens"], seed + 20000)
            longer = samples(CONFIG["test_size"], CONFIG["larger_tokens"], seed + 30000)
            for name in CONFIG["models"]:
                if (seed, name) in completed:
                    continue
                row = train(name, seed, training, test, longer)
                log.write(json.dumps(row, allow_nan=False) + "\n")
                rows.append(row)
                print(name, seed, row["test"]["relative_target_displacement_mse"],
                      row["double_length"]["relative_target_displacement_mse"], flush=True)
    summary = {}
    metric = "relative_target_displacement_mse"
    for name in CONFIG["models"]:
        group = [row for row in rows if row["model"] == name]
        summary[name] = {scope: {"mse_mean": statistics.mean(row[scope][metric] for row in group),
                                 "mse_sd": statistics.stdev(row[scope][metric] for row in group)}
                         for scope in ("test", "double_length")}
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
