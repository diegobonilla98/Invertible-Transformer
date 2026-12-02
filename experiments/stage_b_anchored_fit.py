import json
import statistics
import time
from pathlib import Path

import torch

from experiments.stage_b_budgeted_flow import Teacher as AmplitudeTeacher
from experiments.stage_b_weighted_pair import TEACHER as ROTATION
from experiments.stage_b_weighted_pair import distractors, error_fraction, pair_slice, round_trip, sample
from src.architectures.budgeted_fit import BudgetedFeatureTransport, BudgetedPairedRotation, BudgetedSequenceFlow
from src.architectures.fit import SequenceFlow
from src.candidates.weighted_paired_rotation import WeightedPairedRotation
from src.evaluators.mathematics import examine


ROOT = Path(__file__).parent / "results"
OUTPUT = ROOT / "stage_b_anchored_fit_v1"
CONFIG = {
    "seeds": [113, 227, 349], "models": ["weighted_3", "weighted_9", "uniform_9"], "depth": 2, "width": 6,
    "features": 4, "heads": 2, "bins": 6, "bound": 3.0, "source_floor": 0.18,
    "train_examples": 2400, "test_examples": 256, "batch_size": 64, "steps": 240,
    "learning_rate": 0.0075, "logdet_weight": 0.2, "threads": 2, "longer_tokens": 512,
}


class IndependentTarget:
    def __call__(self, x):
        return target(x)

    def inverse(self, y):
        return target(y, inverse=True)


def target(x, inverse=False):
    if inverse:
        return AmplitudeTeacher.amplitudes(ROTATION.inverse(x)[0], -1)
    scaled, det = AmplitudeTeacher.amplitudes(x, 1)
    return ROTATION(scaled)[0], det


def build_model(name):
    d, depth, width = (CONFIG[key] for key in ("features", "depth", "width"))
    budget = float(name[-1])
    if name.startswith("weighted"):
        return BudgetedSequenceFlow(d, depth, budget, heads=CONFIG["heads"], width=width, bins=CONFIG["bins"],
                                    positional=False, weight_bound="schatten4", source_floor=CONFIG["source_floor"])
    stages = iter(range(depth))
    per_operation = budget / (3 * depth)

    def mixer_factory():
        level = next(stages)
        if name == "fixed_angle_limit_9":
            return WeightedPairedRotation(d, CONFIG["heads"], width, level, False, floor=CONFIG["source_floor"],
                                          context_limit=1.15, virtual_floor=True)
        return BudgetedPairedRotation(d, per_operation, CONFIG["heads"], width, level, False, "schatten4")

    def feature_factory(channels):
        return BudgetedFeatureTransport(channels, per_operation, per_operation, CONFIG["bins"], CONFIG["bound"],
                                        zero_anchor=True)

    return SequenceFlow(d, mixer_factory, depth, feature_factory=feature_factory)


@torch.no_grad()
def measure(model, x, x_loc, y, y_loc):
    expected, expected_ld = target(x)
    expected_inverse, expected_ild = target(y, inverse=True)
    actual, logdet = model(x)
    actual_inverse, inverse_logdet = model.inverse(y)
    rec_x, rec_ld = model.inverse(actual)
    rec_y, inv_ld = model(actual_inverse)
    receiver = x_loc[:, 0]
    inverse_receiver = y_loc[:, 0]
    count = x.shape[-2] * x.shape[-1]
    return {
        "forward_relative_mse": error_fraction(actual, expected, x),
        "independent_inverse_relative_mse": error_fraction(actual_inverse, expected_inverse, y),
        "receiver_relative_mse": error_fraction(pair_slice(actual, receiver), pair_slice(expected, receiver),
                                                pair_slice(x, receiver)),
        "inverse_receiver_relative_mse": error_fraction(pair_slice(actual_inverse, inverse_receiver),
                                                        pair_slice(expected_inverse, inverse_receiver),
                                                        pair_slice(y, inverse_receiver)),
        "forward_inverse_max_relative": round_trip(x, rec_x),
        "independent_inverse_forward_max_relative": round_trip(y, rec_y),
        "logdet_closure_max": max(float((logdet + rec_ld).abs().max()), float((inverse_logdet + inv_ld).abs().max())),
        "forward_logdet_rmse_per_coordinate": float((expected_ld - logdet).square().mean().sqrt() / count),
        "inverse_logdet_rmse_per_coordinate": float((expected_ild - inverse_logdet).square().mean().sqrt() / count),
    }


def fit(name, seed, x, expected, expected_ld, test, longer, factory=build_model, diagnostics=None):
    torch.manual_seed(seed)
    model = factory(name)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["learning_rate"])
    generator = torch.Generator().manual_seed(seed + 50055)
    map_scale = (x - expected).square().mean()
    determinant_scale = expected_ld.square().mean()
    started = time.perf_counter()
    for _ in range(CONFIG["steps"]):
        indices = torch.randint(len(x), (CONFIG["batch_size"],), generator=generator)
        out, ld = model(x[indices])
        objective = (out - expected[indices]).square().mean() / map_scale
        objective = objective + CONFIG["logdet_weight"] * (ld - expected_ld[indices]).square().mean() / determinant_scale
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        optimizer.step()
    row = {"seed": seed, "model": name, "parameters": sum(parameter.numel() for parameter in model.parameters()),
           "training_seconds": time.perf_counter() - started, "test": measure(model, *test),
           "longer": measure(model, *longer)}
    if diagnostics is not None:
        row["context_diagnostics"] = diagnostics(model, test[0])
    return row


def run_study(output, models, factory=build_model, diagnostics=None):
    torch.set_num_threads(CONFIG["threads"])
    output.mkdir(parents=True, exist_ok=True)
    config = output / "config.json"
    settings = {**CONFIG, "models": models, "torch": str(torch.__version__), "device": "cpu"}
    if config.exists():
        assert json.loads(config.read_text(encoding="utf-8")) == settings
    else:
        config.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    path = output / "runs.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    completed = {(row["seed"], row["model"]) for row in rows}
    with path.open("a", encoding="utf-8", buffering=1) as stream:
        for seed in CONFIG["seeds"]:
            x, _ = sample(CONFIG["train_examples"], seed + 10000)
            a, ai = sample(CONFIG["test_examples"], seed + 20000)
            b, bi = sample(CONFIG["test_examples"], seed + 30000)
            expected, ld = target(x)
            longer_a = distractors(a, ai, CONFIG["longer_tokens"], seed + 64000, "exact_zero")
            longer_b = distractors(b, bi, CONFIG["longer_tokens"], seed + 67000, "exact_zero")
            for name in models:
                if (seed, name) in completed:
                    continue
                row = fit(name, seed, x, expected, ld, (a, ai, b, bi), (longer_a, ai, longer_b, bi),
                          factory=factory, diagnostics=diagnostics)
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                rows.append(row)
                print(seed, name, row["test"]["receiver_relative_mse"], row["longer"]["receiver_relative_mse"],
                      flush=True)
    report = {}
    for name in models:
        group = [row for row in rows if row["model"] == name]
        report[name] = {scope: {key: statistics.mean(item[scope][key] for item in group) for key in group[0][scope]}
                        for scope in ("test", "longer")}
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    run_study(OUTPUT, CONFIG["models"])
    x, _ = sample(1, 14867, dtype=torch.float64)
    y, _ = sample(1, 22797, dtype=torch.float64)
    check = examine(IndependentTarget(), x[0], y[0])
    keys = ("inverse_forward_relative", "forward_inverse_independent_relative",
            "forward_logdet_error", "inverse_logdet_error", "inverse_jacobian_product_error")
    assert max(check[key] for key in keys) < 2e-12
    (OUTPUT / "teacher_audit.json").write_text(json.dumps(check, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
