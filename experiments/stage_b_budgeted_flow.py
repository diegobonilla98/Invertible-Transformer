import json
import math
import statistics
import time
from pathlib import Path

import torch

from src.architectures.budgeted_fit import BudgetedSequenceFlow
from src.evaluators.mathematics import examine


OUTPUT = Path(__file__).parent / "results" / "stage_b_budgeted_flow_v1"
CONFIG = {
    "seeds": [113, 227, 349], "budgets": [0.18, 2.1, 9.0], "tokens": 8, "features": 4,
    "depth": 3, "heads": 2, "width": 5, "bins": 6, "bound": 3.0, "threads": 2,
    "steps": 280, "batch_size": 64, "learning_rate": 0.0075, "logdet_weight": 0.15,
    "train_examples": 2400, "test_examples": 512, "intervention_examples": 96,
    "teacher_log_scale": [0.72, -0.36, 0.54, 0.18], "teacher_shape": [1.32, 0.82, 1.30, 1.15],
    "teacher_base_angles": [0.59, -0.72], "teacher_rotation_strength": 0.93, "teacher_temperature": 2.9,
}


class Teacher:
    def __call__(self, x):
        z, logdet = self.amplitudes(x, 1)
        return self.rotate(z, 1), logdet

    def inverse(self, y):
        return self.amplitudes(self.rotate(y, -1), -1)

    @staticmethod
    def amplitudes(x, direction):
        log_scale = x.new_tensor(CONFIG["teacher_log_scale"])
        gamma = x.new_tensor(CONFIG["teacher_shape"]) - 1
        if direction == 1:
            z = x * log_scale.exp()
            e = z.square() / (1 + z.square())
            change = gamma * e
            gain_derivative = gamma * e * (1 - e) / (1 + change)
            result = z * (1 + change).sqrt()
        else:
            e_out = x.square() / (1 + x.square())
            root = (1 + 4 * gamma * e_out * (1 - e_out)).sqrt()
            change = 2 * gamma * e_out / (1 + root)
            gain_derivative = 4 * gamma * e_out * (1 - e_out) / (1 + root).square()
            result = x * (1 + change).rsqrt() * (-log_scale).exp()
        logdet = direction * (log_scale + 0.5 * torch.log1p(change) + torch.log1p(gain_derivative))
        return result, logdet.sum(dim=(-2, -1))

    @staticmethod
    def rotate(x, direction):
        left, right = x.chunk(2, dim=-2)
        energy = (left.square() + right.square()).reshape(*left.shape[:-1], 2, 2)
        norm = (1 + energy.sum(dim=-1)).rsqrt()
        a = (energy[..., 0, 0] - energy[..., 0, 1]) * norm[..., 0].square()
        b = (energy[..., 1, 0] - energy[..., 1, 1]) * norm[..., 1].square()
        q = torch.stack((5.5 * a - 0.4 * b, -5.2 * b + 0.4 * a), dim=-1).tanh()
        k = torch.stack((-4.8 * b + 0.6 * a, 5.2 * a + 0.3 * b), dim=-1).tanh()
        v = torch.stack((4.3 * a + 0.8 * b, 5.3 * b - 0.6 * a), dim=-1).tanh()
        scores = CONFIG["teacher_temperature"] * q[..., :, None, :] * k[..., None, :, :]
        context = (scores.softmax(dim=-2) * v[..., None, :, :]).sum(dim=-2)
        context = context - 0.42 * v.mean(dim=-2, keepdim=True)
        angle = x.new_tensor(CONFIG["teacher_base_angles"]) + CONFIG["teacher_rotation_strength"] * norm * context
        c = (direction * angle).cos().repeat_interleave(2, dim=-1)
        s = (direction * angle).sin().repeat_interleave(2, dim=-1)
        return torch.cat((c * left - s * right, s * left + c * right), dim=-2)


TEACHER = Teacher()


def make_model(budget):
    return BudgetedSequenceFlow(CONFIG["features"], CONFIG["depth"], budget, heads=CONFIG["heads"],
                                width=CONFIG["width"], bins=CONFIG["bins"], bound=CONFIG["bound"], positional=False)


def sample(examples, seed, dtype=torch.float32):
    generator = torch.Generator().manual_seed(seed)
    n, d = CONFIG["tokens"], CONFIG["features"]
    x = torch.randn(examples, n, d, generator=generator, dtype=dtype)
    transform = x.new_tensor([[0.90, 0.2, 0.04, 0.0], [0.0, 0.68, 0.10, 0.0],
                              [0.06, 0.04, 1.31, 0.18], [0.23, -0.05, 0.05, 0.84]])
    scales = torch.rand(examples, 1, d, generator=generator, dtype=dtype) * 0.72 - 0.36
    return (x @ transform) * scales.exp()


def relative_max(reference, output):
    return float(((reference - output).norm(dim=(-2, -1)) / reference.norm(dim=(-2, -1))).max())


@torch.no_grad()
def held_out(seed):
    x = sample(CONFIG["test_examples"], seed)
    y = sample(CONFIG["test_examples"], seed + 731)
    return x, y, *TEACHER(x), *TEACHER.inverse(y)


def singular_values(model, x):
    size = x.numel()
    jacobian = torch.autograd.functional.jacobian(lambda v: model(v)[0], x, vectorize=True).reshape(size, size)
    return torch.linalg.svdvals(jacobian).detach()


def conditioning(model, x, budget):
    model = model.double()
    probes = torch.cat((torch.zeros_like(x[:1]), x[:3]), dim=0).double()
    sv = [singular_values(model, probe) for probe in probes]
    assert min(float(s.min()) for s in sv) >= math.exp(-budget) * (1 - 1e-10)
    assert max(float(s.max()) for s in sv) <= math.exp(budget) * (1 + 1e-10)
    return {"min_singular_value": min(float(s.min()) for s in sv),
            "max_singular_value": max(float(s.max()) for s in sv),
            "max_condition": max(float(s.max() / s.min()) for s in sv)}


@torch.no_grad()
def evaluate(model, budget, state):
    x, y, exact_y, fld, exact_x, ild = state
    out, f = model(x)
    inverse, i = model.inverse(y)
    rec_x, rec_ld = model.inverse(out)
    rec_y, inv_rec_ld = model(inverse)
    m = x.shape[-2] * x.shape[-1]
    target_displacement = (x - exact_y).square().sum()
    pair_x = (x - x.roll(1, dims=0)).norm(dim=(-2, -1))
    pair_y = (exact_y - exact_y.roll(1, dims=0)).norm(dim=(-2, -1))
    duplicate_floor = (pair_y - math.exp(budget) * pair_x).clamp_min(0).square().sum() / (4 * target_displacement)
    return {
        "forward_mse_relative_identity": float((out - exact_y).square().sum() / target_displacement),
        "independent_inverse_mse_relative_identity": float((inverse - exact_x).square().sum() /
                                                           (y - exact_x).square().sum()),
        "forward_logdet_rmse_per_coordinate": float((f - fld).square().mean().sqrt() / m),
        "inverse_logdet_rmse_per_coordinate": float((i - ild).square().mean().sqrt() / m),
        "forward_ld_budget_rmse_lower_bound": float((fld.abs() / m - budget).clamp_min(0).square().mean().sqrt()),
        "forward_state_budget_mse_lower_bound": float(duplicate_floor),
        "forward_inverse_max_relative": relative_max(x, rec_x),
        "independent_inverse_forward_max_relative": relative_max(y, rec_y),
        "logdet_closure_max": max(float((f + rec_ld).abs().max()), float((i + inv_rec_ld).abs().max())),
    }


@torch.no_grad()
def intervention(model, seed):
    x = sample(CONFIG["intervention_examples"], seed)
    half = x.shape[-2] // 2
    changed = x.clone()
    changed[:, [half - 1, -1]] *= x.new_tensor([0.24, 2.4, 0.32, 2.2])
    observed = (model(changed)[0] - model(x)[0])[:, [0, half]]
    true = (TEACHER(changed)[0] - TEACHER(x)[0])[:, [0, half]]
    return {"remote_response_mse_relative_zero": float((observed - true).square().sum() / true.square().sum()),
            "remote_response_rms": float(observed.square().mean().sqrt()),
            "teacher_remote_response_rms": float(true.square().mean().sqrt())}


def train(budget, seed, x, exact_y, fld, test):
    torch.manual_seed(seed)
    model = make_model(budget)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["learning_rate"])
    random_batch = torch.Generator().manual_seed(seed + 50000)
    normalizer = (x - exact_y).square().mean()
    logdet_normalizer = fld.square().mean()
    started = time.perf_counter()
    for _ in range(CONFIG["steps"]):
        indices = torch.randint(len(x), (CONFIG["batch_size"],), generator=random_batch)
        out, ld = model(x[indices])
        score = (out - exact_y[indices]).square().mean() / normalizer
        score = score + CONFIG["logdet_weight"] * (ld - fld[indices]).square().mean() / logdet_normalizer
        optimizer.zero_grad(set_to_none=True)
        score.backward()
        optimizer.step()
    elapsed = time.perf_counter() - started
    return {"seed": seed, "budget": budget, "parameters": sum(p.numel() for p in model.parameters()),
            "training_seconds": elapsed, "test": evaluate(model, budget, test),
            "intervention": intervention(model, seed + 60000), "condition": conditioning(model, test[0], budget)}


def preflight():
    x, y = sample(2, 44008, torch.float64)
    check = examine(TEACHER, x, y)
    keys = ("inverse_forward_relative", "forward_inverse_independent_relative", "forward_logdet_error",
            "inverse_logdet_error", "inverse_jacobian_product_error", "condition")
    assert max(abs(check[k]) for k in keys[:-1]) < 1e-11, check
    origin = singular_values(TEACHER, torch.zeros_like(x))
    assert math.log(float(origin.max())) > CONFIG["budgets"][0]
    return {**{k: check[k] for k in keys}, "teacher_origin_min_singular_value": float(origin.min()),
            "teacher_origin_max_singular_value": float(origin.max()),
            "teacher_origin_ld_per_coordinate": float(TEACHER(torch.zeros_like(x))[1]) / x.numel()}


def allocation_logdet_floors():
    result = {}
    depth = CONFIG["depth"]
    for budget in CONFIG["budgets"]:
        delta = budget / (3 * depth)
        lower = -2 * depth * delta
        upper = depth * (delta + math.log1p(-math.expm1(-delta)))
        errors = []
        for seed in CONFIG["seeds"]:
            x = sample(CONFIG["test_examples"], seed + 20000).double()
            exact = TEACHER(x)[1] / (x.shape[-2] * x.shape[-1])
            gap = exact - exact.clamp(lower, upper)
            errors.append(float(gap.square().mean().sqrt()))
        result[str(budget)] = {"per_coordinate_logdet_interval": [lower, upper],
                               "seed_rmse_floors": errors, "mean_rmse_floor": statistics.mean(errors)}
    return result


def main():
    torch.set_num_threads(CONFIG["threads"])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    metadata = {**CONFIG, "device": "cpu", "torch": torch.__version__}
    (OUTPUT / "config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    (OUTPUT / "checks.json").write_text(json.dumps(preflight(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (OUTPUT / "allocation_logdet_floors.json").write_text(
        json.dumps(allocation_logdet_floors(), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    runs = OUTPUT / "runs.jsonl"
    rows = [json.loads(line) for line in runs.read_text(encoding="utf-8").splitlines()] if runs.exists() else []
    finished = {(row["seed"], row["budget"]) for row in rows}
    with runs.open("a", encoding="utf-8", buffering=1) as log:
        for seed in CONFIG["seeds"]:
            x = sample(CONFIG["train_examples"], seed + 10000)
            exact_y, fld = TEACHER(x)
            test = held_out(seed + 20000)
            for budget in CONFIG["budgets"]:
                if (seed, budget) in finished:
                    continue
                row = train(budget, seed, x, exact_y, fld, test)
                log.write(json.dumps(row, allow_nan=False) + "\n")
                rows.append(row)
                print(seed, budget, row["test"]["forward_mse_relative_identity"],
                      row["test"]["forward_logdet_rmse_per_coordinate"], flush=True)
    expected = {(seed, budget) for seed in CONFIG["seeds"] for budget in CONFIG["budgets"]}
    assert len(rows) == len(expected) and {(row["seed"], row["budget"]) for row in rows} == expected
    summary = {}
    for budget in CONFIG["budgets"]:
        group = [row for row in rows if row["budget"] == budget]
        record = {"parameters": group[0]["parameters"],
                  "training_seconds_mean": statistics.mean(row["training_seconds"] for row in group)}
        for scope in ("test", "intervention", "condition"):
            record[scope] = {}
            for key in group[0][scope]:
                values = [row[scope][key] for row in group]
                record[scope][key] = {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values)}
        summary[str(budget)] = record
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
