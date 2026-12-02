import json
import statistics
import time
from pathlib import Path

import torch

from src.candidates.grouped_moving_fibre_spline import GroupedMovingFibreSpline
from src.evaluators.mathematics import examine


OUTPUT = Path(__file__).parent / "results" / "stage_b_grouped_fibre_v1"
CONFIG = {
    "seeds": [113, 227, 349], "models": ["static", "mean_query", "full"], "tokens": 12,
    "transfer_tokens": 24, "features": 3, "group_size": 3, "bins": 4, "bound": 3.0,
    "heads": 2, "width": 12, "threads": 2, "learning_rate": 0.008, "steps": 260,
    "train_examples": 3072, "test_examples": 768, "batch_size": 80, "logdet_weight": 0.25,
    "teacher_kernel": 0.68, "teacher_scale": 0.88, "teacher_mean_subtraction": 0.49,
}


class ContextAblation(GroupedMovingFibreSpline):
    def __init__(self, mode):
        super().__init__(CONFIG["features"], group_size=CONFIG["group_size"], bins=CONFIG["bins"],
                         bound=CONFIG["bound"], heads=CONFIG["heads"], width=CONFIG["width"],
                         positional=False, mean_query=mode == "mean_query")
        self.mode = mode

    def _group_context(self, unit, damped_residual, angular_gate, tokens):
        if self.mode == "static":
            return unit.new_zeros(*unit.shape[:-1], self.features - 1, self.heads * self.width)
        return super()._group_context(unit, damped_residual, angular_gate, tokens)


class QuadraticTeacher:
    def __call__(self, x):
        return self.transform(x, 1)

    def inverse(self, y):
        return self.transform(y, -1)

    @staticmethod
    def transform(state, direction):
        n = CONFIG["group_size"]
        bmax = CONFIG["bound"]
        grouped = state.reshape(*state.shape[:-2], -1, n, state.shape[-1])
        z, w = grouped[..., 0], grouped[..., 1:]
        square = z.square().sum(dim=-1, keepdim=True)
        u = z / torch.where(square > 0, square, 1).sqrt()
        b = (u[..., None] * w).sum(dim=-2)
        residual = w - u[..., None] * b[..., None, :]
        energy = residual.square().sum(dim=-2)
        excess = (b.abs() - bmax).clamp_min(0)
        r = residual / (1 + energy + excess.square()).sqrt()[..., None, :]
        damp = square / (1 + square)
        us = (damp * u).flatten(-2)
        rs = (damp[..., None] * r).flatten(-3, -2)
        query = (4.1 * us[..., None] + rs * rs.new_tensor([1.3, -1.3])).tanh()
        key = (4.7 * us[..., None] + 1.1 * rs.flip(-1)).tanh()
        value = (4.3 * us[..., None] - 1.1 * rs.flip(-1)).tanh()
        raw = 1 + CONFIG["teacher_kernel"] * query[..., :, None, :] * key[..., None, :, :]
        context = (raw * value[..., None, :, :]).sum(dim=-2) / raw.sum(dim=-2)
        context = context - CONFIG["teacher_mean_subtraction"] * value.mean(dim=-2, keepdim=True)
        context = context.reshape_as(r)
        local_weight = u[..., None].square() + r.square()
        mass = local_weight.sum(dim=-2)
        pooled = (local_weight * context).sum(dim=-2) / torch.where(mass > 0, mass, 1)
        gate = square / (1 + square + energy)
        amount = CONFIG["teacher_scale"] * pooled * gate
        x_knots = state.new_tensor([-bmax, -bmax / 2, 0, bmax / 2, bmax])
        psi = state.new_tensor([0, 0.5, 1, 0.5, 0])
        gradients = state.new_tensor([0, 2 / bmax, 0, -2 / bmax, 0])
        curvature = state.new_tensor([2, -2, -2, 2]) / (bmax * bmax)
        y_knots = x_knots + amount[..., None] * psi
        boundaries = x_knots if direction == 1 else y_knots
        inside = (b.abs() < bmax) & (square > 0)
        active = torch.where(inside, b, 0)
        idx = ((active[..., None] >= boundaries).sum(dim=-1) - 1).clamp(0, 3)
        y0 = x_knots[idx] + amount * psi[idx]
        dy0 = 1 + amount * gradients[idx]
        second = amount * curvature[idx]
        if direction == 1:
            dx = active - x_knots[idx]
            result = y0 + dy0 * dx + second * dx.square()
        else:
            dy = active - y0
            dx = 2 * dy / (dy0 + (dy0.square() + 4 * second * dy).sqrt())
            result = x_knots[idx] + dx
        change = torch.where(inside, result - active, 0)
        logdet = direction * torch.where(inside, (dy0 + 2 * second * dx).log(), 0).sum(dim=(-2, -1))
        transformed = torch.cat((z[..., None], w + change[..., None, :] * u[..., None]), dim=-1)
        return transformed.reshape_as(state), logdet


TEACHER = QuadraticTeacher()


def random_sequences(examples, tokens, seed, dtype=torch.float32):
    generator = torch.Generator().manual_seed(seed)
    n = CONFIG["group_size"]
    groups = tokens // n
    z = torch.randn(examples, groups, n, generator=generator, dtype=dtype) * 0.66
    common = torch.randn(examples, groups, 1, generator=generator, dtype=dtype) * 1.05
    regional = torch.randn(examples, 1, 1, generator=generator, dtype=dtype) * 0.77
    z = z + common + regional
    u = z / z.norm(dim=-1, keepdim=True)
    r = torch.randn(examples, groups, n, 2, generator=generator, dtype=dtype) * 0.85
    r = r - u[..., None] * (u[..., None] * r).sum(dim=-2, keepdim=True)
    b = torch.randn(examples, groups, 1, 2, generator=generator, dtype=dtype) * 1.45
    return torch.cat((z[..., None], r + u[..., None] * b), dim=-1).flatten(-3, -2)


@torch.no_grad()
def held_out(tokens, seed):
    x = random_sequences(CONFIG["test_examples"], tokens, seed)
    y = random_sequences(CONFIG["test_examples"], tokens, seed + 731)
    return x, y, *TEACHER(x), *TEACHER.inverse(y)


def relative_max(reference, output):
    return float(((reference - output).norm(dim=(-2, -1)) / reference.norm(dim=(-2, -1))).max())


@torch.no_grad()
def evaluate(model, data):
    x, y, exact_y, fld, exact_x, ild = data
    out, out_ld = model(x)
    inverse, inverse_ld = model.inverse(y)
    rec_x, rec_ld = model.inverse(out)
    rec_y, inv_rec_ld = model(inverse)
    n = x.shape[-2]
    return {
        "forward_mse_relative_identity": float((out - exact_y).square().sum() / (x - exact_y).square().sum()),
        "independent_inverse_mse_relative_identity": float((inverse - exact_x).square().sum() /
                                                           (y - exact_x).square().sum()),
        "forward_logdet_rmse_per_token": float((out_ld - fld).square().mean().sqrt() / n),
        "inverse_logdet_rmse_per_token": float((inverse_ld - ild).square().mean().sqrt() / n),
        "teacher_logdet_rms_per_token": float(fld.square().mean().sqrt() / n),
        "forward_inverse_max_relative": relative_max(x, rec_x),
        "independent_inverse_forward_max_relative": relative_max(y, rec_y),
        "logdet_closure_max": max(float((out_ld + rec_ld).abs().max()), float((inverse_ld + inv_rec_ld).abs().max())),
    }


@torch.no_grad()
def intervention(model, seed):
    tokens = CONFIG["tokens"]
    n = CONFIG["group_size"]
    x = random_sequences(96, tokens, seed)
    changed = x.clone()
    changed[:, -n:, 0].mul_(-1)
    teacher_out, _ = TEACHER(x)
    teacher_new, _ = TEACHER(changed)
    predicted, _ = model(x)
    predicted_new, _ = model(changed)
    expected = teacher_new[:, :n] - teacher_out[:, :n]
    actual = predicted_new[:, :n] - predicted[:, :n]
    return {"teacher_remote_delta_rms": float(expected.square().mean().sqrt()),
            "model_remote_delta_rms": float(actual.square().mean().sqrt()),
            "remote_delta_error_relative_identity": float((actual - expected).square().sum() / expected.square().sum())}


def train(mode, seed, x, target, target_ld, test, longer):
    torch.manual_seed(seed)
    model = ContextAblation(mode)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["learning_rate"])
    random_batch = torch.Generator().manual_seed(seed + 50000)
    baseline = (x - target).square().mean()
    baseline_ld = target_ld.square().mean()
    started = time.perf_counter()
    for _ in range(CONFIG["steps"]):
        idx = torch.randint(len(x), (CONFIG["batch_size"],), generator=random_batch)
        output, ld = model(x[idx])
        state_loss = (output - target[idx]).square().mean() / baseline
        logdet_loss = (ld - target_ld[idx]).square().mean() / baseline_ld
        loss = state_loss + CONFIG["logdet_weight"] * logdet_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    training = time.perf_counter() - started
    return {"seed": seed, "model": mode, "parameters": sum(p.numel() for p in model.parameters()),
            "training_seconds": training, "test": evaluate(model, test), "double_length": evaluate(model, longer),
            "intervention": intervention(model, seed + 60000)}


def preflight():
    x = random_sequences(2, 6, 3011, torch.float64)[0]
    y = random_sequences(2, 6, 3012, torch.float64)[0]
    checks = {}
    for label, probe in (("nonzero", x), ("zero_foreign_group", x.clone())):
        if label == "zero_foreign_group":
            probe[-CONFIG["group_size"]:, 0] = 0
        result = examine(TEACHER, probe, y)
        keys = ("inverse_forward_relative", "forward_inverse_independent_relative", "forward_logdet_error",
                "inverse_logdet_error", "inverse_jacobian_product_error", "condition")
        checks[label] = {key: result[key] for key in keys}
        assert max(abs(result[k]) for k in keys[:-1]) < 1e-11, result
    return checks


def main():
    torch.set_num_threads(CONFIG["threads"])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    metadata = {**CONFIG, "device": "cpu", "torch": torch.__version__}
    (OUTPUT / "config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    (OUTPUT / "checks.json").write_text(json.dumps(preflight(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    runs = OUTPUT / "runs.jsonl"
    rows = [json.loads(line) for line in runs.read_text(encoding="utf-8").splitlines()] if runs.exists() else []
    finished = {(row["seed"], row["model"]) for row in rows}
    with runs.open("a", encoding="utf-8", buffering=1) as log:
        for seed in CONFIG["seeds"]:
            x = random_sequences(CONFIG["train_examples"], CONFIG["tokens"], seed + 10000)
            target, target_ld = TEACHER(x)
            test = held_out(CONFIG["tokens"], seed + 20000)
            longer = held_out(CONFIG["transfer_tokens"], seed + 30000)
            for mode in CONFIG["models"]:
                if (seed, mode) in finished:
                    continue
                row = train(mode, seed, x, target, target_ld, test, longer)
                log.write(json.dumps(row, allow_nan=False) + "\n")
                rows.append(row)
                print(seed, mode, row["test"]["forward_mse_relative_identity"],
                      row["double_length"]["forward_mse_relative_identity"], flush=True)
    expected = {(seed, mode) for seed in CONFIG["seeds"] for mode in CONFIG["models"]}
    assert len(rows) == len(expected) and {(row["seed"], row["model"]) for row in rows} == expected
    summary = {}
    for mode in CONFIG["models"]:
        group = [row for row in rows if row["model"] == mode]
        summary[mode] = {"parameters": group[0]["parameters"],
                         "training_seconds_mean": statistics.mean(row["training_seconds"] for row in group)}
        for scope in ("test", "double_length", "intervention"):
            summary[mode][scope] = {}
            for key in group[0][scope]:
                values = [row[scope][key] for row in group]
                summary[mode][scope][key] = {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values)}
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
