import json
import statistics
import time
from pathlib import Path

import torch

from experiments.stage_b_grouped_fibre import CONFIG, OUTPUT, TEACHER, ContextAblation, evaluate, held_out, intervention, preflight, random_sequences
from src.candidates.grouped_quadratic_fibre import GroupedQuadraticFibre
from src.evaluators.mathematics import jacobian


DESTINATION = Path(__file__).parent / "results" / "stage_b_grouped_quadratic_v1"
QUADRATIC_WIDTH = 19
MAX_DEVIATION = 0.8


def build(mode):
    if mode == "rqs_full":
        return ContextAblation("full")
    return GroupedQuadraticFibre(CONFIG["features"], group_size=CONFIG["group_size"], bins=CONFIG["bins"],
                                 bound=CONFIG["bound"], heads=CONFIG["heads"], width=QUADRATIC_WIDTH,
                                 positional=False, mean_query=mode == "quadratic_mean_query", max_deviation=MAX_DEVIATION)


def fit(mode, seed, x, target, target_ld):
    torch.manual_seed(seed)
    model = build(mode)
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
    return model, time.perf_counter() - started


@torch.no_grad()
def range_audit(x, target):
    n = CONFIG["group_size"]
    bound = CONFIG["bound"]
    x = x.double().reshape(x.shape[0], -1, n, x.shape[-1])
    y = target.double().reshape_as(x)
    z, w = x[..., 0], x[..., 1:]
    length_square = z.square().sum(dim=-1, keepdim=True)
    unit = z / length_square.sqrt()
    projected = (unit[..., None] * w).sum(dim=-2)
    residual = w - unit[..., None] * projected[..., None, :]
    shift = (unit[..., None] * (y[..., 1:] - w)).sum(dim=-2)
    t = projected.abs() / bound
    bump = torch.where(t <= 0.5, 1 - 2 * t.square(), 2 * (1 - t).square())
    keep = (bump >= 0.1) & (t < 1)
    gate = length_square / (1 + length_square + residual.square().sum(dim=-2))
    required = 4 * (shift[keep] / (bump[keep] * gate[keep])).abs() / bound
    return {"auditable_active_coefficients": int(keep.sum()), "max_required_slope_range_per_gate": float(required.max()),
            "fraction_exceeding_quadratic_cap": float((required >= MAX_DEVIATION).double().mean())}


@torch.no_grad()
def conditioning(model, test):
    model = model.double()
    samples = [(f"heldout_{k}", test[0][k].double()) for k in (3, 83, 237, 603)]
    isolated = test[0][83].double().clone()
    isolated[-CONFIG["group_size"]:, 0].mul_(-1)
    samples.append(("heldout_83_remote_flip", isolated))
    result = []
    for label, x in samples:
        y, logdet = model(x)
        decoded, inverse_logdet = model.inverse(y)
        differential = jacobian(model, x)
        singular = torch.linalg.svdvals(differential)
        result.append({"case": label, "sigma_min": float(singular[-1]), "sigma_max": float(singular[0]),
                       "condition": float(singular[0] / singular[-1]),
                       "logdet_error": float((logdet - torch.linalg.slogdet(differential)[1]).abs()),
                       "logdet_closure": float((logdet + inverse_logdet).abs()),
                       "roundtrip_relative": float((decoded - x).norm() / x.norm())})
    assert max(r["logdet_error"] for r in result) < 1e-10
    return result


def aggregate(rows):
    selected = ("forward_mse_relative_identity", "independent_inverse_mse_relative_identity",
                "forward_logdet_rmse_per_token", "inverse_logdet_rmse_per_token")
    out = {}
    for mode in sorted({row["model"] for row in rows}):
        group = [row for row in rows if row["model"] == mode]
        out[mode] = {"parameters": group[0]["parameters"],
                     "training_seconds_mean": statistics.mean(row["training_seconds"] for row in group),
                     "trained_state_condition_max": max(record["condition"] for row in group for record in row["conditioning"]),
                     "trained_state_condition_median": statistics.median(record["condition"] for row in group for record in row["conditioning"])}
        for scope in ("test", "double_length", "intervention"):
            names = group[0][scope] if scope == "intervention" else selected
            out[mode][scope] = {}
            for name in names:
                values = [row[scope][name] for row in group]
                out[mode][scope][name] = {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values)}
    return out


def main():
    torch.set_num_threads(CONFIG["threads"])
    DESTINATION.mkdir(parents=True, exist_ok=True)
    source_rows = [json.loads(line) for line in (OUTPUT / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
    originals = {row["seed"]: row for row in source_rows if row["model"] == "full"}
    modes = ("rqs_full", "quadratic_mean_query", "quadratic_full")
    with (DESTINATION / "config.json").open("w", encoding="utf-8") as file:
        json.dump({**CONFIG, "models": modes, "quadratic_width": QUADRATIC_WIDTH, "max_deviation": MAX_DEVIATION,
                   "rqs_reference": str(OUTPUT.relative_to(OUTPUT.parent)), "device": "cpu", "torch": torch.__version__}, file, indent=2)
    checks = preflight()
    rows = []
    with (DESTINATION / "runs.jsonl").open("w", encoding="utf-8", buffering=1) as log:
        for seed in CONFIG["seeds"]:
            x = random_sequences(CONFIG["train_examples"], CONFIG["tokens"], seed + 10000)
            target, target_ld = TEACHER(x)
            test = held_out(CONFIG["tokens"], seed + 20000)
            longer = held_out(CONFIG["transfer_tokens"], seed + 30000)
            checks[f"teacher_slope_cap_{seed}"] = range_audit(test[0], test[2])
            for mode in modes:
                model, elapsed = fit(mode, seed, x, target, target_ld)
                row = {"seed": seed, "model": mode, "parameters": sum(p.numel() for p in model.parameters()),
                       "training_seconds": elapsed, "test": evaluate(model, test), "double_length": evaluate(model, longer),
                       "intervention": intervention(model, seed + 60000), "conditioning": conditioning(model, test)}
                if mode == "rqs_full":
                    replay_gap = max(abs(value - originals[seed][scope][key]) for scope in ("test", "double_length", "intervention")
                                     for key, value in row[scope].items())
                    assert replay_gap < 5e-6, replay_gap
                    row["original_rqs_metrics_replay_max_abs"] = replay_gap
                rows.append(row)
                log.write(json.dumps(row, allow_nan=False) + "\n")
                print(seed, mode, row["test"]["forward_mse_relative_identity"],
                      row["intervention"]["remote_delta_error_relative_identity"], flush=True)
    for name, result in (("checks", checks), ("summary", aggregate(rows))):
        (DESTINATION / f"{name}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
