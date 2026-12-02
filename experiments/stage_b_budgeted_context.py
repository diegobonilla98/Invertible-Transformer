import json
import statistics
import time
from pathlib import Path

import torch

from experiments.stage_b_budgeted_flow import CONFIG as BASE
from experiments.stage_b_budgeted_flow import TEACHER, conditioning, evaluate, held_out, intervention, sample
from src.architectures.budgeted_fit import BudgetedSequenceFlow


ROOT = Path(__file__).parent / "results"
OUTPUT = ROOT / "stage_b_budgeted_context_v1"
CONFIG = {
    **BASE,
    "budget": 9.0,
    "models": ["schatten4", "frobenius_intervention", "schatten4_intervention"],
    "response_weight": 0.6,
}


def train(name, seed, x, y, ld, test):
    torch.manual_seed(seed)
    budget = CONFIG["budget"]
    mode, with_response = ("frobenius" if name.startswith("frobenius") else "schatten4",
                           name.endswith("intervention"))
    model = BudgetedSequenceFlow(CONFIG["features"], CONFIG["depth"], budget, heads=CONFIG["heads"],
                                width=CONFIG["width"], bins=CONFIG["bins"], bound=CONFIG["bound"],
                                positional=False, weight_bound=mode)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["learning_rate"])
    random_batch = torch.Generator().manual_seed(seed + 50000)
    normalizer = (x - y).square().mean()
    logdet_normalizer = ld.square().mean()
    half = x.shape[-2] // 2
    pair = [0, half]
    changed = x.clone()
    changed[:, [half - 1, -1]] *= x.new_tensor([0.24, 2.4, 0.32, 2.2])
    with torch.no_grad():
        changed_target, changed_ld = TEACHER(changed)
    response_normalizer = (changed_target[:, pair] - y[:, pair]).square().mean()
    started = time.perf_counter()
    count = CONFIG["batch_size"] // (2 if with_response else 1)
    for _ in range(CONFIG["steps"]):
        indices = torch.randint(len(x), (count,), generator=random_batch)
        examples, exact, exact_ld = x[indices], y[indices], ld[indices]
        if with_response:
            examples = torch.cat((examples, changed[indices]))
            exact = torch.cat((exact, changed_target[indices]))
            exact_ld = torch.cat((exact_ld, changed_ld[indices]))
        out, determinant = model(examples)
        score = (out - exact).square().mean() / normalizer
        score = score + CONFIG["logdet_weight"] * (determinant - exact_ld).square().mean() / logdet_normalizer
        if with_response:
            model_response = out[count:, pair] - out[:count, pair]
            true_response = exact[count:, pair] - exact[:count, pair]
            score = score + CONFIG["response_weight"] * (model_response - true_response).square().mean() / response_normalizer
        optimizer.zero_grad(set_to_none=True)
        score.backward()
        optimizer.step()
    elapsed = time.perf_counter() - started
    scales = [float(layer.mixer._context_scale(x).detach()) for layer in model.layers]
    return {"seed": seed, "model": name, "parameters": sum(p.numel() for p in model.parameters()),
            "training_seconds": elapsed, "test": evaluate(model, budget, test),
            "intervention": intervention(model, seed + 60000), "condition": conditioning(model, test[0], budget),
            "context_scales": scales}


def main():
    torch.set_num_threads(CONFIG["threads"])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    config = OUTPUT / "config.json"
    settings = {**CONFIG, "torch": str(torch.__version__), "device": "cpu"}
    if config.exists():
        assert json.loads(config.read_text(encoding="utf-8")) == settings
    else:
        config.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    path = OUTPUT / "runs.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    completed = {(row["seed"], row["model"]) for row in rows}
    with path.open("a", encoding="utf-8", buffering=1) as stream:
        for seed in CONFIG["seeds"]:
            x = sample(CONFIG["train_examples"], seed + 10000)
            y, determinant = TEACHER(x)
            test = held_out(seed + 20000)
            for name in CONFIG["models"]:
                if (seed, name) in completed:
                    continue
                row = train(name, seed, x, y, determinant, test)
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                rows.append(row)
                print(seed, name, row["test"]["forward_mse_relative_identity"],
                      row["intervention"]["remote_response_mse_relative_zero"], flush=True)
    report = {}
    for name in CONFIG["models"]:
        group = [row for row in rows if row["model"] == name]
        report[name] = {
            section: {key: statistics.mean(item[section][key] for item in group) for key in group[0][section]}
            for section in ("test", "intervention", "condition")
        }
    (OUTPUT / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
