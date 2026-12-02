import json
import statistics
from pathlib import Path

import torch
from torch import nn

from experiments.stage_e_relative import fit
from src.candidates.edge import EdgeAttention
from src.evaluators.inverse_quadratic_phase_teacher import (
    LENGTH_SCALES,
    STRENGTH,
    inverse_quadratic_gains,
    inverse_quadratic_phase_forward,
    inverse_quadratic_phase_inverse,
)
from src.evaluators.synthetic import gaussian_log_density


CONFIG = {
    "tokens": 12, "features": 6, "train_size": 4096, "test_size": 1536,
    "batch_size": 96, "steps": 360, "learning_rate": 0.006, "seeds": [113, 227, 349],
    "models": ["local", "pool", "linear", "softmax", "oracle"],
    "threads": 2, "teacher_strength": STRENGTH, "length_scales": list(LENGTH_SCALES),
}
OUTPUT = Path(__file__).parent / "results" / "stage_e_inverse_quadratic_context_v1"


class ExactInverseQuadraticTeacher(nn.Module):
    def forward(self, x):
        return inverse_quadratic_phase_inverse(x)

    def inverse(self, z):
        return inverse_quadratic_phase_forward(z)


def create_samples(size, tokens, seed, device):
    random = torch.Generator(device=device).manual_seed(seed)
    z = torch.randn(size, tokens, CONFIG["features"], device=device, generator=random)
    x, logdet = inverse_quadratic_phase_forward(z)
    return x, gaussian_log_density(z) - logdet


def contextual_alignment(x):
    count = x.shape[-2]
    split = (count + 1) // 2
    active = x[..., split:, :].unflatten(-1, (-1, 2))
    source = x[..., :count - split, :].unflatten(-1, (-1, 2)).roll(shifts=1, dims=-2)
    cross = (active * source).sum(-1) / (active.norm(dim=-1) * source.norm(dim=-1)).clamp_min(1e-10)
    return (cross * inverse_quadratic_gains(x).sign()).mean()


def make_model(name):
    if name == "oracle":
        return ExactInverseQuadraticTeacher()
    return EdgeAttention(CONFIG["features"], heads=1, width=12, kernel=name, relative=True, balanced=True,
                         topology="bipartite", partner_feature_shift=1, positional=False, limit=1.95,
                         exclude_self=True)


def write_summary(results):
    rows = [json.loads(line) for line in results.read_text(encoding="utf-8").splitlines()]
    model_seed = {(row["model"], row["seed"]): row for row in rows}
    expected = {(name, seed) for name in CONFIG["models"] for seed in CONFIG["seeds"]}
    assert len(rows) == len(model_seed) and set(model_seed) == expected

    def summarize(values):
        return {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values)}

    summary = {}
    for split in ("test", "double_length"):
        estimates = {}
        for name in CONFIG["models"]:
            group = [model_seed[(name, seed)] for seed in CONFIG["seeds"]]
            measurements = [row[split] for row in group]
            item = {"parameters": group[0]["parameters"]}
            for key in ("excess_nats_per_coordinate", "roundtrip_relative_l2", "independent_roundtrip_relative_l2",
                        "mean_abs_logdet_closure"):
                item[key] = summarize([row[key] for row in measurements])
            if split == "test":
                item["generated_phase_alignment"] = summarize([row["generated_phase_alignment"] for row in group])
            estimates[name] = item
        summary[split] = estimates
    comparisons = {}
    for split in ("test", "double_length"):
        key = "excess_nats_per_coordinate"
        comparisons[split] = {
            f"{left}_minus_{right}": summarize([
                model_seed[(left, seed)][split][key] - model_seed[(right, seed)][split][key]
                for seed in CONFIG["seeds"]
            ])
            for left, right in (("local", "pool"), ("pool", "linear"), ("pool", "softmax"), ("linear", "softmax"))
        }
    summary["paired_differences_by_seed"] = comparisons
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    torch.set_num_threads(CONFIG["threads"])
    torch.set_num_interop_threads(1)
    device = "cpu"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    metadata = {**CONFIG, "torch": torch.__version__, "device": device}
    meta = OUTPUT / "config.json"
    if meta.exists():
        assert json.loads(meta.read_text(encoding="utf-8")) == metadata
    else:
        meta.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    results = OUTPUT / "runs.jsonl"
    existing = [json.loads(line) for line in results.read_text(encoding="utf-8").splitlines()] if results.exists() else []
    complete = {(r["model"], r["seed"]) for r in existing}
    with results.open("a", encoding="utf-8", buffering=1) as log:
        for seed in CONFIG["seeds"]:
            tokens = CONFIG["tokens"]
            training = create_samples(CONFIG["train_size"], tokens, seed + 10000, device)
            test = create_samples(CONFIG["test_size"], tokens, seed + 20000, device)
            longer = create_samples(CONFIG["test_size"], 2 * tokens, seed + 30000, device)
            for name in CONFIG["models"]:
                if (name, seed) not in complete:
                    result = fit(name, seed, training, test, longer, device, model_factory=make_model,
                                 sequence_alignment=contextual_alignment, settings=CONFIG)
                    log.write(json.dumps(result, allow_nan=False) + "\n")
                    gap = result["test"]["excess_nats_per_coordinate"]
                    transfer = result["double_length"]["excess_nats_per_coordinate"]
                    print(f"{name} {seed} {gap:.6f}: double length {transfer:.6f}", flush=True)
    write_summary(results)


if __name__ == "__main__":
    main()
