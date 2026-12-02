import json
from pathlib import Path

import torch
from torch import nn

from experiments.stage_e_relative import fit
from src.candidates.edge import EdgeAttention
from src.evaluators.context_phase_teacher import context_phase_forward, context_phase_gains, context_phase_inverse
from src.evaluators.synthetic import gaussian_log_density


CONFIG = {
    "tokens": 16, "features": 6, "train_size": 4096, "test_size": 1536,
    "batch_size": 96, "steps": 360, "learning_rate": 0.006, "seeds": [113, 227, 349],
    "models": ["local", "pool", "linear", "softmax", "oracle"],
}
OUTPUT = Path(__file__).parent / "results" / "stage_e_context_v1"


class ExactContextTeacher(nn.Module):
    def forward(self, x):
        return context_phase_inverse(x)

    def inverse(self, z):
        return context_phase_forward(z)


def create_samples(size, tokens, seed, device):
    random = torch.Generator(device=device).manual_seed(seed)
    z = torch.randn(size, tokens, CONFIG["features"], device=device, generator=random)
    x, logdet = context_phase_forward(z)
    return x, gaussian_log_density(z) - logdet


def contextual_alignment(x):
    count = x.shape[-2]
    split = (count + 1) // 2
    active = x[..., split:, :].unflatten(-1, (-1, 2))
    source = x[..., :count - split, :].unflatten(-1, (-1, 2)).roll(shifts=1, dims=-2)
    cross = (active * source).sum(-1) / (active.norm(dim=-1) * source.norm(dim=-1)).clamp_min(1e-10)
    return (cross * context_phase_gains(x).sign()).mean()


def make_model(name):
    d = CONFIG["features"]
    if name == "oracle":
        return ExactContextTeacher()
    return EdgeAttention(d, heads=1, width=12, kernel=name, relative=True, balanced=True,
                         topology="bipartite", partner_feature_shift=1, positional=False, limit=1.95, exclude_self=True)


def main():
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    metadata = {**CONFIG, "torch": torch.__version__, "device": device,
                "gpu": torch.cuda.get_device_name() if device == "cuda" else None}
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
            n = CONFIG["tokens"]
            training = create_samples(CONFIG["train_size"], n, seed + 10000, device)
            test = create_samples(CONFIG["test_size"], n, seed + 20000, device)
            longer = create_samples(CONFIG["test_size"], 2 * n, seed + 30000, device)
            for name in CONFIG["models"]:
                if (name, seed) not in complete:
                    result = fit(name, seed, training, test, longer, device, model_factory=make_model,
                                 sequence_alignment=contextual_alignment, settings=CONFIG)
                    log.write(json.dumps(result, allow_nan=False) + "\n")
                    gap = result["test"]["excess_nats_per_coordinate"]
                    print(f"{name} {seed} {gap:.6f}: alignment {result['generated_phase_alignment']:.4f}", flush=True)


if __name__ == "__main__":
    main()
