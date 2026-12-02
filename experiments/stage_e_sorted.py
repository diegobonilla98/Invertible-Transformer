import json
import math
import time
from pathlib import Path

import torch

from experiments.stage_e_relative import fit
from src.architectures.fit import SequenceFlow
from src.baselines.coupling import AttentionCoupling
from src.candidates.edge import EdgeAttention
from src.candidates.routing import sorted_routing
from src.evaluators.sorted_teacher import sorted_teacher_forward, sorted_teacher_routing
from src.evaluators.synthetic import gaussian_log_density


CONFIG = {
    "tokens": 12, "features": 6, "train_size": 4096, "test_size": 1024, "route_cutoff": 0.25,
    "batch_size": 96, "steps": 240, "learning_rate": 0.006, "seeds": [113, 227, 349],
    "models": ["given_key", "gradient_key", "selected_key", "wrong_key", "adjacent", "coupling"],
}
OUTPUT = Path(__file__).parent / "results" / "stage_e_sorted_v1"


def create_samples(size, tokens, seed, device):
    random = torch.Generator(device=device).manual_seed(seed)
    base = torch.randn(size, tokens, CONFIG["features"], device=device, generator=random)
    sample, logdet = sorted_teacher_forward(base, cutoff_fraction=CONFIG["route_cutoff"])
    return sample, gaussian_log_density(base) - logdet


def alignment(x):
    order, gate = sorted_teacher_routing(x, CONFIG["route_cutoff"])
    ordered = torch.take_along_dim(x, order[..., None], dim=-2).unflatten(-1, (-1, 2))
    paired = 2 * gate.shape[-1]
    left = ordered[..., :paired:2, :, :]
    right = ordered[..., 1:paired:2, :, :]
    cosine = (left * right).sum(dim=-1) / (left.norm(dim=-1) * right.norm(dim=-1)).clamp_min(1e-10)
    return (cosine * gate[..., None]).sum() / (gate.sum() * cosine.shape[-1]).clamp_min(1e-10)


def make_model(name):
    d = CONFIG["features"]
    if name == "coupling":
        return SequenceFlow(d, lambda: AttentionCoupling(d, width=8), 2)
    topology = "adjacent" if name == "adjacent" else "sorted"
    model = EdgeAttention(d, heads=1, width=8, kernel="linear", relative=True, balanced=True,
                          topology=topology, positional=False, limit=1.95, route_cutoff=CONFIG["route_cutoff"])
    if topology == "sorted":
        with torch.no_grad():
            if name == "gradient_key":
                model.routing_weights.fill_(1 / (d // 2))
            if name == "wrong_key":
                model.routing_weights.zero_()
                model.routing_weights[:, 1] = 1
        model.routing_weights.requires_grad_(name == "gradient_key")
    return model


@torch.no_grad()
def choose_key(name, model, train):
    if name != "selected_key":
        return {}
    started = time.perf_counter()
    trial = make_model("given_key").to(train.device)
    trial.output.weight.zero_()
    raw = -1.35 / math.sqrt(trial.limit**2 - 1.35**2)
    trial.output.bias[::2] = raw
    scores = []
    selection = train[:768]
    for channel in range(train.shape[-1] // 2):
        trial.routing_weights.zero_()
        trial.routing_weights[:, channel] = 1
        mapped, logdet = trial(selection)
        scores.append(float((-(gaussian_log_density(mapped) + logdet) / selection[0].numel()).mean()))
    best = min(range(len(scores)), key=scores.__getitem__)
    model.routing_weights.zero_()
    model.routing_weights[:, best] = 1
    return {"selected_key": best, "selection_training_nll": scores, "selection_wall_seconds": time.perf_counter() - started}


def routing_overlap(x, weights):
    teacher_order, teacher_gate = sorted_teacher_routing(x, CONFIG["route_cutoff"])
    squared = x.unflatten(-1, (-1, 2)).square().sum(dim=-1)
    key = ((squared / (1 + squared)) * x.new_tensor(weights[0])).sum(dim=-1)
    actual = sorted_routing(key, cutoff=CONFIG["route_cutoff"] / x.shape[-2])
    paired = 2 * teacher_gate.shape[-1]
    teacher_pairs = teacher_order[..., :paired].reshape(len(x), -1, 2)
    actual_pairs = actual.order[..., :paired].reshape(len(x), -1, 2)
    ids = torch.arange(len(x), device=x.device)[:, None]
    partner = torch.full((len(x), x.shape[-2]), -1, dtype=torch.long, device=x.device)
    partner[ids, actual_pairs[..., 0]] = torch.where(actual.gate > 1e-3, actual_pairs[..., 1], -1)
    partner[ids, actual_pairs[..., 1]] = torch.where(actual.gate > 1e-3, actual_pairs[..., 0], -1)
    overlap = partner[ids, teacher_pairs[..., 0]] == teacher_pairs[..., 1]
    target = teacher_gate > 1e-3
    return float((overlap & target).sum() / target.sum().clamp_min(1))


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
            test_gate = sorted_teacher_routing(test[0], CONFIG["route_cutoff"])[1]
            for name in CONFIG["models"]:
                if (name, seed) not in complete:
                    result = fit(name, seed, training, test, longer, device, model_factory=make_model,
                                 sequence_alignment=alignment, settings=CONFIG, prefit=choose_key)
                    result["test_positive_gate_fraction"] = float((test_gate > 0).float().mean())
                    result["test_mean_gate"] = float(test_gate.mean())
                    if "final_routing_weights" in result:
                        result["active_teacher_route_recall"] = routing_overlap(
                            test[0], result["final_routing_weights"]
                        )
                    log.write(json.dumps(result, allow_nan=False) + "\n")
                    gap = result["test"]["excess_nats_per_coordinate"]
                    print(f"{name} {seed} {gap:.6f}: alignment {result['generated_phase_alignment']:.4f}", flush=True)


if __name__ == "__main__":
    main()
