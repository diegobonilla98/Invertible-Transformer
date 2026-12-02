import itertools
import json
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils import parametrize

from experiments.stage_e_relative import fit
from experiments.summarize import describe, group_rows
from src.candidates.edge import EdgeAttention
from src.candidates.routing import sorted_routing
from src.evaluators.sorted_teacher import sorted_teacher_forward, sorted_teacher_inverse, sorted_teacher_routing
from src.evaluators.synthetic import gaussian_log_density


HEADS = 2
HEAD_FEATURES = 4
TRUE_CHANNELS = (0, 1)
ACTIVITY = 1e-3
CONFIG = {
    "tokens": 12, "features": HEADS * HEAD_FEATURES, "train_size": 4096, "test_size": 1024,
    "batch_size": 96, "steps": 240, "learning_rate": 0.006, "seeds": [113, 227, 349],
    "route_cutoff": 0.25, "teacher_strength": 1.65, "source_feature_roll": 1,
    "bank_probe_strength": 1.35, "bank_samples": 768,
    "models": ["exact_oracle", "known_specialized", "tied_key", "gradient_tied", "gradient_key", "selected_key"],
}
OUTPUT = Path(__file__).parent / "results" / "stage_e_heads_v1"


def _head_transform(x, function, settings):
    states, logdets = [], []
    for channel, head in zip(TRUE_CHANNELS, x.split(HEAD_FEATURES, dim=-1)):
        aligned = head.roll(2 * channel, dims=-1)
        mapped, logdet = function(
            aligned,
            strength=settings["teacher_strength"],
            cutoff_fraction=settings["route_cutoff"],
            partner_feature_shift=settings["source_feature_roll"],
        )
        states.append(mapped.roll(-2 * channel, dims=-1))
        logdets.append(logdet)
    return torch.cat(states, dim=-1), sum(logdets)


class ExactHeadsTeacher(nn.Module):
    def __init__(self, settings):
        super().__init__()
        self.settings = settings

    def forward(self, x):
        return _head_transform(x, sorted_teacher_inverse, self.settings)

    def inverse(self, z):
        return _head_transform(z, sorted_teacher_forward, self.settings)


class TiedRouting(nn.Module):
    def forward(self, weights):
        return weights.expand(HEADS, -1)

    def right_inverse(self, weights):
        return weights[:1].clone()


def create_samples(size, tokens, seed, device, settings=CONFIG):
    random = torch.Generator(device=device).manual_seed(seed)
    base = torch.randn(size, tokens, settings["features"], device=device, generator=random)
    sample, logdet = _head_transform(base, sorted_teacher_forward, settings)
    return sample, gaussian_log_density(base) - logdet


def _set_keys(model, channels):
    with torch.no_grad():
        model.routing_weights.zero_()
        for head, channel in enumerate(channels):
            model.routing_weights[head, channel] = 1


def make_model(name, settings=CONFIG):
    if name == "exact_oracle":
        return ExactHeadsTeacher(settings)
    if name not in CONFIG["models"]:
        raise ValueError("unknown routing control")
    model = EdgeAttention(
        settings["features"], heads=HEADS, width=8, kernel="linear", relative=True, balanced=True,
        topology="sorted", positional=False, limit=1.95, route_cutoff=settings["route_cutoff"],
        partner_feature_shift=settings["source_feature_roll"],
    )
    trainable_key = name in ("gradient_key", "gradient_tied")
    if trainable_key:
        with torch.no_grad():
            model.routing_weights.fill_(0.5)
    else:
        _set_keys(model, TRUE_CHANNELS if name == "known_specialized" else (0, 0))
    if name == "gradient_tied":
        parametrize.register_parametrization(model, "routing_weights", TiedRouting())
    if not trainable_key:
        model.routing_weights.requires_grad_(False)
    return model


def _constant_probe(model, strength):
    with torch.no_grad():
        model.output.weight.zero_()
        model.output.bias.zero_()
        raw = strength / math.sqrt(model.limit**2 - strength**2)
        model.output.bias[::2] = raw
    return model


def balanced_oracle(settings=CONFIG, dtype=torch.float64):
    model = make_model("known_specialized", settings).to(dtype=dtype)
    _constant_probe(model, -settings["teacher_strength"])
    return model.requires_grad_(False)


@torch.no_grad()
def choose_keys(name, model, training, settings=CONFIG):
    if name == "exact_oracle":
        return {"initial_routing_weights": [[1., 0.], [0., 1.]]}
    if name not in ("selected_key", "tied_key"):
        return {"initial_routing_weights": model.routing_weights.detach().cpu().tolist()}
    started = time.perf_counter()
    trial = _constant_probe(make_model("known_specialized", settings).to(training.device),
                            -settings["bank_probe_strength"])
    candidates = ((0, 0), (1, 1)) if name == "tied_key" else tuple(itertools.product((0, 1), repeat=HEADS))
    selection = training[:settings["bank_samples"]]
    scores = []
    for channels in candidates:
        _set_keys(trial, channels)
        mapped, logdet = trial(selection)
        scores.append(float((-(gaussian_log_density(mapped) + logdet) / selection[0].numel()).mean()))
    best = candidates[min(range(len(candidates)), key=scores.__getitem__)]
    _set_keys(model, best)
    return {
        "selected_keys": list(best),
        "selection_training_nll": [{"keys": list(keys), "nats_per_coordinate": score}
                                   for keys, score in zip(candidates, scores)],
        "selection_samples": len(selection),
        "selection_wall_seconds": time.perf_counter() - started,
        "initial_routing_weights": model.routing_weights.detach().cpu().tolist(),
    }


def teacher_routes(x, settings=CONFIG):
    orders, gates = [], []
    for channel, head in zip(TRUE_CHANNELS, x.split(HEAD_FEATURES, dim=-1)):
        order, gate = sorted_teacher_routing(head.roll(2 * channel, dims=-1), settings["route_cutoff"])
        orders.append(order)
        gates.append(gate)
    return torch.stack(orders, dim=-2), torch.stack(gates, dim=-2)


def _states(x):
    return x.unflatten(-1, (HEADS, HEAD_FEATURES // 2, 2)).transpose(-4, -3)


def _matched_values(blocks, routes, settings):
    ordered = blocks.gather(-3, routes[..., None, None].expand(blocks.shape))
    end = 2 * (blocks.shape[-3] // 2)
    left = ordered[..., :end:2, :, :]
    right = ordered[..., 1:end:2, :, :].roll(settings["source_feature_roll"], dims=-2)
    return left, right


def alignment(x, settings=CONFIG):
    order, gate = teacher_routes(x, settings)
    left, right = _matched_values(_states(x), order, settings)
    cosine = (left * right).sum(dim=-1) / (left.norm(dim=-1) * right.norm(dim=-1)).clamp_min(1e-10)
    return (cosine * gate[..., None]).sum() / (gate.sum() * cosine.shape[-1]).clamp_min(1e-10)


def _pairs(order):
    end = 2 * (order.shape[-1] // 2)
    return order[..., :end:2], order[..., 1:end:2]


def _hits(reference, proposed, gate, directed=False):
    left, right = _pairs(proposed)
    unused = torch.full_like(proposed, -1)
    partners = unused.scatter(-1, left, torch.where(gate, right, -1))
    if not directed:
        partners = partners.scatter(-1, right, torch.where(gate, left, -1))
    source, target = _pairs(reference)
    return partners.gather(-1, source) == target


@torch.no_grad()
def route_metrics(x, weights, settings=CONFIG):
    x = x.double()
    truth, true_gate = teacher_routes(x, settings)
    blocks = _states(x)
    squared = blocks.square().sum(dim=-1)
    keys = ((squared / (1 + squared)) * x.new_tensor(weights)[:, None, :]).sum(dim=-1)
    proposed = sorted_routing(keys, cutoff=settings["route_cutoff"] / x.shape[-2])
    target_active = true_gate > ACTIVITY
    proposed_active = proposed.gate > ACTIVITY
    matches = _hits(truth, proposed.order, proposed_active)
    directed = _hits(truth, proposed.order, proposed_active, directed=True)
    count_true = target_active.sum(dim=(0, 2))
    count_model = proposed_active.sum(dim=(0, 2))
    recall = (matches & target_active).sum(dim=(0, 2)) / count_true.clamp_min(1)
    directed_recall = (directed & target_active).sum(dim=(0, 2)) / count_true.clamp_min(1)
    precision = (matches & target_active).sum(dim=(0, 2)) / count_model.clamp_min(1)
    left, right = _matched_values(blocks, truth, settings)
    r = left.square().sum(dim=-1)
    s = right.square().sum(dim=-1)
    shape = (settings["teacher_strength"] * true_gate[..., None]).square() * r / (1 + r).square() * s / (1 + s)
    teacher_mi = -torch.log1p(-shape).sum(dim=-1)
    missing = ~_hits(truth, proposed.order, proposed.gate > 0)
    miss_bound = (teacher_mi * missing).sum(dim=(0, 2)) / x.numel()
    return [
        {"head": head, "teacher_key": TRUE_CHANNELS[head],
         "teacher_active_pairs": int(count_true[head]), "model_active_pairs": int(count_model[head]),
         "undirected_recall": float(recall[head]), "directed_recall": float(directed_recall[head]),
         "precision": float(precision[head]), "missed_edge_kl_lower_bound_nats_per_coordinate": float(miss_bound[head])}
        for head in range(HEADS)
    ]


def write_summary(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len({(row["model"], row["seed"]) for row in rows}) == len(rows)
    tied = {row["seed"]: row for row in rows if row["model"] == "tied_key"}
    summary = group_rows(rows, ["model"], None)
    fields = ("undirected_recall", "directed_recall", "precision",
              "teacher_active_pairs", "model_active_pairs", "missed_edge_kl_lower_bound_nats_per_coordinate")
    for report in summary:
        group = [row for row in rows if row["model"] == report["model"]]
        report["routing"] = {
            split: [
                {"head": head, **{field: describe([row[split][head][field] for row in group])
                                  for field in fields}}
                for head in range(HEADS)
            ]
            for split in ("initial_test_routing", "test_routing", "double_length_routing")
        }
        report["selected_keys"] = {str(row["seed"]): row["selected_keys"] for row in group if "selected_keys" in row}
        report["paired_excess_difference_vs_tied"] = {
            field: describe([
                row[field]["excess_nats_per_coordinate"] -
                tied[row["seed"]][field]["excess_nats_per_coordinate"]
                for row in group if row["seed"] in tied
            ])
            for field in ("test", "double_length")
        } if any(row["seed"] in tied for row in group) else {}
    summary_path = path.parent / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def run(settings, output, device):
    torch.set_num_threads(2)
    output.mkdir(parents=True, exist_ok=True)
    metadata = {**settings, "torch": torch.__version__, "device": device,
                "gpu": torch.cuda.get_device_name() if device == "cuda" else None}
    config = output / "config.json"
    if config.exists():
        assert json.loads(config.read_text(encoding="utf-8")) == metadata
    else:
        config.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    path = output / "runs.jsonl"
    existing = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    completed = {(row["model"], row["seed"]) for row in existing}
    with path.open("a", encoding="utf-8", buffering=1) as log:
        for seed in settings["seeds"]:
            n = settings["tokens"]
            training = create_samples(settings["train_size"], n, seed + 10000, device, settings)
            test = create_samples(settings["test_size"], n, seed + 20000, device, settings)
            longer = create_samples(settings["test_size"], 2 * n, seed + 30000, device, settings)
            for name in settings["models"]:
                if (name, seed) in completed:
                    continue
                result = fit(
                    name, seed, training, test, longer, device, settings=settings,
                    model_factory=lambda label: make_model(label, settings),
                    prefit=lambda label, model, x: choose_keys(label, model, x, settings),
                    sequence_alignment=lambda x: alignment(x, settings),
                )
                final = result.get("final_routing_weights", result["initial_routing_weights"])
                result["test_routing"] = route_metrics(test[0], final, settings)
                result["double_length_routing"] = route_metrics(longer[0], final, settings)
                result["initial_test_routing"] = route_metrics(test[0], result["initial_routing_weights"], settings)
                log.write(json.dumps(result, allow_nan=False) + "\n")
                recall = tuple(round(head["undirected_recall"], 4) for head in result["test_routing"])
                gap = result["test"]["excess_nats_per_coordinate"]
                print(f"{name} {seed} {gap:.6f}: route recall {recall}", flush=True)
    write_summary(path)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run(CONFIG, OUTPUT, device)


if __name__ == "__main__":
    main()
