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
from src.evaluators.mathematics import examine
from src.evaluators.mixed_routing_teacher import mixed_teacher_forward, mixed_teacher_inverse, mixed_teacher_routing
from src.evaluators.phase_teacher import _stable_coordinates
from src.evaluators.synthetic import gaussian_log_density


DEVICE = "cpu"
ACTIVITY = 1e-3
TEACHER_KEY = (0.71, -0.52, 0.46)
CONFIG = {
    "tokens": 12, "features": 6, "train_size": 4096, "test_size": 1024,
    "batch_size": 96, "steps": 240, "learning_rate": 0.006, "seeds": [113, 227, 349],
    "route_cutoff": 0.25, "teacher_key": list(TEACHER_KEY), "teacher_strength": 1.65,
    "probe_strength": 1.35, "selection_samples": 768, "coarse_hemisphere_directions": 96,
    "refine_starts": 3, "refine_spokes": 8, "refine_steps": [0.20, 0.08, 0.032, 0.012, 0.0048],
    "score_block": 8,
    "models": ["exact_oracle", "known_key", "one_hot_bank", "gradient_key", "sphere_frozen", "sphere_gradient"],
}
OUTPUT = Path(__file__).parent / "results" / "stage_e_mixed_routing_v1"


def unit_key(value):
    return value / value.norm(dim=-1, keepdim=True).clamp_min(1e-12)


class UnitRouting(nn.Module):
    def forward(self, weight):
        return unit_key(weight)


class ExactMixedTeacher(nn.Module):
    def forward(self, x):
        return mixed_teacher_inverse(x, TEACHER_KEY, CONFIG["teacher_strength"], CONFIG["route_cutoff"])

    def inverse(self, z):
        return mixed_teacher_forward(z, TEACHER_KEY, CONFIG["teacher_strength"], CONFIG["route_cutoff"])


def make_model(name):
    if name == "exact_oracle":
        return ExactMixedTeacher()
    model = EdgeAttention(
        CONFIG["features"], heads=1, width=8, kernel="linear", relative=True, balanced=True,
        topology="sorted", positional=False, limit=1.95, route_cutoff=CONFIG["route_cutoff"],
    )
    trainable_key = name in ("gradient_key", "sphere_gradient")
    with torch.no_grad():
        if name == "known_key":
            model.routing_weights.copy_(unit_key(model.routing_weights.new_tensor(TEACHER_KEY)))
        elif trainable_key:
            model.routing_weights.fill_(1 / math.sqrt(CONFIG["features"] // 2))
    if trainable_key:
        parametrize.register_parametrization(model, "routing_weights", UnitRouting())
    else:
        model.routing_weights.requires_grad_(False)
    return model


def create_samples(size, tokens, seed):
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    base = torch.randn(size, tokens, CONFIG["features"], device=DEVICE, generator=generator)
    x, logdet = mixed_teacher_forward(base, TEACHER_KEY, CONFIG["teacher_strength"], CONFIG["route_cutoff"])
    return x, gaussian_log_density(base) - logdet


def matched_planes(x, order):
    ordered = torch.take_along_dim(x, order[..., None], dim=-2).unflatten(-1, (-1, 2))
    end = 2 * (x.shape[-2] // 2)
    return ordered[..., :end:2, :, :], ordered[..., 1:end:2, :, :]


def alignment(x):
    order, gate = mixed_teacher_routing(x, TEACHER_KEY, CONFIG["route_cutoff"])
    left, right = matched_planes(x, order)
    denominator = (left.norm(dim=-1) * right.norm(dim=-1)).clamp_min(1e-10)
    cosine = (left * right).sum(dim=-1) / denominator
    return (cosine * gate[..., None]).sum() / (gate.sum() * cosine.shape[-1]).clamp_min(1e-10)


class LikelihoodProbe:
    def __init__(self, x):
        self.cutoff = CONFIG["route_cutoff"] / x.shape[-2]
        self.paired = 2 * (x.shape[-2] // 2)
        self.dimension = x[0].numel()
        self.base_log_density = gaussian_log_density(x)
        source, active, self.powers, _ = _stable_coordinates(x.unflatten(-1, (-1, 2)))
        self.active = torch.view_as_complex(active.contiguous()).conj()
        self.source = torch.view_as_complex(source.contiguous())

    def score(self, directions, strength=CONFIG["probe_strength"]):
        losses = []
        for weights in directions.split(CONFIG["score_block"]):
            route = sorted_routing(torch.einsum("bnc,kc->kbn", self.powers, weights), self.cutoff)
            left = route.order[..., :self.paired:2, None]
            right = route.order[..., 1:self.paired:2, None]
            ordered_active = torch.take_along_dim(self.active.unsqueeze(0), left, dim=-2)
            ordered_source = torch.take_along_dim(self.source.unsqueeze(0), right, dim=-2)
            offset = (-strength * route.gate[..., None]) * ordered_active * ordered_source
            magnitude = offset.real.square() + offset.imag.square()
            slopes = torch.log1p(-magnitude) - torch.log1p(2 * offset.real + magnitude)
            loss = -(self.base_log_density + slopes.sum(dim=(-2, -1))).mean(-1) / self.dimension
            losses.append(loss)
        return torch.cat(losses)


def hemisphere(count, like):
    index = torch.arange(count, dtype=like.dtype, device=like.device)
    latitude = (index + 0.5) / count
    angle = (math.pi * (3 - math.sqrt(5))) * index
    radial = (1 - latitude.square()).sqrt()
    directions = torch.stack((radial * angle.cos(), radial * angle.sin(), latitude), dim=-1)
    return torch.cat((directions, -directions))


def refinement_ring(centers, axes, distance):
    basis = axes[centers.abs().argmin(dim=-1)]
    first = unit_key(torch.linalg.cross(centers, basis))
    second = torch.linalg.cross(centers, first)
    spokes = torch.arange(CONFIG["refine_spokes"], dtype=centers.dtype, device=centers.device)
    angles = spokes * (2 * math.pi / len(spokes))
    tangent = first[:, None, :] * angles.cos()[:, None] + second[:, None, :] * angles.sin()[:, None]
    return (math.cos(distance) * centers[:, None, :] + math.sin(distance) * tangent).flatten(0, 1)


@torch.no_grad()
def choose_key(name, model, train):
    if name == "exact_oracle":
        return {"initial_routing_weights": [unit_key(train.new_tensor(TEACHER_KEY)).tolist()]}
    if name not in ("one_hot_bank", "sphere_frozen", "sphere_gradient"):
        return {"initial_routing_weights": model.routing_weights.detach().tolist()}
    started = time.perf_counter()
    selection = train[:CONFIG["selection_samples"]].double()
    probe = LikelihoodProbe(selection)
    axes = torch.eye(3, dtype=selection.dtype, device=selection.device)
    candidates = axes if name == "one_hot_bank" else torch.cat((axes, -axes, hemisphere(
        CONFIG["coarse_hemisphere_directions"], selection
    )))
    loss = probe.score(candidates)
    stages = [{"radius_radians": None, "directions": len(candidates), "best_nll": loss.min().item()}]
    if name != "one_hot_bank":
        for distance in CONFIG["refine_steps"]:
            centers = candidates[loss.topk(CONFIG["refine_starts"], largest=False).indices]
            proposed = refinement_ring(centers, axes, distance)
            candidates = torch.cat((candidates, proposed))
            loss = torch.cat((loss, probe.score(proposed)))
            stages.append({"radius_radians": distance, "directions": len(proposed), "best_nll": loss.min().item()})
    key = candidates[loss.argmin()]
    if parametrize.is_parametrized(model, "routing_weights"):
        model.parametrizations.routing_weights.original.copy_(key)
    else:
        model.routing_weights.copy_(key)
    return {
        "initial_routing_weights": model.routing_weights.detach().tolist(),
        "selection_candidates": len(candidates), "selection_samples": len(selection),
        "selection_wall_seconds": time.perf_counter() - started, "selection_stages": stages,
    }


def partner_hits(reference_order, model_order, gate, directed):
    end = 2 * gate.shape[-1]
    source, target = model_order[..., :end:2], model_order[..., 1:end:2]
    partner = torch.full_like(model_order, -1).scatter(-1, source, torch.where(gate, target, -1))
    if not directed:
        partner = partner.scatter(-1, target, torch.where(gate, source, -1))
    return partner.gather(-1, reference_order[..., :end:2]) == reference_order[..., 1:end:2]


@torch.no_grad()
def route_metrics(x, weights):
    x = x.double()
    found = unit_key(x.new_tensor(weights).reshape(-1))
    truth = unit_key(x.new_tensor(TEACHER_KEY))
    cosine = (found @ truth).clamp(-1, 1)
    order, gate = mixed_teacher_routing(x, TEACHER_KEY, CONFIG["route_cutoff"])
    _, _, powers, _ = _stable_coordinates(x.unflatten(-1, (-1, 2)))
    proposal = sorted_routing(powers @ found, CONFIG["route_cutoff"] / x.shape[-2])
    target_active = gate > ACTIVITY
    model_active = proposal.gate > ACTIVITY
    undirected = partner_hits(order, proposal.order, model_active, directed=False) & target_active
    directed = partner_hits(order, proposal.order, model_active, directed=True) & target_active
    missing = ~partner_hits(order, proposal.order, proposal.gate > 0, directed=False)
    left, right = matched_planes(x, order)
    r, s = left.square().sum(-1), right.square().sum(-1)
    shape_sq = (CONFIG["teacher_strength"] * gate[..., None]).square() * r / (1 + r).square() * s / (1 + s)
    information = -torch.log1p(-shape_sq).sum(-1)
    return {
        "oriented_key_error_degrees": math.degrees(cosine.acos().item()),
        "projective_key_error_degrees": math.degrees(cosine.abs().acos().item()),
        "teacher_active_pairs": target_active.sum().item(), "model_active_pairs": model_active.sum().item(),
        "active_undirected_recall": (undirected.sum() / target_active.sum().clamp_min(1)).item(),
        "active_directed_recall": (directed.sum() / target_active.sum().clamp_min(1)).item(),
        "active_precision": (undirected.sum() / model_active.sum().clamp_min(1)).item(),
        "missing_edge_kl_lower_bound_nats_per_coordinate": (information * missing).sum().item() / x.numel(),
    }


@torch.no_grad()
def teacher_signal(x, weights):
    order, gate = mixed_teacher_routing(x.double(), weights, CONFIG["route_cutoff"])
    left, right = matched_planes(x.double(), order)
    r, s = left.square().sum(-1), right.square().sum(-1)
    shape_sq = (CONFIG["teacher_strength"] * gate[..., None]).square() * r / (1 + r).square() * s / (1 + s)
    return {
        "active_fraction": (gate > ACTIVITY).double().mean().item(), "mean_gate": gate.mean().item(),
        "total_conditional_phase_information_nats_per_coordinate": -torch.log1p(-shape_sq).sum().item() / x.numel(),
    }


@torch.no_grad()
def preflight():
    torch.manual_seed(87431)
    x = torch.randn(8, 11, CONFIG["features"], dtype=torch.float64)
    x[:, 4] = x[:, 0]
    x[0, 1] = 0
    model = make_model("known_key").double()
    key = unit_key(x.new_tensor(TEACHER_KEY))
    model.routing_weights.copy_(key)
    model.output.weight.zero_()
    model.output.bias.zero_()
    strength = CONFIG["probe_strength"]
    model.output.bias[::2] = -strength / math.sqrt(model.limit**2 - strength**2)
    probe = LikelihoodProbe(x).score(torch.stack((key, -key, x.new_tensor([1., 0., 0.]))))
    slow = []
    for candidate in (key, -key, x.new_tensor([1., 0., 0.])):
        model.routing_weights.copy_(candidate)
        mapped, logdet = model(x)
        slow.append(-(gaussian_log_density(mapped) + logdet).mean() / x[0].numel())
    probe_discrepancy = (probe - torch.stack(slow)).abs().max().item()
    model.routing_weights.copy_(key)
    strength = CONFIG["teacher_strength"]
    model.output.bias[::2] = -strength / math.sqrt(model.limit**2 - strength**2)
    evaluated, logdet = model(x)
    oracle_latent, oracle_logdet = ExactMixedTeacher()(x)
    logness = gaussian_log_density(evaluated) + logdet
    oracle_logness = gaussian_log_density(oracle_latent) + oracle_logdet
    oracle_likelihood_discrepancy = (logness - oracle_logness).abs().max().item()
    teacher_round_trip = (ExactMixedTeacher().inverse(oracle_latent)[0] - x).abs().max().item()
    assert max(probe_discrepancy, oracle_likelihood_discrepancy, teacher_round_trip) < 1e-11
    fields = ("inverse_forward_relative", "forward_inverse_independent_relative",
              "forward_logdet_error", "inverse_logdet_error", "inverse_jacobian_product_error")
    cases = []
    fractions = x.new_tensor([0.06, 0.30, 0.54, 0.79, 0.96])
    radii = (fractions / (1 - fractions)).sqrt()
    angles = x.new_tensor([0.25, -0.7, 0.9, 0.1, -0.3])
    active = x.new_ones((5, CONFIG["features"]))
    active[:, 0] = radii * angles.cos()
    active[:, 1] = radii * angles.sin()
    for data in (x[0, :4], x[1, :5], active):
        audit = examine(ExactMixedTeacher(), data, torch.randn_like(data))
        cases.append({"tokens": len(data), "full_logdet": audit["forward_full_logdet"],
                      **{field: audit[field] for field in fields}})
        assert max(audit[field] for field in fields) < 1e-11
    assert abs(cases[-1]["full_logdet"]) > 1e-3
    return {"probe_nll_max_discrepancy": probe_discrepancy,
            "pointwise_oracle_likelihood_max_discrepancy": oracle_likelihood_discrepancy,
            "oracle_max_round_trip": teacher_round_trip, "dtype": str(x.dtype),
            "oracle_full_jacobian_cases": cases}


def write_summary(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len({(row["model"], row["seed"]) for row in rows}) == len(rows) == len(CONFIG["seeds"]) * len(CONFIG["models"])
    summary = group_rows(rows, ["model"], None)
    baselines = ("one_hot_bank", "gradient_key")
    per_seed = {(row["seed"], row["model"]): row for row in rows}
    for report in summary:
        group = [row for row in rows if row["model"] == report["model"]]
        fields = ("test_routing", "initial_test_routing", "double_length_routing")
        report["routing"] = {
            field: {metric: describe([row[field][metric] for row in group]) for metric in group[0][field]}
            for field in fields
        }
        report["selection"] = {
            field: describe([row[field] for row in group]) for field in (
                "selection_candidates", "selection_samples", "selection_wall_seconds",
            ) if field in group[0]
        }
        report["paired_excess_vs_baseline"] = {
            baseline: {
                split: describe([
                    row[split]["excess_nats_per_coordinate"] -
                    per_seed[(row["seed"], baseline)][split]["excess_nats_per_coordinate"]
                    for row in group
                ]) for split in ("test", "double_length")
            } for baseline in baselines
        }
    (path.parent / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    torch.set_num_threads(2)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    metadata = {**CONFIG, "torch": torch.__version__, "device": DEVICE, "threads": torch.get_num_threads()}
    config = OUTPUT / "config.json"
    if config.exists():
        assert json.loads(config.read_text(encoding="utf-8")) == metadata
    else:
        config.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    verification = preflight()
    path = OUTPUT / "runs.jsonl"
    existing = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    completed = {(row["model"], row["seed"]) for row in existing}
    signals = []
    with path.open("a", encoding="utf-8", buffering=1) as log:
        for seed in CONFIG["seeds"]:
            n = CONFIG["tokens"]
            training = create_samples(CONFIG["train_size"], n, seed + 10000)
            test = create_samples(CONFIG["test_size"], n, seed + 20000)
            longer = create_samples(CONFIG["test_size"], 2 * n, seed + 30000)
            for x, _ in (test, longer):
                signals.append({"seed": seed, "tokens": x.shape[-2], "mixed": teacher_signal(x, TEACHER_KEY),
                                "one_hot_reference": teacher_signal(x, (1., 0., 0.))})
            for name in CONFIG["models"]:
                if (name, seed) in completed:
                    continue
                result = fit(name, seed, training, test, longer, DEVICE, model_factory=make_model,
                             sequence_alignment=alignment, settings=CONFIG, prefit=choose_key)
                initial = result["initial_routing_weights"]
                final = result.get("final_routing_weights", initial)
                result["initial_test_routing"] = route_metrics(test[0], initial)
                result["test_routing"] = route_metrics(test[0], final)
                result["double_length_routing"] = route_metrics(longer[0], final)
                log.write(json.dumps(result, allow_nan=False) + "\n")
                gap = result["test"]["excess_nats_per_coordinate"]
                routing = result["test_routing"]
                print(f"{name} {seed} nats {gap:.6f} angle {routing['oriented_key_error_degrees']:.3f}"
                      f" recall {routing['active_directed_recall']:.3f}", flush=True)
    (OUTPUT / "teacher_signal.json").write_text(
        json.dumps({"preflight": verification, "signals": signals}, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    write_summary(path)


if __name__ == "__main__":
    main()
