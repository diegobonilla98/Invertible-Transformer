import json
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils import parametrize

from experiments.stage_e_mixed_routing import CONFIG as PROBE_CONFIG
from experiments.stage_e_mixed_routing import LikelihoodProbe, UnitRouting, matched_planes, partner_hits, unit_key
from experiments.stage_e_relative import fit
from experiments.summarize import describe, group_rows
from src.candidates.edge import EdgeAttention
from src.candidates.routing import sorted_routing
from src.evaluators.mathematics import examine
from src.evaluators.mixed_routing_teacher import mixed_teacher_forward, mixed_teacher_inverse, mixed_teacher_routing
from src.evaluators.phase_teacher import _stable_coordinates
from src.evaluators.synthetic import gaussian_log_density


DEVICE = "cpu"
TEACHER_KEY = (0.39, -0.27, 0.44, -0.33, 0.22, -0.41, 0.29, 0.38)
CONFIG = {
    "tokens": 24, "features": 16, "train_size": 4096, "test_size": 1024,
    "batch_size": 96, "steps": 240, "learning_rate": 0.006, "seeds": [113, 227, 349], "threads": 2,
    "teacher_key": list(TEACHER_KEY), "teacher_strength": 1.65,
    "route_cutoff": PROBE_CONFIG["route_cutoff"], "probe_strength": PROBE_CONFIG["probe_strength"],
    "score_block": PROBE_CONFIG["score_block"], "selection_samples": 1536, "activity_threshold": 1e-3,
    "probe_budget": 242, "random_refine_initial_directions": 98,
    "refine_radii": [0.09, 0.045, 0.025, 0.012, 0.006, 0.003, 0.0015, 0.0007],
    "models": ["exact_oracle", "known_key", "gradient_key", "random_bank", "random_refined",
               "moment_sign", "moment_refined"],
}
OUTPUT = Path(__file__).parent / "results" / "stage_e_phase_moment_routing_v1"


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
    with torch.no_grad():
        if name == "known_key":
            model.routing_weights.copy_(unit_key(model.routing_weights.new_tensor(TEACHER_KEY)))
        elif name == "gradient_key":
            model.routing_weights.fill_(1 / math.sqrt(len(TEACHER_KEY)))
    if name == "gradient_key":
        parametrize.register_parametrization(model, "routing_weights", UnitRouting())
    else:
        model.routing_weights.requires_grad_(False)
    return model


def create_samples(size, tokens, seed):
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    base = torch.randn(size, tokens, CONFIG["features"], device=DEVICE, generator=generator)
    x, logdet = mixed_teacher_forward(base, TEACHER_KEY, CONFIG["teacher_strength"], CONFIG["route_cutoff"])
    return x, gaussian_log_density(base) - logdet


def alignment(x):
    order, gate = mixed_teacher_routing(x, TEACHER_KEY, CONFIG["route_cutoff"])
    active, source = matched_planes(x, order)
    denominator = (active.norm(dim=-1) * source.norm(dim=-1)).clamp_min(1e-10)
    cosine = (active * source).sum(dim=-1) / denominator
    return (cosine * gate[..., None]).sum() / (gate.sum() * cosine.shape[-1]).clamp_min(1e-10)


def phase_and_powers(x):
    planes = x.unflatten(-1, (-1, 2))
    radius = planes.norm(dim=-1, keepdim=True)
    phase = (planes / torch.where(radius > 0, radius, 1)).flatten(-2)
    _, _, powers, _ = _stable_coordinates(planes)
    return phase, powers


def moment_matrix(x):
    phase, powers = phase_and_powers(x)
    plane_count = powers.shape[-1]
    weights = (phase * phase.sum(dim=-2, keepdim=True)).sum(dim=-1)
    mixed = phase.mT @ powers
    matrix = ((powers.mT @ (powers * weights[..., None])) - mixed.mT @ mixed).mean(dim=0) / plane_count
    return 0.5 * (matrix + matrix.mT)


def moment_reference(x):
    phase, powers = phase_and_powers(x)
    first, second = torch.triu_indices(x.shape[-2], x.shape[-2], offset=1)
    scores = (phase[:, first] * phase[:, second]).sum(dim=-1) / powers.shape[-1]
    differences = powers[:, first] - powers[:, second]
    return torch.einsum("bn,bni,bnj->ij", scores, differences, differences) / x.shape[0]


def tangent_axes(center):
    coordinates = torch.arange(center.numel(), device=center.device)
    axes = torch.eye(center.numel(), dtype=center.dtype, device=center.device)
    pivot = center.abs().argmax()
    reference = -center[pivot].sign() * axes[pivot]
    normal = unit_key(center - reference)
    reflection = axes - 2 * normal[:, None] * normal
    return reflection[coordinates != pivot]


def geodesic_spokes(center, count, distance, generator):
    basis = tangent_axes(center)
    extra = torch.randn(count - len(basis), center.numel(), generator=generator, dtype=center.dtype)
    projected = extra - (extra @ center)[:, None] * center
    tangents = torch.cat((basis, unit_key(projected)))
    tangents = torch.cat((tangents, -tangents))
    return math.cos(distance) * center + math.sin(distance) * tangents


def key_angle(estimated, truth, oriented=True):
    dot = (unit_key(estimated) @ unit_key(truth)).clamp(-1, 1)
    if not oriented:
        dot = dot.abs()
    return math.degrees(dot.acos().item())


def refine_candidates(probe, candidates, losses, generator):
    initial = len(candidates)
    direction_count = (CONFIG["probe_budget"] - initial) // (2 * len(CONFIG["refine_radii"]))
    assert initial + direction_count * 2 * len(CONFIG["refine_radii"]) == CONFIG["probe_budget"]
    stages = []
    for radius in CONFIG["refine_radii"]:
        center = candidates[losses.argmin()]
        proposed = geodesic_spokes(center, direction_count, radius, generator)
        candidates = torch.cat((candidates, proposed))
        losses = torch.cat((losses, probe.score(proposed)))
        stages.append({"radius_radians": radius, "directions": len(proposed), "best_nll": losses.min().item()})
    return candidates, losses, stages


@torch.no_grad()
def choose_key(name, model, train, seed):
    if name == "exact_oracle":
        return {"initial_routing_weights": [unit_key(train.new_tensor(TEACHER_KEY)).tolist()]}
    if name in ("known_key", "gradient_key"):
        return {"initial_routing_weights": model.routing_weights.detach().tolist()}

    started = time.perf_counter()
    selection = train[:CONFIG["selection_samples"]].double()
    probe = LikelihoodProbe(selection)
    generator = torch.Generator(device=DEVICE).manual_seed(seed + 50001)
    if name.startswith("moment"):
        _, vectors = torch.linalg.eigh(moment_matrix(selection))
        direction = vectors[:, 0]
        candidates = torch.stack((direction, -direction))
    else:
        count = CONFIG["probe_budget"] if name == "random_bank" else CONFIG["random_refine_initial_directions"]
        random = unit_key(torch.randn(count // 2, selection.shape[-1] // 2, generator=generator, dtype=selection.dtype))
        candidates = torch.cat((random, -random))
    losses = probe.score(candidates)
    stages = [{"radius_radians": None, "directions": len(candidates), "best_nll": losses.min().item()}]
    beginning = candidates[losses.argmin()].tolist()
    if name.endswith("_refined"):
        candidates, losses, refinement_stages = refine_candidates(probe, candidates, losses, generator)
        stages.extend(refinement_stages)

    key = candidates[losses.argmin()]
    model.routing_weights.copy_(key)
    return {
        "initial_routing_weights": model.routing_weights.detach().tolist(), "direction_before_refinement": beginning,
        "selection_candidates": len(candidates), "selection_samples": len(selection),
        "selection_wall_seconds": time.perf_counter() - started, "selection_stages": stages,
    }


def conditional_moment_audit(x):
    truth = unit_key(x.new_tensor(TEACHER_KEY))
    order, gate = mixed_teacher_routing(x, TEACHER_KEY, CONFIG["route_cutoff"])
    active, source = matched_planes(x, order)
    _, _, active_powers, _ = _stable_coordinates(active)
    _, _, source_powers, _ = _stable_coordinates(source)
    r = active.square().sum(-1)
    s = source.square().sum(-1)
    amplitude = ((CONFIG["teacher_strength"] * gate[..., None]) * r.sqrt() / (1 + r) * (s / (1 + s)).sqrt())
    scores = amplitude.mean(-1)
    differences = active_powers - source_powers
    conditional = torch.einsum("bn,bni,bnj->ij", scores, differences, differences) / len(x)
    empirical = moment_matrix(x)
    basis = tangent_axes(truth)
    tangent_min = torch.linalg.eigvalsh(basis @ conditional @ basis.mT)[0].item()
    true_energy = (truth @ conditional @ truth).clamp_min(0).item()
    delta = torch.linalg.matrix_norm(conditional - empirical, ord=2).item()
    cross = (basis @ conditional @ truth).norm().item()
    conditional_values, conditional_vectors = torch.linalg.eigh(conditional)
    empirical_values, empirical_vectors = torch.linalg.eigh(empirical)
    assert tangent_min > 0
    bound = (math.sqrt(true_energy + 2 * delta) + math.sqrt(true_energy)) / math.sqrt(tangent_min)
    projective_angle = key_angle(empirical_vectors[:, 0], truth, oriented=False)
    assert math.sin(math.radians(projective_angle)) <= bound + 1e-12
    gap = tangent_min - true_energy - 2 * delta
    tangent_bound = math.degrees(math.atan((cross + delta) / gap)) if gap > 0 else None
    assert tangent_bound is None or projective_angle <= tangent_bound + 1e-10
    return {
        "conditional_tangent_min_eigenvalue": tangent_min, "conditional_true_direction_energy": true_energy,
        "conditional_expected_weight_sum_per_sequence": scores.sum(-1).mean().item(),
        "weighted_projected_gap_rms": math.sqrt(true_energy / scores.sum(-1).mean().item()),
        "empirical_conditional_operator_norm_difference": delta, "sine_bound": bound,
        "projective_angle_bound_degrees": math.degrees(math.asin(min(bound, 1))),
        "conditional_cross_residual": cross, "tangent_separation_margin": gap,
        "projective_angle_gap_bound_degrees": tangent_bound,
        "conditional_smallest_eigenvector_projective_error_degrees": key_angle(
            conditional_vectors[:, 0], truth, oriented=False
        ),
        "empirical_smallest_eigenvector_projective_error_degrees": projective_angle,
        "conditional_eigenvalues": conditional_values.tolist(), "empirical_eigenvalues": empirical_values.tolist(),
        "teacher_active_fraction": (gate > CONFIG["activity_threshold"]).double().mean().item(),
        "teacher_mean_gate": gate.mean().item(),
    }


@torch.no_grad()
def route_metrics(x, weights):
    x = x.double()
    found = unit_key(x.new_tensor(weights).reshape(-1))
    truth = unit_key(x.new_tensor(TEACHER_KEY))
    order, gate = mixed_teacher_routing(x, TEACHER_KEY, CONFIG["route_cutoff"])
    _, powers = phase_and_powers(x)
    proposal = sorted_routing(powers @ found, CONFIG["route_cutoff"] / x.shape[-2])
    target_active = gate > CONFIG["activity_threshold"]
    model_active = proposal.gate > CONFIG["activity_threshold"]
    undirected = partner_hits(order, proposal.order, model_active, directed=False) & target_active
    directed = partner_hits(order, proposal.order, model_active, directed=True) & target_active
    missed = ~partner_hits(order, proposal.order, proposal.gate > 0, directed=False)
    active, source = matched_planes(x, order)
    r, s = active.square().sum(-1), source.square().sum(-1)
    shape_sq = (CONFIG["teacher_strength"] * gate[..., None]).square() * r / (1 + r).square() * s / (1 + s)
    return {
        "oriented_key_error_degrees": key_angle(found, truth),
        "projective_key_error_degrees": key_angle(found, truth, oriented=False),
        "active_undirected_recall": (undirected.sum() / target_active.sum().clamp_min(1)).item(),
        "active_directed_recall": (directed.sum() / target_active.sum().clamp_min(1)).item(),
        "active_precision": (undirected.sum() / model_active.sum().clamp_min(1)).item(),
        "teacher_active_pairs": target_active.sum().item(), "model_active_pairs": model_active.sum().item(),
        "missing_edge_kl_lower_bound_nats_per_coordinate": (
            -torch.log1p(-shape_sq).sum(-1) * missed
        ).sum().item() / x.numel(),
    }


@torch.no_grad()
def preflight():
    torch.manual_seed(87431)
    x = torch.randn(8, 11, CONFIG["features"], dtype=torch.float64)
    x[:, 4] = x[:, 0]
    x[0, 1] = 0
    moment_error = (moment_matrix(x) - moment_reference(x)).abs().max().item()
    model = make_model("known_key").double()
    key = unit_key(x.new_tensor(TEACHER_KEY))
    model.output.weight.zero_()
    model.output.bias.zero_()
    candidates = torch.stack((key, -key, unit_key(x.new_ones(key.shape))))

    def set_strength(strength):
        model.output.bias[::2] = -strength / math.sqrt(model.limit**2 - strength**2)

    set_strength(CONFIG["probe_strength"])
    scores = LikelihoodProbe(x).score(candidates)
    slow = []
    for candidate in candidates:
        model.routing_weights.copy_(candidate)
        mapped, logdet = model(x)
        slow.append(-(gaussian_log_density(mapped) + logdet).mean() / x[0].numel())
    probe_error = (scores - torch.stack(slow)).abs().max().item()
    model.routing_weights.copy_(key)
    set_strength(CONFIG["teacher_strength"])
    mapped, logdet = model(x)
    oracle = ExactMixedTeacher()
    base, exact_logdet = oracle(x)
    density_error = (gaussian_log_density(mapped) + logdet - gaussian_log_density(base) - exact_logdet)
    density_error = density_error.abs().max().item()
    fractions = x.new_tensor([0.01, 0.26, 0.51, 0.76, 0.99])
    radii = (fractions / (1 - fractions)).sqrt()
    angles = x.new_tensor([0.25, -0.7, 0.9, 0.1, -0.3])
    active = x.new_ones((5, CONFIG["features"]))
    active[:, 0] = radii * angles.cos()
    active[:, 1] = radii * angles.sin()
    audited = examine(oracle, active, torch.randn_like(active))
    fields = ("inverse_forward_relative", "forward_inverse_independent_relative",
              "forward_logdet_error", "inverse_logdet_error", "inverse_jacobian_product_error")
    assert abs(audited["forward_full_logdet"]) > 1e-3
    assert max([moment_error, probe_error, density_error] + [audited[key] for key in fields]) < 1e-10
    return {
        "laplacian_vs_pair_sum_max_abs_error": moment_error,
        "probe_nll_max_discrepancy": probe_error, "pointwise_oracle_likelihood_max_discrepancy": density_error,
        "full_jacobian_active_case": {key: audited[key] for key in (*fields, "forward_full_logdet")},
    }


def write_summary(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    by_seed = {(row["seed"], row["model"]): row for row in rows}
    expected = {(seed, name) for seed in CONFIG["seeds"] for name in CONFIG["models"]}
    assert len(rows) == len(by_seed) and set(by_seed) == expected
    summary = group_rows(rows, ["model"], None)
    for report in summary:
        model = report["model"]
        group = [by_seed[(seed, model)] for seed in CONFIG["seeds"]]
        fields = ("initial_test_routing", "test_routing", "double_length_routing")
        report["routing"] = {
            field: {metric: describe([row[field][metric] for row in group]) for metric in group[0][field]}
            for field in fields
        }
        report["selection"] = {
            field: describe([row[field] for row in group]) for field in
            ("selection_candidates", "selection_samples", "selection_wall_seconds", "pre_refinement_key_error_degrees")
            if field in group[0]
        }
        report["paired_excess_vs_baseline"] = {
            baseline: {
                split: describe([
                    row[split]["excess_nats_per_coordinate"]
                    - by_seed[(row["seed"], baseline)][split]["excess_nats_per_coordinate"]
                    for row in group
                ]) for split in ("test", "double_length")
            } for baseline in ("random_bank", "random_refined", "gradient_key", "known_key")
        }
    (path.parent / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    torch.set_num_threads(CONFIG["threads"])
    torch.set_num_interop_threads(1)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    metadata = {**CONFIG, "torch": torch.__version__, "device": DEVICE}
    config = OUTPUT / "config.json"
    if config.exists():
        assert json.loads(config.read_text(encoding="utf-8")) == metadata
    else:
        config.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    verification = preflight()
    path = OUTPUT / "runs.jsonl"
    existing = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    completed = {(row["model"], row["seed"]) for row in existing}
    diagnostics = []
    with path.open("a", encoding="utf-8", buffering=1) as log:
        for seed in CONFIG["seeds"]:
            tokens = CONFIG["tokens"]
            training = create_samples(CONFIG["train_size"], tokens, seed + 10000)
            test = create_samples(CONFIG["test_size"], tokens, seed + 20000)
            longer = create_samples(CONFIG["test_size"], 2 * tokens, seed + 30000)
            diagnostics.append({"seed": seed, **conditional_moment_audit(
                training[0][:CONFIG["selection_samples"]].double()
            )})
            for name in CONFIG["models"]:
                if (name, seed) in completed:
                    continue
                result = fit(name, seed, training, test, longer, DEVICE, model_factory=make_model,
                             sequence_alignment=alignment, settings=CONFIG,
                             prefit=lambda selected, model, train: choose_key(selected, model, train, seed))
                initial = result["initial_routing_weights"]
                final = result.get("final_routing_weights", initial)
                result["initial_test_routing"] = route_metrics(test[0], initial)
                result["test_routing"] = route_metrics(test[0], final)
                result["double_length_routing"] = route_metrics(longer[0], final)
                if "direction_before_refinement" in result:
                    starting = torch.tensor(result["direction_before_refinement"], dtype=torch.float64)
                    result["pre_refinement_key_error_degrees"] = key_angle(starting, starting.new_tensor(TEACHER_KEY))
                log.write(json.dumps(result, allow_nan=False) + "\n")
                gap = result["test"]["excess_nats_per_coordinate"]
                routing = result["test_routing"]
                print(f"{name} {seed} nats {gap:.6f} angle {routing['oriented_key_error_degrees']:.3f}"
                      f" recall {routing['active_directed_recall']:.3f}", flush=True)
    check = {"preflight": verification, "conditional_training_moment_diagnostics": diagnostics}
    (OUTPUT / "checks.json").write_text(json.dumps(check, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_summary(path)


if __name__ == "__main__":
    main()
