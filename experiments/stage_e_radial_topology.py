import itertools
import json
import math
import statistics
import time
from pathlib import Path

import torch

from src.architectures.hybrid import Composition
from src.candidates.harmonic_phase_edges import HarmonicPhaseEdges
from src.candidates.radial_topology_switch import RadialTopologySwitch
from src.evaluators.phase_graph_teacher import PhaseGraphTeacher


OUTPUT = Path(__file__).parent / "results" / "stage_e_radial_topology_v1"
CONFIG = {
    "seeds": [967, 971, 977], "levels": [1, 2, 3], "train_tokens": 32, "transfer_tokens": 64,
    "train_examples": 10240, "selection_examples": 2048, "held_examples": 4096,
    "batch": 96, "steps": 360, "lr": 0.013, "heads": 2, "width": 5, "phase_limit": 0.9,
    "scales": [0.53, 0.68, 0.83, 1.04, 1.42], "collar": 0.055, "initial_threshold": 0.46,
    "teacher_threshold_min": 0.42, "teacher_threshold_max": 0.50, "strengths": [0.76, 0.82],
}


class PositiveBranchTeacher(PhaseGraphTeacher):
    def __init__(self, level, threshold, angle, strength):
        super().__init__(stride=1 << level, angle=angle, strength=strength)
        self.threshold = threshold

    def _score(self, energy):
        delta = energy.mean(dim=-1) - self.threshold
        square = delta.square()
        return square / (CONFIG["collar"]**2 + square)


class SwitchedTopologyTeacher:
    def __init__(self, levels, threshold, angles):
        self.levels, self.threshold, self.angles = levels, threshold, angles
        self.branches = tuple(PositiveBranchTeacher(level, threshold, angle, strength)
                              for level, angle, strength in zip(levels, angles, CONFIG["strengths"]))

    @staticmethod
    def statistic(state):
        square = state.square().sum(dim=-1)
        return (square / (1 + square)).mean(dim=-1)

    def route(self, state):
        return self.statistic(state) > self.threshold

    def forward(self, state):
        route = self.route(state)
        a, b = [branch.forward(state) for branch in self.branches]
        return torch.where(route[..., None, None], b[0], a[0]), torch.where(route, b[1], a[1])

    def inverse(self, state):
        route = self.route(state)
        a, b = [branch.inverse(state) for branch in self.branches]
        return torch.where(route[..., None, None], b[0], a[0]), torch.where(route, b[1], a[1])

    def phase_log_prob(self, state):
        scores = [branch.phase_log_prob(state) for branch in self.branches]
        return torch.where(self.route(state), scores[1], scores[0])

    def base_log_prob(self, state):
        scales = state.new_tensor(CONFIG["scales"])
        energy = state.square().sum(dim=(-2, -1))
        density = -energy[..., None] / (2 * scales.square()) - state.shape[-2] * math.log(2 * math.pi) - 2 * state.shape[-2] * scales.log()
        return torch.logsumexp(density, dim=-1) - math.log(len(CONFIG["scales"]))

    def product_gap(self, state):
        gaps = [branch.analytic_product_kl(state) for branch in self.branches]
        return torch.where(self.route(state), gaps[1], gaps[0])

    def fixed_graph_gap(self, state, level):
        return torch.where(self.active_level(state) != level, self.product_gap(state), 0)

    def active_level(self, state):
        route = self.route(state)
        first, second = (torch.full_like(route, level, dtype=torch.int64) for level in self.levels)
        return torch.where(route, second, first)

    @staticmethod
    def sample_base(count, tokens, seed):
        random = torch.Generator(device="cpu").manual_seed(seed)
        modes = torch.randint(len(CONFIG["scales"]), (count,), generator=random)
        scales = torch.tensor(CONFIG["scales"], dtype=torch.float32)[modes]
        return scales[:, None, None] * torch.randn(count, tokens, 2, generator=random)

    def sample(self, count, tokens, seed):
        return self.forward(self.sample_base(count, tokens, seed))[0]


def build_model(family, levels):
    settings = {"order": 2, "heads": CONFIG["heads"], "width": CONFIG["width"], "limit": CONFIG["phase_limit"]}
    if family == "dynamic":
        return RadialTopologySwitch(levels=levels, threshold=CONFIG["initial_threshold"], collar=CONFIG["collar"], **settings)
    if family == "single":
        return HarmonicPhaseEdges(level=levels[0], **settings)
    return Composition([HarmonicPhaseEdges(level=level, **settings) for level in levels])


def candidate_levels(family):
    levels = CONFIG["levels"]
    return [(level,) for level in levels] if family == "single" else list(itertools.permutations(levels, 2))


@torch.no_grad()
def phase_score(model, state):
    return torch.cat([model.inverse(part)[1].double() for part in state.split(256)])


def fit(family, levels, observed, batches, selection, seed):
    torch.manual_seed(seed)
    model = build_model(family, levels)
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["lr"])
    start = time.perf_counter()
    for step, indices in enumerate(batches):
        data = observed[indices]
        if step == 3 * len(batches) // 4:
            optimizer.param_groups[0]["lr"] *= 0.3
        objective = -model.inverse(data)[1].mean() / data.shape[-2]
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        optimizer.step()
    elapsed = time.perf_counter() - start
    score = float(phase_score(model, selection).mean() / selection.shape[-2])
    threshold = float(model.threshold_logit.detach().sigmoid()) if family == "dynamic" else None
    return model, {"family": family, "levels": list(levels), "train_only_selection_score": score, "fit_seconds": elapsed,
                   "parameter_count": sum(p.numel() for p in model.parameters()), "learned_threshold": threshold}


def generated_moment(teacher, samples, route):
    values = []
    for branch in teacher.branches:
        angle = torch.atan2(samples[..., 1], samples[..., 0])
        indices = branch.pair_indices(samples.shape[-2])
        relative = angle.index_select(-1, indices[:, 0]) - angle.index_select(-1, indices[:, 1])
        values.append((2 * relative - branch.angle).cos().mean(dim=-1))
    return float(torch.where(route, values[1], values[0]).mean())


@torch.no_grad()
def measure(teacher, family, levels, model, observed, base):
    tokens = observed.shape[-2]
    target_phase = teacher.phase_log_prob(observed).double()
    original_base = teacher.base_log_prob(observed).double()
    fitted_phase = phase_score(model, observed)
    excess = (target_phase - fitted_phase) / tokens
    target_route = teacher.route(observed)
    fixed_floors = {str(level): float(teacher.fixed_graph_gap(observed, level).mean() / tokens) for level in CONFIG["levels"]}
    projected, inverse_ld = model.inverse(observed[:32])
    roundtrip_y, forward_ld = model(projected)
    generated, ld = model(base[:32])
    roundtrip_x, il = model.inverse(generated)
    sampled = torch.cat([model(part)[0] for part in base.split(256)])
    if family == "dynamic":
        proposal = model.route(observed)
        level = torch.where(proposal, levels[1], levels[0])
        graph_accuracy = float((level == teacher.active_level(observed)).double().mean())
        route_accuracy = float((proposal == target_route).double().mean())
    elif family == "single":
        graph_accuracy = float((teacher.active_level(observed) == levels[0]).double().mean())
        route_accuracy = None
    else:
        graph_accuracy = route_accuracy = None
    return {
        "oracle_excess_nats_per_plane": float(excess.mean()), "excess_standard_error": float(excess.std() / math.sqrt(len(excess))),
        "full_nll_nats_per_plane": float(-(original_base + fitted_phase).mean() / tokens),
        "teacher_full_nll_nats_per_plane": float(-(original_base + target_phase).mean() / tokens),
        "gain_over_base_nats_per_plane": float(fitted_phase.mean() / tokens),
        "teacher_gain_nats_per_plane": float(target_phase.mean() / tokens),
        "analytic_uniform_phase_floor": float(teacher.product_gap(observed).mean() / tokens),
        "analytic_fixed_level_floors": fixed_floors,
        "analytic_best_fixed_level_floor": min(fixed_floors.values()),
        "negative_branch_fraction": float((~target_route).double().mean()),
        "near_boundary_fraction": float(((teacher.statistic(observed) - teacher.threshold).abs() < CONFIG["collar"]).double().mean()),
        "graph_accuracy": graph_accuracy, "threshold_route_accuracy": route_accuracy,
        "target_relative_second_moment": generated_moment(teacher, observed, target_route),
        "sampled_relative_second_moment": generated_moment(teacher, sampled, teacher.route(base)),
        "independent_inverse_forward_max": float((roundtrip_y - observed[:32]).abs().max()),
        "forward_inverse_max": float((roundtrip_x - base[:32]).abs().max()),
        "logdet_closure_max": max(float((inverse_ld + forward_ld).abs().max()), float((ld + il).abs().max())),
    }


def make_teacher(seed):
    source = torch.Generator(device="cpu").manual_seed(seed + 3971)
    order = torch.randperm(len(CONFIG["levels"]), generator=source).tolist()
    levels = tuple(CONFIG["levels"][index] for index in order[:2])
    draw = float(torch.rand((), generator=source))
    threshold = CONFIG["teacher_threshold_min"] + draw * (CONFIG["teacher_threshold_max"] - CONFIG["teacher_threshold_min"])
    angle = 2 * math.pi * float(torch.rand((), generator=source))
    angles = (angle, angle + math.pi * (0.32 + 0.36 * float(torch.rand((), generator=source))))
    return SwitchedTopologyTeacher(levels, threshold, angles)


def run_seed(seed, skip):
    teacher = make_teacher(seed)
    tokens = CONFIG["train_tokens"]
    observed = teacher.sample(CONFIG["train_examples"], tokens, seed + 4087)
    selection = teacher.sample(CONFIG["selection_examples"], tokens, seed + 5077)
    random = torch.Generator(device="cpu").manual_seed(seed + 6077)
    batches = torch.randint(len(observed), (CONFIG["steps"], CONFIG["batch"]), generator=random)
    heldout = {tokens: (teacher.sample(CONFIG["held_examples"], tokens, seed + 7013 + tokens),
                        teacher.sample_base(CONFIG["held_examples"], tokens, seed + 8231 + tokens))
               for tokens in (CONFIG["train_tokens"], CONFIG["transfer_tokens"])}
    for family in ("dynamic", "single", "double"):
        if family in skip:
            continue
        candidates = [fit(family, levels, observed, batches, selection, seed) for levels in candidate_levels(family)]
        model, entry = max(candidates, key=lambda pair: pair[1]["train_only_selection_score"])
        levels = entry["levels"]
        row = {**entry, "seed": seed, "teacher_levels": list(teacher.levels), "teacher_threshold": teacher.threshold,
               "teacher_angles": list(teacher.angles), "searched": [entry for _, entry in candidates],
               "total_search_seconds": sum(entry["fit_seconds"] for _, entry in candidates),
               "heldout": {str(n): measure(teacher, family, levels, model, *held) for n, held in heldout.items()}}
        yield row


def summarize(rows):
    summary = {}
    for family in ("dynamic", "single", "double"):
        selected = [row for row in rows if row["family"] == family]
        if selected:
            heldout = [row["heldout"][str(CONFIG["transfer_tokens"])] for row in selected]
            losses = [evaluation["oracle_excess_nats_per_plane"] for evaluation in heldout]
            summary[family] = {"runs": len(selected), "mean_transfer_gap": statistics.mean(losses),
                               "transfer_gap_seed_sd": statistics.stdev(losses) if len(losses) > 1 else None,
                               "mean_selected_fit_seconds": statistics.mean(row["fit_seconds"] for row in selected),
                               "mean_search_seconds": statistics.mean(row["total_search_seconds"] for row in selected)}
    return summary


def main():
    torch.set_num_threads(2)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    metadata = {"config": CONFIG, "torch": str(torch.__version__), "device": "cpu"}
    meta = OUTPUT / "config.json"
    if meta.exists():
        assert json.loads(meta.read_text(encoding="utf-8")) == metadata
    else:
        meta.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    runs = OUTPUT / "runs.jsonl"
    rows = [json.loads(line) for line in runs.read_text(encoding="utf-8").splitlines()] if runs.exists() else []
    completed = {row["seed"] for row in rows if sum(other["seed"] == row["seed"] for other in rows) == 3}
    with runs.open("a", encoding="utf-8", buffering=1) as log:
        for seed in CONFIG["seeds"]:
            if seed in completed:
                continue
            known = {row["family"] for row in rows if row["seed"] == seed}
            for row in run_seed(seed, known):
                rows.append(row)
                log.write(json.dumps(row, allow_nan=False) + "\n")
                diagnostic = row["heldout"][str(CONFIG["transfer_tokens"])]
                print(seed, row["family"], row["levels"], row["teacher_levels"],
                      f"gap {diagnostic['oracle_excess_nats_per_plane']:.6f}",
                      f"search {row['total_search_seconds']:.2f}s", flush=True)
    (OUTPUT / "summary.json").write_text(json.dumps(summarize(rows), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
