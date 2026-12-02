import json
import math
import statistics
import time
from pathlib import Path

import torch
from torch import nn

from experiments.stage_e_relative import fit
from experiments.summarize import describe, group_rows
from src.architectures.hybrid import Composition
from src.candidates.edge import EdgeAttention
from src.evaluators.mathematics import examine, jacobian
from src.evaluators.phase_teacher import _stable_coordinates
from src.evaluators.synthetic import gaussian_log_density


DEVICE = "cpu"
STAGES = (0, 1, 2, "highest")
TEACHER_GAINS = (0.8, 1.1, 0.95, 1.35)
MODELS = ["exact_oracle", "butterfly", "butterfly_reordered", "adjacent", "sorted"]
CONFIG = {
    "tokens": 16, "features": 6, "train_size": 4096, "test_size": 1024,
    "batch_size": 96, "steps": 240, "learning_rate": 0.006, "seeds": [113, 227, 349],
    "teacher_stages": list(STAGES), "teacher_gains": list(TEACHER_GAINS),
    "route_cutoff": 0.25, "controller_width": 8, "timing_warmup": 3, "timing_repeats": 12,
    "models": MODELS,
}
OUTPUT = Path(__file__).parent / "results" / "stage_e_butterfly_density_v1"


def teacher_order(tokens, stage, device):
    pairs = tokens // 2
    if stage == "highest":
        order = [token for i in range(pairs) for token in (i + (tokens + 1) // 2, i)]
        if tokens % 2:
            order.append(pairs)
    else:
        stride = 1 << stage
        order = []
        remainder = []
        for token in range(tokens):
            partner = token ^ stride
            if partner >= tokens:
                remainder.append(token)
            elif token < partner:
                order.extend((token, partner))
        order.extend(remainder)
    return torch.tensor(order, dtype=torch.long, device=device)


def teacher_step(x, stage, gain):
    tokens = x.shape[-2]
    if tokens == 1:
        return x, x.new_zeros(x.shape[:-2])
    order = teacher_order(tokens, stage, x.device)
    paired = 2 * (tokens // 2)
    complex_x = torch.view_as_complex(x.unflatten(-1, (-1, 2)).contiguous())
    ordered = complex_x.index_select(-2, order)
    z, w = ordered[..., :paired:2, :], ordered[..., 1:paired:2, :]
    v, _, _, s_inverse_square = _stable_coordinates(torch.view_as_real(w))
    _, h, _, r_inverse_square = _stable_coordinates(torch.view_as_real(z))
    relative = torch.view_as_complex(h.contiguous()).conj() * torch.view_as_complex(v.contiguous())
    offset = gain * relative
    r_inverse = r_inverse_square.sqrt()
    s_inverse = s_inverse_square.sqrt()
    proportion = r_inverse / (r_inverse + s_inverse)
    angle = (1 + offset).angle()
    target_angle = 2 * proportion * angle
    source_angle = -2 * (1 - proportion) * angle
    target_rotation = torch.polar(torch.ones_like(target_angle), target_angle)
    source_rotation = torch.polar(torch.ones_like(source_angle), source_angle)
    updated = torch.stack((z * target_rotation, w * source_rotation), dim=-2).flatten(-3, -2)
    output = torch.cat((updated, ordered[..., paired:, :]), dim=-2).index_select(-2, order.argsort())
    logdet = torch.log1p(-offset.abs().square()) - 2 * (1 + offset).abs().log()
    return torch.view_as_real(output).flatten(-2), logdet.sum(dim=(-2, -1))


class ExactButterflyTeacher(nn.Module):
    @staticmethod
    def apply_steps(x, stages):
        logdet = x.new_zeros(x.shape[:-2])
        for stage, gain in stages:
            x, increment = teacher_step(x, stage, gain)
            logdet = logdet + increment
        return x, logdet

    def inverse(self, z):
        return self.apply_steps(z, zip(STAGES, TEACHER_GAINS))

    def forward(self, x):
        return self.apply_steps(x, zip(reversed(STAGES), (-gain for gain in reversed(TEACHER_GAINS))))


def make_model(name):
    if name == "exact_oracle":
        return ExactButterflyTeacher()
    if name == "butterfly":
        topology = STAGES
    elif name == "butterfly_reordered":
        topology = ("highest", 0, 1, 2)
    elif name in ("adjacent", "sorted"):
        topology = (name,) * len(STAGES)
    else:
        raise ValueError(f"unknown architecture: {name}")
    layers = []
    for level, stage in reversed(tuple(enumerate(topology))):
        layer = EdgeAttention(
            CONFIG["features"], heads=1, width=CONFIG["controller_width"], kernel="linear",
            relative=True, balanced=True, topology={"highest": "bipartite"}.get(stage, stage)
            if isinstance(stage, str) else "butterfly",
            butterfly_level=stage if isinstance(stage, int) else 0,
            shift=level % 2 if name == "adjacent" else 0,
            positional=False, limit=1.95, route_cutoff=CONFIG["route_cutoff"],
        )
        if name == "sorted":
            keys = layer.routing_weights.new_tensor(
                [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [0.71, -0.52, 0.46]]
            )
            with torch.no_grad():
                layer.routing_weights.copy_(keys[level] / keys[level].norm())
            layer.routing_weights.requires_grad_(False)
        layers.append(layer)
    return Composition(layers)


def create_samples(size, tokens, seed):
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    base = torch.randn(size, tokens, CONFIG["features"], device=DEVICE, generator=generator)
    x, logdet = ExactButterflyTeacher().inverse(base)
    return x, gaussian_log_density(base) - logdet


def alignment(x):
    tokens = x.shape[-2]
    order = teacher_order(tokens, "highest", x.device)
    paired = 2 * (tokens // 2)
    states = x.index_select(-2, order).unflatten(-1, (-1, 2))
    left, right = states[..., :paired:2, :, :], states[..., 1:paired:2, :, :]
    denominator = (left.norm(dim=-1) * right.norm(dim=-1)).clamp_min(1e-10)
    return ((left * right).sum(dim=-1) / denominator).mean()


def log_density(model, x):
    z, logdet = model(x)
    return gaussian_log_density(z) + logdet


def backward_timing(model, x):
    if not any(parameter.requires_grad for parameter in model.parameters()):
        return {}
    x = x[:CONFIG["batch_size"]]
    times = []
    for step in range(CONFIG["timing_warmup"] + CONFIG["timing_repeats"]):
        model.zero_grad(set_to_none=True)
        started = time.perf_counter()
        (-log_density(model, x).mean() / x[0].numel()).backward()
        if step >= CONFIG["timing_warmup"]:
            times.append(time.perf_counter() - started)
    median = statistics.median(times)
    return {"batch": len(x), "median_forward_backward_seconds": median, "samples_seconds": times}


@torch.no_grad()
def phase_audit(model, sample):
    model = model.double()
    x = sample.double()
    y = model.inverse(x)[0]
    derivative = jacobian(model.inverse, x)
    count, width = x.shape
    blocks = derivative.reshape(count, width, count, width)[:, :2, :, :2]
    tangents_in = torch.stack((-x[:, 1], x[:, 0]), dim=-1)
    tangents_out = torch.stack((-y[:, 1], y[:, 0]), dim=-1)
    angular = torch.einsum("ia,iajb,jb->ij", tangents_out, blocks, tangents_in)
    angular = angular / tangents_out.square().sum(-1, keepdim=True).clamp_min(1e-20)
    rows = torch.arange(count)
    antipodal = angular[rows, (rows + count // 2) % count].abs()
    singular = torch.linalg.svdvals(derivative)
    return {"condition": (singular[0] / singular[-1]).item(),
            "phase_support_fraction": (angular.abs() > 1e-10).double().mean().item(),
            "antipodal_support_fraction": (antipodal > 1e-10).double().mean().item(),
            "mean_antipodal_phase_derivative": antipodal.mean().item()}


@torch.no_grad()
def exchangeability_bound(x):
    count = x.shape[-2]
    order = torch.randperm(count, generator=torch.Generator().manual_seed(80728))
    undo = order.argsort()
    likelihood = []
    teacher = ExactButterflyTeacher()
    for shift in range(count):
        permuted = x.index_select(-2, order[(undo + shift) % count])
        likelihood.append(log_density(teacher, permuted))
    scores = torch.stack(likelihood)
    lower_bound = (scores[0] - (scores.logsumexp(0) - math.log(count))) / x[0].numel()
    return {"mean_kl_lower_bound_nats_per_coordinate": lower_bound.mean().item(),
            "monte_carlo_standard_error": (lower_bound.std() / math.sqrt(len(lower_bound))).item(),
            "subgroup_size": count,
            "gaussian_excess_nats_per_coordinate":
                ((scores[0] - gaussian_log_density(x)) / x[0].numel()).mean().item()}


@torch.no_grad()
def adjacent_information_bound(x):
    count = x.shape[-2]
    half = count // 2
    ancestors = [1 << token for token in range(count)]
    for level in range(len(STAGES)):
        order = [(token + level % 2) % count for token in range(count)]
        for left, right in zip(order[::2], order[1::2]):
            ancestors[left] = ancestors[right] = ancestors[left] | ancestors[right]
    assert all(not ancestors[token] & ancestors[token + half] for token in range(half))
    squared = x.unflatten(-1, (-1, 2)).square().sum(-1)
    radius_left, radius_right = squared[..., half:, :], squared[..., :half, :]
    shape_sq = TEACHER_GAINS[-1]**2 * radius_left / (1 + radius_left).square() * radius_right / (1 + radius_right)
    information = -torch.log1p(-shape_sq).sum(-1)
    lower_bound = information.max(-1).values / x[0].numel()
    return {"mean_kl_lower_bound_nats_per_coordinate": lower_bound.mean().item(),
            "monte_carlo_standard_error": (lower_bound.std() / math.sqrt(len(lower_bound))).item(),
            "maximum_antecedent_size": max(ancestor.bit_count() for ancestor in ancestors)}


@torch.no_grad()
def preflight():
    torch.manual_seed(1938)
    teacher = ExactButterflyTeacher()
    model = make_model("butterfly").double()
    for layer, gain in zip(model.layers, reversed(TEACHER_GAINS)):
        layer.output.weight.zero_()
        layer.output.bias.zero_()
        layer.output.bias[::2] = -gain / math.sqrt(layer.limit**2 - gain**2)
    evidence = []
    fields = ("inverse_forward_relative", "forward_inverse_independent_relative",
              "forward_logdet_error", "inverse_logdet_error", "inverse_jacobian_product_error")
    for count in (5, 16, 32):
        x = torch.randn(count, 2, dtype=torch.float64)
        x[0, :2] = 0
        audit = examine(teacher, x, torch.randn_like(x))
        assert max(audit[field] for field in fields) < 1e-11
        aligned = phase_audit(teacher, torch.tensor([[1., 0.]] * count, dtype=torch.float64))
        wide = x.repeat(1, CONFIG["features"] // x.shape[-1])
        target_x, target_ld = teacher(wide)
        fitted_x, fitted_ld = model(wide)
        map_disagreement = (target_x - fitted_x).abs().max().item()
        logdet_disagreement = (target_ld - fitted_ld).abs().item()
        assert max(map_disagreement, logdet_disagreement) < 1e-11
        if count in (16, 32):
            assert aligned["antipodal_support_fraction"] == 1
            assert aligned["phase_support_fraction"] == (1 if count == 16 else 0.5)
        evidence.append({"tokens": count, "aligned_angular_audit": aligned,
                         "known_model_map_disagreement": map_disagreement,
                         "known_model_logdet_disagreement": logdet_disagreement,
                         **{field: audit[field] for field in fields}})
    return evidence


def summarize(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len({(row["model"], row["seed"]) for row in rows}) == len(rows) == len(CONFIG["seeds"]) * len(MODELS)
    summary = group_rows(rows, ["model"], None)
    for item in summary:
        records = [row for row in rows if row["model"] == item["model"]]
        item["phase_audit"] = {
            metric: describe([row["phase_audit"][metric] for row in records])
            for metric in records[0]["phase_audit"]
        }
        if "median_forward_backward_seconds" in records[0]["backward_timing"]:
            item["median_forward_backward_seconds"] = describe([
                row["backward_timing"]["median_forward_backward_seconds"] for row in records
            ])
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
    path = OUTPUT / "runs.jsonl"
    existing = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    completed = {(row["model"], row["seed"]) for row in existing}
    checks = preflight()
    bounds = []
    adjacent_bounds = []
    with path.open("a", encoding="utf-8", buffering=1) as log:
        for seed in CONFIG["seeds"]:
            n = CONFIG["tokens"]
            training = create_samples(CONFIG["train_size"], n, seed + 10000)
            test = create_samples(CONFIG["test_size"], n, seed + 20000)
            longer = create_samples(CONFIG["test_size"], 2 * n, seed + 30000)
            bounds.append({"seed": seed, "test": exchangeability_bound(test[0]),
                           "double_length": exchangeability_bound(longer[0])})
            adjacent_bounds.append({"seed": seed, "test": adjacent_information_bound(test[0]),
                                    "double_length": adjacent_information_bound(longer[0])})
            for name in MODELS:
                if (name, seed) in completed:
                    continue
                built = []

                def factory(label):
                    model = make_model(label)
                    built.append(model)
                    return model

                result = fit(name, seed, training, test, longer, DEVICE, model_factory=factory,
                             sequence_alignment=alignment, settings=CONFIG)
                trained = built.pop()
                result["backward_timing"] = backward_timing(trained, test[0])
                with torch.no_grad():
                    reference_latent = ExactButterflyTeacher()(test[0][0].double())[0]
                result["phase_audit"] = phase_audit(trained, reference_latent)
                log.write(json.dumps(result, allow_nan=False) + "\n")
                gap = result["test"]["excess_nats_per_coordinate"]
                doubled = result["double_length"]["excess_nats_per_coordinate"]
                print(f"{name} {seed} nats {gap:.6f}/{doubled:.6f}"
                      f" phase support {result['phase_audit']['phase_support_fraction']:.3f}", flush=True)
    (OUTPUT / "teacher_audit.json").write_text(
        json.dumps({"full_teachers": checks, "exchangeability_bound": bounds,
                    "adjacent_information_bound": adjacent_bounds}, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    summarize(path)


if __name__ == "__main__":
    main()
