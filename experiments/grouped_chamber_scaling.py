import hashlib
import json
import math
from pathlib import Path

import torch
from torch import nn

from src.candidates.grouped_chamber import GroupedChamberTransport


OUTPUT = Path(__file__).parent / "results" / "grouped_chamber_scaling.json"
CONFIG = {"seed": 20261202, "threads": 2, "lengths": (4, 16, 64, 256, 1024), "depths": (1, 4, 12),
          "spectral_lengths": (4, 16), "spectral_fixture_indices": (0, 3, 7), "features": 4, "batch": 8, "fixed_group": 4, "heads": 2,
          "head_width": 4, "inner": 0.85, "outer": 4.0, "chart_noise": 0.22, "context_limit": 0.55,
          "local_limit": 0.35, "moved_threshold": 1e-3}


def build_layers(group_size):
    generator = torch.Generator().manual_seed(CONFIG["seed"])
    layers = nn.ModuleList()
    for level in range(max(CONFIG["depths"])):
        layer = GroupedChamberTransport(
            CONFIG["features"], group_size=group_size, shift=(level % 2) * (CONFIG["fixed_group"] // 2),
            heads=CONFIG["heads"], width=CONFIG["head_width"], inner=CONFIG["inner"], outer=CONFIG["outer"],
            learned_projection=True, initial_angle=1.2 + 0.2 * math.cos(level),
            context_limit=CONFIG["context_limit"], local_limit=CONFIG["local_limit"]
        ).double()
        with torch.no_grad():
            tangent = torch.randn(layer.probe.shape, dtype=torch.float64, generator=generator)
            layer.probe.copy_(0.16 * tangent / tangent.norm())
            layer.project.weight.normal_(std=0.7, generator=generator)
            layer.project.bias.normal_(std=0.25, generator=generator)
            layer.readout.weight.normal_(std=0.65, generator=generator)
            layer.local_weights.normal_(std=0.4, generator=generator)
        layers.append(layer)
    return layers


def sample(tokens, seed, chart_centered):
    generator = torch.Generator().manual_seed(seed)
    shape = (CONFIG["batch"], tokens, CONFIG["features"])
    draws = torch.randn(shape, dtype=torch.float64, generator=generator)
    if not chart_centered:
        return draws
    latent = CONFIG["chart_noise"] * draws
    positive = torch.rand(shape[:2], generator=generator) > 0.5
    first = torch.logaddexp(latent[..., 0], latent.new_zeros(()))
    first = torch.where(positive, first, -first)
    return torch.cat((first[..., None], latent[..., 1:]), dim=-1)


def transform(layers, depth, state, direction):
    logdet = state.new_zeros(state.shape[:-2])
    indices = range(depth) if direction == 1 else range(depth - 1, -1, -1)
    for index in indices:
        layer = layers[index]
        state, increment = layer(state) if direction == 1 else layer.inverse(state)
        logdet = logdet + increment
    return state, logdet


def relative_error(expected, obtained):
    difference = (obtained.double() - expected.double()).norm(dim=(-2, -1))
    return float((difference / expected.double().norm(dim=(-2, -1))).max())


def token_collars(layer, state):
    grouped, _, valid = layer._groups(state)
    _, _, _, collar = layer._chart(grouped, valid)
    token_gate = collar[..., None].expand(*grouped.shape[:-1]).flatten(-2)[..., :state.shape[-2]]
    if layer.shift:
        token_gate = token_gate.roll(layer.shift, dims=-1)
    return token_gate, collar


@torch.no_grad()
def activity(layers, inputs):
    records = []
    cumulative = {}
    current = inputs
    for level, layer in enumerate(layers, start=1):
        _, active = layer.routing(current)
        _, collar = token_collars(layer, current)
        y, logdet = layer(current)
        token_change = (y - current).norm(dim=-1) / current.norm(dim=-1).clamp_min(1e-12)
        records.append({"depth": level, "shift": layer.shift, "active_token_fraction": float(active.double().mean()),
                        "positive_group_collar_fraction": float((collar > 0).double().mean()),
                        "mean_group_collar": float(collar.mean()),
                        "moved_token_fraction": float((token_change > CONFIG["moved_threshold"]).double().mean()),
                        "mean_relative_token_movement": float(token_change.mean()),
                        "maximum_layer_logdet": float(logdet.abs().max())})
        if level in CONFIG["depths"]:
            singular = torch.linalg.svdvals(y)
            rank = (singular > 1e-10 * singular[..., :1]).sum(dim=-1)
            cumulative[str(level)] = {"minimum_feature_rank": int(rank.min()),
                                      "minimum_feature_singular_ratio": float((singular[..., -1] / singular[..., 0]).min()),
                                      "stack_relative_state_movement_max": relative_error(inputs, y),
                                      "mean_active_token_fraction": sum(row["active_token_fraction"] for row in records) / level,
                                      "mean_moved_token_fraction": sum(row["moved_token_fraction"] for row in records) / level}
        current = y
    return {"layers": records, "prefixes": cumulative}


@torch.no_grad()
def precision(layers, x, independent_y):
    tests = []
    for dtype in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
        original, output = x.to(dtype), independent_y.to(dtype)
        for depth in CONFIG["depths"]:
            mapped, fwd = transform(layers, depth, original, 1)
            recovered, inv = transform(layers, depth, mapped, -1)
            inverted, inv_independent = transform(layers, depth, output, -1)
            recoded, fwd_independent = transform(layers, depth, inverted, 1)
            errors = {"forward_inverse_max_relative": relative_error(original, recovered),
                      "inverse_forward_independent_max_relative": relative_error(output, recoded),
                      "logdet_forward_inverse_max_abs": float((fwd + inv).abs().max()),
                      "logdet_inverse_forward_independent_max_abs": float((inv_independent + fwd_independent).abs().max())}
            assert all(math.isfinite(value) for value in errors.values())
            closures = max(errors["logdet_forward_inverse_max_abs"], errors["logdet_inverse_forward_independent_max_abs"])
            tests.append({"dtype": str(dtype), "depth": depth, **errors,
                          "max_logdet_closure_per_token": closures / x.shape[-2],
                          "forward_movement_max_relative": relative_error(original, mapped)})
    return tests


def donor_block(layer, state):
    with torch.no_grad():
        partner, active = layer.routing(state)
        token_gate, _ = token_collars(layer, state)
        if not active.any():
            return {"active_witness_available": False}
        scores = torch.where(active, token_gate, -1)
        tokens = state.shape[-2]
        sample_id, receiver = divmod(int(scores.argmax()), tokens)
        donor = int(partner[sample_id, receiver])
        selected = state[sample_id]

    def receiver_at(value):
        modified = torch.cat((selected[:donor], value[None, :], selected[donor + 1:]), dim=0)
        return layer(modified)[0][receiver]

    cross = torch.autograd.functional.jacobian(receiver_at, selected[donor], vectorize=True)
    spectrum = torch.linalg.svdvals(cross)
    return {"active_witness_available": True, "sample": sample_id, "receiver": receiver, "donor": donor,
            "receiver_collar": float(token_gate[sample_id, receiver]),
            "cross_token_rank": int(torch.linalg.matrix_rank(cross, atol=1e-10)),
            "cross_token_sigma_max": float(spectrum[0]), "cross_token_sigma_min": float(spectrum[-1])}


def spectral(layers, inputs):
    results = {}
    for depth in CONFIG["depths"]:
        fixtures = []
        for fixture_index in CONFIG["spectral_fixture_indices"]:
            fixture = inputs[fixture_index]
            y, reported_logdet = transform(layers, depth, fixture, 1)
            jf = torch.autograd.functional.jacobian(lambda x: transform(layers, depth, x, 1)[0], fixture, vectorize=True)
            ji = torch.autograd.functional.jacobian(lambda x: transform(layers, depth, x, -1)[0], y.detach(), vectorize=True)
            jf = jf.reshape(fixture.numel(), fixture.numel())
            ji = ji.reshape(fixture.numel(), fixture.numel())
            identity = torch.eye(fixture.numel(), dtype=fixture.dtype)
            singular = torch.linalg.svdvals(jf)
            sign, full_logdet = torch.linalg.slogdet(jf)
            assert singular[-1] > 0 and sign == 1
            fixtures.append({"fixture_index": fixture_index, "dimension": fixture.numel(), "sigma_max": float(singular[0]),
                             "sigma_min": float(singular[-1]), "condition": float(singular[0] / singular[-1]),
                             "max_jacobian_inverse_product_error": float((ji @ jf - identity).abs().max()),
                             "logdet_error": float((full_logdet - reported_logdet).abs().detach())})
        results[str(depth)] = {**fixtures[0], "additional_fixtures": fixtures[1:],
                               "maximum_sampled_condition": max(row["condition"] for row in fixtures)}
    return results


def route_difference(layer, expected, actual):
    oracle_partner, oracle_active = layer.routing(expected)
    actual_partner, actual_active = layer.routing(actual)
    active_together = oracle_active & actual_active
    return {"common_active_token_count": int(active_together.sum()),
            "partner_mismatches_among_common_active": int((active_together & (oracle_partner != actual_partner)).sum()),
            "activity_flag_mismatches": int((oracle_active != actual_active).sum())}


@torch.no_grad()
def bf16_routing_diagnostics(layers, inputs):
    forward_states = [inputs.to(torch.bfloat16)]
    forward_routes = []
    for level, layer in enumerate(layers):
        previous = forward_states[-1]
        current = layer(previous)[0]
        forward_routes.append({"depth": level + 1, **route_difference(layer, previous, current)})
        forward_states.append(current)
    reversed_state = forward_states[-1]
    backward = []
    for level in range(len(layers) - 1, -1, -1):
        layer = layers[level]
        expected = forward_states[level]
        route = route_difference(layer, expected, reversed_state)
        reversed_state = layer.inverse(reversed_state)[0]
        backward.append({"depth": level + 1, **route,
                         "relative_reconstruction_after_inverse_step": relative_error(expected, reversed_state)})
    return {"local_forward_route_comparisons": forward_routes, "inverse_trajectory_route_comparisons": backward}


def projection_summary(layers):
    basis = torch.eye(CONFIG["features"], dtype=torch.float64)
    axes = torch.stack([layer._coordinate_chart(basis, 1)[:, 0] for layer in layers]).detach()
    cosine = (axes[:-1] * axes[1:]).sum(-1).clamp(-1, 1)
    return {"projection_vectors": axes.tolist(), "adjacent_angle_degrees": torch.rad2deg(cosine.acos()).tolist()}


def check_same_weights(grouped, global_layers):
    for lhs, rhs in zip(grouped, global_layers):
        for key, tensor in lhs.state_dict().items():
            assert torch.equal(tensor, rhs.state_dict()[key]), key


def main():
    torch.manual_seed(CONFIG["seed"])
    torch.set_num_threads(CONFIG["threads"])
    torch.set_num_interop_threads(CONFIG["threads"])
    source = Path(__file__).resolve().parents[1] / "src" / "candidates" / "grouped_chamber.py"
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    grouped = build_layers(CONFIG["fixed_group"])
    outputs = {}
    for tokens in CONFIG["lengths"]:
        global_layers = build_layers(tokens)
        check_same_weights(grouped, global_layers)
        chart_inputs = sample(tokens, CONFIG["seed"] + tokens, True)
        independent_output = sample(tokens, CONFIG["seed"] + tokens + 50000, True)
        ambient_inputs = sample(tokens, CONFIG["seed"] + tokens + 100000, False)
        records = {}
        for mode, layers in (("global", global_layers), ("grouped", grouped)):
            records[mode] = {"chart_centered_activity": activity(layers, chart_inputs),
                             "ambient_gaussian_activity": activity(layers, ambient_inputs),
                             "chart_centered_two_directional_precision": precision(layers, chart_inputs, independent_output),
                             "active_cross_token_witness_at_first_layer": donor_block(layers[0], chart_inputs)}
            if mode == "grouped":
                records[mode]["bf16_routing_diagnostics"] = bf16_routing_diagnostics(layers, chart_inputs)
            if tokens in CONFIG["spectral_lengths"]:
                records[mode]["sampled_ambient_spectral_condition"] = spectral(layers, chart_inputs)
            summary = records[mode]["chart_centered_activity"]["prefixes"]["12"]
            print(tokens, mode, f"active {summary['mean_active_token_fraction']:.4f}",
                  f"moved {summary['mean_moved_token_fraction']:.4f}", f"rank {summary['minimum_feature_rank']}", flush=True)
        outputs[str(tokens)] = records
    assert source_hash == hashlib.sha256(source.read_bytes()).hexdigest()
    report = {"configuration": CONFIG, "torch": torch.__version__, "source_sha256": source_hash,
              "controls": {"attention_kind": "positive", "grouping_only_parameter_difference": True,
                           "precision_inputs": "independent chart-centered batches in both directions",
                           "spectral_sampling": "exact full Jacobian SVD at chart-centered fixture indices 0, 3 and 7 per reported length and depth"},
              "learned_projection_configuration": projection_summary(grouped), "results": outputs}
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
