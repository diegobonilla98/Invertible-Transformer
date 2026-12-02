import hashlib
import json
import math
from copy import deepcopy
from pathlib import Path

import torch

from src.candidates.compact_pair_radial import CompactPairRadialTransport
from src.candidates.grouped_quadratic_fibre import quadratic_spline_displacement
from src.evaluators.mathematics import directional_check, jacobian


OUTPUT = Path(__file__).parent / "results" / "compact_pair_radial_checks.json"


def build(features, **configuration):
    model = CompactPairRadialTransport(features, **configuration).double()
    with torch.no_grad():
        model.project.weight.normal_(std=0.8)
        model.project.bias.normal_(std=0.25)
        model.readout.weight.normal_(std=0.9)
        model.base_table.normal_(std=0.8)
    return model


def cartesian(radii, angles):
    return torch.stack((radii * angles.cos(), radii * angles.sin()), dim=-2).flatten(-3, -2)


def uniform_state(pairs, features):
    radii = 0.42 + 2.35 * torch.rand(pairs, features, dtype=torch.float64)
    angles = 6.28 * torch.rand_like(radii)
    return cartesian(radii, angles)


def maximum_error(actual, reference):
    return float((actual - reference).detach().abs().max())


@torch.no_grad()
def audited_case(model, x, independent_y):
    y, ld = model(x)
    back, ild = model.inverse(y)
    independent_x, independent_ild = model.inverse(independent_y)
    independent_back, independent_ld = model(independent_x)
    jf = jacobian(model, x)
    ji = jacobian(model.inverse, y)
    other_ji = jacobian(model.inverse, independent_y)
    sign, full = torch.linalg.slogdet(jf)
    inverse_sign, inverse_full = torch.linalg.slogdet(ji)
    independent_sign, independent_full = torch.linalg.slogdet(other_ji)
    spectrum = torch.linalg.svdvals(jf)
    guard, active = model.pair_guards(x)
    mapped_guard, mapped_active = model.pair_guards(y)
    assert sign == inverse_sign == independent_sign == 1
    assert torch.equal(active, mapped_active)
    x_pairs = model._layout(x)[1]
    y_pairs = model._layout(y)[1]
    assert torch.equal(x_pairs.masked_select(~active.unsqueeze(-2)), y_pairs.masked_select(~active.unsqueeze(-2)))
    assert torch.equal(x_pairs.sign(), y_pairs.sign())
    report = {
        "forward_inverse_max": maximum_error(independent_back, independent_y),
        "inverse_forward_max": maximum_error(back, x),
        "forward_logdet_error": float((ld - full).abs()),
        "inverse_logdet_error": float((ild - inverse_full).abs()),
        "independent_inverse_logdet_error": float((independent_ild - independent_full).abs()),
        "logdet_closure": float((ld + ild).abs()),
        "independent_logdet_closure": float((independent_ld + independent_ild).abs()),
        "inverse_jacobian_product_max": maximum_error(ji @ jf, torch.eye(x.numel(), dtype=x.dtype)),
        "guard_error": maximum_error(guard, mapped_guard) if guard.numel() else 0,
    }
    assert max(report.values()) < 4e-12, report
    report.update(active=int(active.sum()), sigma_min=float(spectrum[-1]), sigma_max=float(spectrum[0]),
                  abs_logdet=float(ld.abs()))
    return report


def jacobian_cases():
    cases = {}
    ordinary = build(4, positional=True, shift=1)
    shifted = uniform_state(2, 4)
    x = torch.cat((shifted, torch.randn(1, 4, dtype=torch.float64))).roll(1, dims=-2)
    out = torch.cat((uniform_state(2, 4), torch.randn(1, 4, dtype=torch.float64))).roll(1, dims=-2)
    cases["odd_positioned"] = audited_case(ordinary, x, out)
    assert torch.equal(ordinary(x)[0][0], x[0])
    for symbol, direction, state in (("forward", 1, x), ("inverse", -1, out)):
        discrepancy = directional_check(ordinary, state, direction)
        assert max(discrepancy.values()) < 2e-6
        cases["odd_positioned"][symbol + "_gradients"] = discrepancy
    radii = torch.tensor([[0.0, 0.125, 0.25, 3.0, 4.0, 1.12], [0.19, 3.54, 2.45, 0.81, 0.0, 0.0]],
                         dtype=torch.float64)
    angles = torch.tensor([[0.0] * 6, [0.42, 0.38, 0.71, 0.86, 0.0, 0.0]], dtype=torch.float64)
    boundary = cartesian(radii, angles)
    boundary[2, -2], boundary[3, -2] = 1e200, -1e200
    boundary[2, -1], boundary[3, -1] = -1e-230, 1e-230
    pooled = build(6, mean_query=True, attention_kind="positive")
    cases["edges_zero_and_extremes"] = audited_case(pooled, boundary, boundary.flip(-2))
    one = build(1, heads=1, width=2, bins=3, readout_scale=2.0)
    cases["one_feature"] = audited_case(one, uniform_state(3, 1), uniform_state(3, 1))
    cases["singleton"] = audited_case(one, torch.zeros((1, 1), dtype=torch.float64),
                                     torch.ones((1, 1), dtype=torch.float64))
    identity = CompactPairRadialTransport(4).double()
    x = uniform_state(4, 4)
    for direction in (identity, identity.inverse):
        mapped, logdet = direction(x)
        assert torch.equal(mapped, x) and logdet == 0
    cases["identity_initialization"] = audited_case(identity, x, uniform_state(4, 4))
    return cases


def local_and_remote_ranks():
    report = {}
    for features in (1, 4, 12):
        model = CompactPairRadialTransport(features).double()
        with torch.no_grad():
            model.base_table.copy_(torch.tensor([1.2, 0.0, -1.2]).expand_as(model.base_table))
        radii = torch.full((1, features), 1.625, dtype=torch.float64)
        x = cartesian(radii, torch.full_like(radii, 0.6))
        block = jacobian(model, x)[:features, features:]
        singular = torch.linalg.svdvals(block)
        assert torch.linalg.matrix_rank(block) == features
        report[str(features)] = {"paired_token_rank": int(torch.linalg.matrix_rank(block)),
                                 "paired_token_minimum_singular": float(singular[-1])}
    for width in (1, 3):
        features = 3
        model = CompactPairRadialTransport(features, heads=1, width=width).double()
        with torch.no_grad():
            model.project.weight.zero_()
            model.project.bias.zero_()
            model.base_table.copy_(torch.tensor([0.3, 0.0, -0.3]).expand_as(model.base_table))
            for f in range(width):
                model.project.weight[2 * width + f, f] = 1.4
                model.readout.weight[3 * f, f] = 1.3
                model.readout.weight[3 * f + 2, f] = -1.3
        radii = torch.full((2, features), 1.625, dtype=torch.float64)
        x = cartesian(radii, torch.full_like(radii, math.pi / 2))
        ambient = jacobian(model, x)
        remote = ambient[:2 * features, 2 * features:]
        radial = torch.cat((torch.zeros(features, features), torch.eye(features))).to(x)
        rank = int(torch.linalg.matrix_rank(remote, atol=1e-12))
        assert rank == width and remote[features:, :].abs().max() > 0.005, (rank, remote)
        assert (remote @ radial).abs().max() < 1e-12
        report[f"remote_width_{width}"] = {"remote_pair_rank": rank,
                                          "singular_values": torch.linalg.svdvals(remote).tolist(),
                                          "radial_null_error": float((remote @ radial).abs().max())}
    return report


def taper_and_queries():
    model = build(3, heads=2, width=4, readout_scale=2.0, positional=True)
    x = uniform_state(3, 3)
    report = {}
    for label, radius in (("origin", 0.0), ("inside_origin_collar", 0.07), ("lower_taper", 0.19), ("plateau", 1.65),
                          ("upper_taper", 3.42), ("outside_upper_collar", 4.3)):
        states = [x.clone(), x.clone()]
        for state, theta in zip(states, (0.32, 0.81)):
            state[2, 0], state[3, 0] = radius * math.cos(theta), radius * math.sin(theta)
        y = model(states[0])[0]
        changed = model(states[1])[0]
        cross = jacobian(model, states[0])[:6, [6, 9]]
        magnitude = float(cross.norm())
        response = maximum_error(y[:2], changed[:2])
        report[label] = {"foreign_plane_max_change": response, "foreign_plane_jacobian_norm": magnitude}
        if label in ("origin", "inside_origin_collar", "outside_upper_collar"):
            assert response == magnitude == 0
        else:
            assert response > 1e-7 and magnitude > 1e-6
        if label != "plateau":
            assert torch.equal(y[2:4, 0], states[0][2:4, 0])
    same_weight_mean_query = deepcopy(model)
    same_weight_mean_query.mean_query = True
    response = maximum_error(model(x)[0], same_weight_mean_query(x)[0])
    assert response > 1e-6
    report["query_matters_same_weights"] = response
    return report


def precision_and_backend():
    original = build(12, shift=-3, positional=True, bins=8)
    x = torch.stack([uniform_state(8, 12) for _ in range(4)]).unflatten(0, (2, 2))
    independent_y = torch.stack([uniform_state(8, 12) for _ in range(4)]).unflatten(0, (2, 2))
    x = torch.cat((x, x[..., :1, :]), dim=-2)
    independent_y = torch.cat((independent_y, independent_y[..., :1, :]), dim=-2)
    report = {}
    with torch.no_grad():
        for dtype, tolerance in ((torch.float64, 4e-12), (torch.float32, 3e-6), (torch.float16, 5e-3),
                                 (torch.bfloat16, 4e-2)):
            model = deepcopy(original).to(dtype)
            sample, output = x.to(dtype), independent_y.to(dtype)
            y, ld = model(sample)
            back, ild = model.inverse(y)
            independent_input, _ = model.inverse(output)
            independent_back, _ = model(independent_input)
            record = {"inverse_forward_max": maximum_error(back, sample),
                      "forward_inverse_max": maximum_error(independent_back, output),
                      "logdet_closure_per_scalar": float((ld + ild).abs().max() / (x.shape[-2] * x.shape[-1]))}
            assert y.dtype == dtype and ld.dtype == (torch.float64 if dtype == torch.float64 else torch.float32)
            assert max(record.values()) < tolerance
            report[str(dtype)] = record
    builds = []

    def injected(values, logits, gate, bound, maximum, direction):
        assert gate.shape == (1,) and gate.dtype == values.dtype
        builds.append(direction)
        return quadratic_spline_displacement(values, logits, gate, bound, maximum, direction)

    injected_model = deepcopy(original)
    injected_model.spline_builder = injected
    for reference, alternative in ((original, injected_model), (original.inverse, injected_model.inverse)):
        assert all(torch.equal(a, b) for a, b in zip(reference(x), alternative(x)))
    assert builds == [1, -1]
    report["reversible_builder_injection"] = builds
    return report


def main():
    torch.manual_seed(20261202)
    torch.set_num_threads(2)
    source = Path(__file__).parents[1] / "src" / "candidates" / "compact_pair_radial.py"
    audit = {"torch": torch.__version__, "device": "cpu", "threads": 2, "seed": 20261202,
             "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "jacobians": jacobian_cases(),
             "ranks": local_and_remote_ranks(), "remote_interventions": taper_and_queries(),
             "precision": precision_and_backend()}
    OUTPUT.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
