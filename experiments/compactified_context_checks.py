import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.func import functional_call, jacrev
from torch.nn.attention import SDPBackend, sdpa_kernel

from experiments.joint_angular_checks import full_jacobian
from src.candidates.compactified_context import CompactifiedContextTransport, compactified_context_displacement


DTYPE = torch.float64
OUTPUT = Path(__file__).parent / "results" / "compactified_context_checks.json"


def independent_reference(state, axis, scale, shift, direction, width):
    source_t = 1 - state.square().sum(dim=-1)
    if source_t <= 0:
        return state, state.new_zeros(())
    w = state / source_t
    along = w.dot(axis)
    across = w - along * axis
    strength = 1 / (1 + across.square().sum())
    c, b = scale * strength, shift * strength
    if direction == 1:
        forward_input = along
        mapped = along.sign() * ((along.abs() + width).square() + c * along.abs()).sqrt()
        mapped = mapped - along.sign() * width + b
    else:
        left = along - b
        polynomial = 2 * width + c
        root = (polynomial.square() + 4 * left.abs() * (left.abs() + 2 * width)).sqrt()
        forward_input = 2 * left * (left.abs() + 2 * width) / (polynomial + root)
        mapped = forward_input
    slope = (forward_input.abs() + width + c / 2) / (
        (forward_input.abs() + width).square() + c * forward_input.abs()
    ).sqrt()
    z = across + mapped * axis
    new_t = 2 / (1 + (1 + 4 * z.square().sum(dim=-1)).sqrt())
    chart = lambda t: ((state.numel() + 1) * t.log() - (2 - t).log())
    determinant = direction * slope.log() + chart(new_t) - chart(source_t)
    return z * new_t, determinant


def primitive_fp64(generator):
    axis = torch.tensor([.72, .24, -.1, .52], dtype=DTYPE)
    axis /= axis.norm()
    side = torch.tensor([0., .3, .7, .2], dtype=DTYPE)
    side = side - side.dot(axis) * axis
    side /= side.norm()
    base = torch.zeros_like(axis)
    width = .7
    fixtures = {
        "axis_origin": base,
        "scalar_origin_nonzero_transverse": .58 * side,
        "noncentral_interior": .57 * side + .31 * axis,
        "inverse_scaling": .13 * side + .62 * axis,
        "ball_edge": torch.eye(4, dtype=DTYPE)[0],
        "approaching_boundary": .999999999 * (.6 * side + .8 * axis),
        "inactive_outside_sphere": .98 * side + .42 * axis,
        "huge_inactive": 1e190 * axis,
    }
    results = {}
    for label, x in fixtures.items():
        scale = torch.tensor(.79 if label != "inverse_scaling" else -.79, dtype=DTYPE)
        shift = torch.tensor(.39, dtype=DTYPE)
        independent = torch.randn(x.shape, dtype=DTYPE, generator=generator)
        independent *= .92 / independent.norm()

        def transformed(state, direction=1):
            change, logdet = compactified_context_displacement(state, axis, scale, shift, direction, width=width)
            return state + change, logdet

        y, analytic = transformed(x)
        restored, backwards = transformed(y, -1)
        inverse, reverse_analytic = transformed(independent, -1)
        image, ld_image = transformed(inverse, 1)
        expected, ld_expected = independent_reference(x, axis, scale, shift, 1, width)
        reverse_expected, ld_reverse_expected = independent_reference(independent, axis, scale, shift, -1, width)
        j = jacrev(lambda v: transformed(v)[0])(x)
        invj = jacrev(lambda v: transformed(v, -1)[0])(y)
        ij = jacrev(lambda v: transformed(v, -1)[0])(independent)
        determinant = torch.linalg.slogdet(j).logabsdet
        inverse_determinant = torch.linalg.slogdet(ij).logabsdet
        record = {"both_composition_relative_error":
                      float(torch.maximum(((restored - x).abs() / (1 + x.abs())).max(), (image - independent).abs().max())),
                  "logdet_closure": float(torch.maximum((analytic + backwards).abs(),
                                                       (reverse_analytic + ld_image).abs())),
                  "independent_reference_state": float(torch.maximum((y - expected).abs().max(),
                                                                      (inverse - reverse_expected).abs().max())),
                  "independent_reference_logdet": float(torch.maximum((analytic - ld_expected).abs(),
                                                                       (reverse_analytic - ld_reverse_expected).abs())),
                  "autodiff_logdet": float(torch.maximum((determinant - analytic).abs(),
                                                          (inverse_determinant - reverse_analytic).abs())),
                  "inverse_jacobian_product": float((invj @ j - torch.eye(4, dtype=DTYPE)).abs().max())}
        assert max(record.values()) < 2e-12
        results[label] = record
    return results


def seams_and_fp32(generator):
    axis = torch.eye(4, dtype=DTYPE)[0]
    side = torch.eye(4, dtype=DTYPE)[1]
    parameters = (axis, torch.tensor(.8, dtype=DTYPE), torch.tensor(.38, dtype=DTYPE))
    metrics = {}
    for order, name in ((0, "axial"), (.56, "near_axis_cone"), (1, "perpendicular")):
        suite = []
        for epsilon in (1e-2, 1e-4, 1e-6, 1e-8):
            side_gain = 1 if order == 1 else order * epsilon
            ray = math.sqrt(1 - side_gain**2) * axis + side_gain * side
            point = (1 - epsilon) * ray
            move, _ = compactified_context_displacement(point, *parameters, 1)
            local = jacrev(lambda x: compactified_context_displacement(x, *parameters, 1)[0])(point)
            suite.append({"distance": epsilon, "absolute_residual": float(move.norm()),
                          "absolute_residual_over_distance_squared": float(move.norm() / epsilon**2),
                          "norm_of_residual_derivative": float(local.norm())})
        assert suite[-1]["norm_of_residual_derivative"] < 2e-6
        metrics[name] = suite
    normalized = torch.randn((4096, 4), dtype=torch.float32, generator=generator)
    normalized /= normalized.norm(dim=-1, keepdim=True)
    distances = torch.linspace(0, .9, len(normalized), dtype=torch.float32)
    distances[:512] = torch.logspace(-7, -3, 512, dtype=torch.float32)
    states = normalized * torch.where(distances >= .8, 1 + distances, 1 - distances)[..., None]
    axes = torch.randn(states.shape, dtype=states.dtype, generator=generator)
    axes /= axes.norm(dim=-1, keepdim=True)
    scale, shift = 1.6 * (torch.rand((2, len(states)), dtype=states.dtype, generator=generator) - .5)
    shift *= .5
    difference, forward = compactified_context_displacement(states, axes, scale, shift, 1)
    restored, inverse = compactified_context_displacement(states + difference, axes, scale, shift, -1)
    independent = states.roll(67, dims=0).flip(-1)
    preimage, inverse_independent = compactified_context_displacement(independent, axes, scale, shift, -1)
    replay, forward_independent = compactified_context_displacement(independent + preimage, axes, scale, shift, 1)
    report = {"forward_and_inverse_reconstruction": float(torch.maximum((difference + restored).abs().max(),
                                                                         (preimage + replay).abs().max())),
              "both_logdet_closures": float(torch.maximum((forward + inverse).abs().max(),
                                                           (inverse_independent + forward_independent).abs().max())),
              "closest_tested_boundary_distance": float(distances[:512].min())}
    assert torch.isfinite(restored).all() and torch.isfinite(inverse).all()
    assert max(report.values()) < 1e-4
    return metrics | {"float32": report}


def aligned_chart_audit(generator):
    result = {}
    for shift in (0, 1):
        model = CompactifiedContextTransport(8, bands=2, heads=2, width=4, shift=shift).double()
        with torch.no_grad():
            for parameter, scale in ((model.projection.weight, .85), (model.readout.weight, .72), (model.base_table, .35)):
                parameter.copy_(torch.randn(parameter.shape, dtype=DTYPE, generator=generator) * scale)
        state = .85 * torch.randn((5, 8), dtype=DTYPE, generator=generator)
        independent = torch.randn(state.shape, dtype=DTYPE, generator=generator)
        comparison = full_jacobian(model, state, independent)
        weights = dict(model.named_parameters())
        at = weights["readout.weight"].detach()
        variation = torch.randn(at.shape, dtype=DTYPE, generator=generator)

        def objective(raw):
            output, ld = functional_call(model, weights | {"readout.weight": raw}, (state,))
            return output.square().sum() + ld

        differential = torch.func.jvp(objective, (at,), (variation,))[1]
        eps = 2e-6
        numeric = (objective(at + eps * variation) - objective(at - eps * variation)) / (2 * eps)
        comparison["parameter_derivative_error"] = float(abs(differential - numeric).detach())
        assert comparison["parameter_derivative_error"] < 2e-8
        result[str(shift)] = comparison
    return result


def distributional_witness():
    axis = torch.eye(4, dtype=DTYPE)[0]
    scale = torch.zeros((), dtype=DTYPE)
    shift = torch.tensor(.82, dtype=DTYPE)
    nodes, legendre = np.polynomial.legendre.leggauss(192)
    radius = torch.from_numpy((1 + nodes) / 2)[:, None]
    radius_probability = torch.from_numpy(legendre / 2)[:, None] * 4 * radius.pow(3)
    grid = torch.arange(1, 257, dtype=DTYPE) * math.pi / 257
    orientation = grid.cos()[None, :]
    direction_probability = 2 * grid.sin().square()[None, :] / 257
    along = radius * orientation
    across = radius * (1 - orientation.square()).sqrt()
    empty = torch.zeros_like(along)
    base = torch.stack((along, across, empty, empty), dim=-1)
    forward, logdet = compactified_context_displacement(base, axis, scale, shift, 1)
    output = base + forward
    weight = radius_probability * direction_probability
    mean_radius_base = (weight * base.square().sum(dim=-1)).sum()
    mean_radius_target = (weight * output.square().sum(dim=-1)).sum()
    gain = -(weight * logdet).sum()
    assert abs(float(mean_radius_base) - 2/3) < 5e-14 and mean_radius_target > mean_radius_base
    assert gain > 0
    _, inverse_logdet = compactified_context_displacement(base, axis, scale, shift, -1)
    radial_ratio = (direction_probability * inverse_logdet.exp()).sum(dim=-1, keepdim=True)
    assert abs(float((radius_probability * radial_ratio).sum()) - 1) < 2e-12
    radial_kl = (radius_probability * radial_ratio * radial_ratio.log()).sum()
    medians = []
    for u in (-1., 0., 1.):
        w = torch.tensor([0., u, 0., 0.], dtype=DTYPE)
        x = w * 2 / (1 + (1 + 4 * w.square().sum()).sqrt())
        move, _ = compactified_context_displacement(x, axis, scale, shift, 1)
        y = x + move
        back = y / (1 - y.square().sum())
        medians.append(float(back[0]))
    assert abs(medians[0] - medians[-1]) < 1e-14 and abs(medians[1] - float(shift)) < 1e-14
    difference = float(mean_radius_target - mean_radius_base)
    assert radial_kl > 2 * difference**2
    return {"radial_quadrature_nodes": len(radius), "angular_quadrature_nodes": len(grid),
            "base_radial_second_moment": float(mean_radius_base),
            "target_radial_second_moment": float(mean_radius_target), "mean_radial_gap": difference,
            "radius_preserving_kl_lower_bound": 2 * difference**2,
            "best_same_radial_law_control_kl_quadrature": float(radial_kl),
            "target_kl_against_uniform_ball": float(gain),
            "conditional_axis_medians_at_transverse_minus1_zero_plus1": medians}


def unguarded_boundary_adversary():
    axis, perpendicular = torch.eye(4, dtype=DTYPE)[:2]

    def unguarded(point, dilation, offset):
        mass = 1 - point.square().sum()
        embedded = point / mass
        shifted = embedded + ((dilation - 1) * embedded.dot(axis) + offset) * axis
        return shifted * 2 / (1 + (1 + 4 * shifted.square().sum()).sqrt())

    records = []
    for distance in (1e-2, 1e-4, 1e-6, 1e-8):
        inward_axis = (1 - distance) * axis
        inward_other = (1 - distance) * perpendicular
        radial = torch.func.jvp(lambda v: unguarded(v, 1.65, 0), (inward_axis,), (axis,))[1]
        tangent = torch.func.jvp(lambda v: unguarded(v, 1., .42), (inward_other,), (perpendicular,))[1]
        records.append({"boundary_distance": distance, "dilation_inward_radial_derivative": float(radial.dot(axis)),
                        "translation_inward_normal_to_tangent_derivative": float(tangent.dot(axis))})
    assert abs(records[-1]["dilation_inward_radial_derivative"] - 1/1.65) < 2e-7
    assert abs(records[-1]["translation_inward_normal_to_tangent_derivative"] + .84) < 2e-7
    return {"exterior_identity_radial_derivative": 1.0, "exterior_identity_normal_to_tangent_derivative": 0.0,
            "interior_probe": records}


def main():
    torch.set_num_threads(1)
    generator = torch.Generator(device="cpu").manual_seed(594395)
    with sdpa_kernel(SDPBackend.MATH):
        report = {"primitive_fp64": primitive_fp64(generator), "seams_and_fp32": seams_and_fp32(generator),
                  "aligned": aligned_chart_audit(generator), "conditional_witness": distributional_witness(),
                  "unguarded_boundary_adversary": unguarded_boundary_adversary()}
    OUTPUT.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
