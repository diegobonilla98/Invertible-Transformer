import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.special import roots_legendre
from torch import nn
from torch.func import jacfwd, jacrev

from experiments.joint_angular_checks import full_jacobian
from src.candidates.signed_polar_context import SignedPolarConditionalTransport, signed_polar_map


DTYPE = torch.float64
OUTPUT = Path(__file__).parent / "results" / "signed_polar_context_checks.json"


def independent_reference(state, angular, radial, bias, sign, angular_order, radial_order):
    vector = torch.complex(*state.unbind())
    beta = torch.complex(*angular.unbind())
    delta = torch.complex(*radial.unbind())

    def angular_map(v):
        radius = abs(v)
        if radius == 0:
            return v, state.new_zeros(())
        unit = v / radius
        parameter = sign * beta * (radius / torch.hypot(radius, radius.new_ones(()))).pow(angular_order)
        parameter /= torch.hypot(radius, radius.new_ones(()))
        product = parameter.conj() * unit.pow(angular_order)
        angle = -(2 / angular_order) * (1 + product).angle()
        determinant = (1 - abs(parameter).square()).log() - (1 + product).abs().square().log()
        return v * torch.exp(1j * angle), determinant

    def radial_map(v):
        radius = abs(v)
        if radius == 0:
            return v, state.new_zeros(())
        unit = v / radius
        shift = sign * (bias + (delta.conj() * unit.pow(radial_order)).real)
        power = radius.pow(radial_order)
        h = power - power.reciprocal() + shift
        root = torch.hypot(h, h.new_tensor(2))
        new_power = (h + root) / 2 if h >= 0 else 2 / (root - h)
        ratio = (new_power / power).pow(1 / radial_order)
        jacobian = ((1 + 2 / radial_order) * (new_power / power).log()
                    + (1 + power.square()).log() - (1 + new_power.square()).log())
        return v * ratio, jacobian

    first, second = (angular_map, radial_map) if sign == 1 else (radial_map, angular_map)
    state_after, ld = first(vector)
    result, other = second(state_after)
    return torch.stack((result.real, result.imag)), ld + other


def primitive_fp64():
    cases = {
        "origin": torch.zeros(2, dtype=DTYPE),
        "small": torch.tensor([1e-14, -2e-14], dtype=DTYPE),
        "axis_radius_one": torch.tensor([1., 0.], dtype=DTYPE),
        "diagonal_radius_one": torch.tensor([.6, .8], dtype=DTYPE),
        "interior": torch.tensor([.43, -.51], dtype=DTYPE),
        "left_receiver": torch.tensor([-1., .17], dtype=DTYPE),
        "tail": torch.tensor([18., -17.], dtype=DTYPE),
    }
    angular = torch.tensor([.67, -.24], dtype=DTYPE)
    radial = torch.tensor([.31, .23], dtype=DTYPE)
    bias = torch.tensor(.42, dtype=DTYPE)
    outcomes = {}
    for angular_order, radial_order in ((1, 2), (2, 2), (4, 4)):
        routine = lambda x, sign=1: signed_polar_map(x, angular, radial, bias, sign,
                                                      angular_order=angular_order, radial_order=radial_order)
        reports = {}
        for label, point in cases.items():
            independent = .91 * point.flip(0) + point.new_tensor([.22, -.18])
            output, ld = routine(point)
            reverse, ld_reverse = routine(output, -1)
            inverse, ld_inverse = routine(independent, -1)
            replay, ld_replay = routine(inverse)
            expected, ld_expected = independent_reference(point, angular, radial, bias, 1, angular_order, radial_order)
            expected_inverse, expected_revlog = independent_reference(independent, angular, radial, bias, -1,
                                                                         angular_order, radial_order)
            jacobian = jacrev(lambda v: routine(v)[0])(point)
            reverse_jac = jacrev(lambda v: routine(v, -1)[0])(output)
            inverse_jac = jacrev(lambda v: routine(v, -1)[0])(independent)
            sign, exact_ld = torch.linalg.slogdet(jacobian)
            inverse_sign, exact_invld = torch.linalg.slogdet(inverse_jac)
            reports[label] = {"forward_and_inverse_reconstruction": float(torch.maximum(
                (reverse - point).abs().max(), (replay - independent).abs().max())),
                "both_logdet_closures": float(torch.maximum((ld + ld_reverse).abs(), (ld_inverse + ld_replay).abs())),
                "both_independent_reference_states": float(torch.maximum((output - expected).abs().max(),
                                                                         (inverse - expected_inverse).abs().max())),
                "both_independent_reference_logdet": float(torch.maximum((ld - ld_expected).abs(),
                                                                         (ld_inverse - expected_revlog).abs())),
                "both_full_autodiff_logdet": float(torch.maximum((ld - exact_ld).abs(), (ld_inverse - exact_invld).abs())),
                "inverse_jacobian_product": float((reverse_jac @ jacobian - torch.eye(2, dtype=DTYPE)).abs().max())}
            assert sign == inverse_sign == 1 and max(reports[label].values()) < 2e-11
        outcomes[f"{angular_order}_{radial_order}"] = reports
    return outcomes


def origin_and_signs():
    angular = torch.tensor([-.68, -.42], dtype=DTYPE)
    radial = torch.tensor([.39, .17], dtype=DTYPE)
    bias = torch.tensor(.28, dtype=DTYPE)
    origin = torch.zeros(2, dtype=DTYPE)

    def direct(x):
        return signed_polar_map(x, angular, radial, bias, 1)[0]

    jacobian = jacrev(direct)(origin)
    hessian = jacfwd(jacrev(direct))(origin)
    cubic = jacfwd(jacfwd(jacrev(direct)))(origin)
    assert torch.equal(jacobian, torch.eye(2, dtype=DTYPE))
    assert torch.isfinite(hessian).all() and torch.isfinite(cubic).all() and hessian.abs().max() > .1
    point = torch.tensor([.01, .77], dtype=DTYPE)
    second = torch.tensor([.88, .01], dtype=DTYPE)
    first_result, second_result = direct(point), direct(second)
    assert first_result[0] < 0 and second_result[1] < 0

    def polar(x):
        radius, angle = x.unbind()
        z = radius * torch.stack((angle.cos(), angle.sin()))
        out = direct(z)
        return torch.stack((out.norm(), torch.atan2(out[1], out[0])))

    polar_jacobian = jacrev(polar)(torch.tensor([.81, .7], dtype=DTYPE))
    assert polar_jacobian[0, 1].abs() > 1e-2 and polar_jacobian[1, 0].abs() > 1e-2
    offset = .43
    opposite_mobius = torch.tensor([complex(offset, 1) / complex(1, offset),
                                    complex(offset, -1) / complex(1, -offset)])
    cosine_separation = float((opposite_mobius.sum().abs() / 2))
    return {"origin_jacobian": jacobian.tolist(), "origin_hessian_max_abs": float(hessian.abs().max()),
            "origin_third_derivative_max_abs": float(cubic.abs().max()), "two_opposite_sign_crossings":
                [float(first_result[0]), float(second_result[1])],
            "joint_polar_jacobian": polar_jacobian.tolist(),
            "constant_nonzero_mobius_antipodal_failure": cosine_separation}


class Composition(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = SignedPolarConditionalTransport(7, angular_order=1, radial_order=2, shift=0).double()
        self.second = SignedPolarConditionalTransport(7, angular_order=4, radial_order=4, shift=1).double()

    def forward(self, inputs):
        state, ld = self.first(inputs)
        state, last = self.second(state)
        return state, ld + last

    def inverse(self, outputs):
        state, ld = self.second.inverse(outputs)
        state, first = self.first.inverse(state)
        return state, ld + first


def stack_check(generator):
    flow = Composition()
    with torch.no_grad():
        for parameter in flow.parameters():
            parameter.copy_(torch.randn(parameter.shape, dtype=DTYPE, generator=generator) * .75)
    state = torch.randn((6, 2), dtype=DTYPE, generator=generator)
    independent = torch.randn(state.shape, dtype=DTYPE, generator=generator)
    report = full_jacobian(flow, state, independent)
    step = flow.first(state)[0]
    moved = flow(state)[0]
    assert torch.equal(step[::2], state[::2])
    assert ((moved - state).norm(dim=-1) > 1e-4).all()
    j = jacrev(lambda value: flow(value)[0])(state)
    cross = j[2, :, 1, :]
    assert cross.abs().max() > 1e-4
    return report | {"changed_token_norms": (moved - state).norm(dim=-1).tolist(),
                     "representative_cross_token_derivative": cross.detach().tolist()}


def scale_and_fp32(generator):
    results = {}
    for dtype in (torch.float64, torch.float32):
        state = torch.randn((8192, 2), dtype=dtype, generator=generator)
        largest = 100 if dtype == torch.float64 else 15
        state *= torch.logspace(-largest, largest, len(state), dtype=dtype)[..., None]
        angular = torch.tensor([.82, -.29], dtype=dtype)
        radial = torch.tensor([.27, .24], dtype=dtype)
        bias = torch.tensor(.4, dtype=dtype)
        first, l1 = signed_polar_map(state, angular, radial, bias, 1, angular_order=4, radial_order=4)
        revived, l2 = signed_polar_map(first, angular, radial, bias, -1, angular_order=4, radial_order=4)
        rel = ((revived - state).abs() / (1 + state.abs())).max()
        assert torch.isfinite(revived).all() and torch.isfinite(l2).all()
        assert rel < (2e-14 if dtype == torch.float64 else 1e-5)
        results[str(dtype)] = {"scale_exponent": largest,
                               "scaled_relative_reconstruction": float(rel), "logdet_closure": float((l1 + l2).abs().max())}
    return results


def parameter_derivatives():
    state = torch.tensor([.73, -.48], dtype=DTYPE)
    vector = torch.tensor([.67, -.24, .31, .23, .42], dtype=DTYPE)
    step = 1e-5 * torch.eye(len(vector), dtype=DTYPE)
    by_direction = {}
    for direction in (1, -1):
        def observable(parameters):
            state_out, logdet = signed_polar_map(state, parameters[:2], parameters[2:4], parameters[4], direction,
                                                 angular_order=4, radial_order=4)
            return torch.cat((state_out, logdet[None]))

        jacobian = jacrev(observable)(vector)
        centered = torch.stack([(observable(vector + shift) - observable(vector - shift)) / 2e-5
                                for shift in step], dim=-1)
        error = (jacobian - centered).abs().max()
        assert error < 1e-9 and (jacobian.norm(dim=0) > 1e-3).all()
        by_direction[str(direction)] = {"finite_difference_error": float(error),
                                         "min_parameter_column_norm": float(jacobian.norm(dim=0).min())}
    return by_direction


def density_witness():
    nodes, weights = roots_legendre(36)
    panel_edges = np.array([0, .0625, .125, .25, .375, .5, .75, 1, 1.5, 2, 3, 5, 8, 16, 32, 48])
    centers = (panel_edges[1:] + panel_edges[:-1]) / 2
    widths = (panel_edges[1:] - panel_edges[:-1]) / 2
    energies = centers[:, None] + widths[:, None] * nodes
    weighted = widths[:, None] * weights * np.exp(-energies)
    radius = torch.from_numpy((2 * energies.ravel())**.5)[:, None]
    radial_weights = torch.from_numpy(weighted.ravel())[:, None]
    angles = 2 * math.pi * torch.arange(216, dtype=DTYPE) / 216
    state = radius[..., None] * torch.stack((angles.cos(), angles.sin()), dim=-1)
    angular = torch.tensor([.82, -.12], dtype=DTYPE)
    radial = torch.tensor([.28, .18], dtype=DTYPE)
    bias = torch.tensor(.67, dtype=DTYPE)
    moved, ld = signed_polar_map(state, angular, radial, bias, 1, angular_order=4, radial_order=4)
    recovered, backward = signed_polar_map(state, angular, radial, bias, -1, angular_order=4, radial_order=4)
    weight = radial_weights / len(angles)
    base_energy = state.square().sum(dim=-1) / 2
    energy = moved.square().sum(dim=-1) / 2
    observed_density = (base_energy - recovered.square().sum(dim=-1) / 2 + backward).exp()
    radial_ratio = observed_density.mean(dim=-1, keepdim=True)
    angular_ratio = (radial_weights * observed_density).sum(dim=0)
    assert abs(float((radial_weights * radial_ratio).sum()) - 1) < 1e-10
    radius_floor = (radial_weights * radial_ratio * radial_ratio.log()).sum()
    angle_floor = (angular_ratio * angular_ratio.log()).mean()
    total = (weight * (energy - base_energy - ld)).sum()
    isotropic_variance = (weight * energy).sum()
    best_gaussian = (weight * (energy / isotropic_variance - base_energy - ld + isotropic_variance.log())).sum()
    product_floor = total - radius_floor - angle_floor
    assert min(radius_floor, angle_floor, best_gaussian, product_floor) > 0
    other_radius = torch.complex(*moved.unbind(dim=-1)) / moved.norm(dim=-1)
    fourth = (weight * other_radius.pow(4)).sum()
    second = (weight * other_radius.square()).sum()
    assert fourth.abs() > .02 and second.abs() < 1e-14
    return {"radial_nodes": len(radius), "angular_nodes": len(angles),
            "mass_error": float(abs((radial_weights * radial_ratio).sum() - 1)),
            "total_kl_to_standard_gaussian_quadrature": float(total),
            "best_conditional_gaussian_kl_quadrature": float(best_gaussian),
            "radius_preserving_kl_quadrature": float(radius_floor),
            "angle_preserving_kl_quadrature": float(angle_floor),
            "radial_angular_product_kl_quadrature": float(product_floor),
            "fourth_angle_moment_abs": float(fourth.abs()), "second_angle_moment_abs": float(second.abs()),
            "target_isotropic_covariance": float(isotropic_variance)}


def main():
    torch.set_num_threads(1)
    generator = torch.Generator(device="cpu").manual_seed(850477)
    report = {"primitive_fp64": primitive_fp64(), "origin_and_signs": origin_and_signs(),
              "interleaved_stack": stack_check(generator), "scale_and_fp32": scale_and_fp32(generator),
              "parameter_derivatives": parameter_derivatives(), "density_witness": density_witness()}
    OUTPUT.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
