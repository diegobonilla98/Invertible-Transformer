import json
import math
from pathlib import Path

import torch
from torch.func import jacrev
from torch.nn.attention import SDPBackend, sdpa_kernel

from experiments.joint_angular_checks import full_jacobian
from src.candidates.fourth_norm_companion import FourthNormCompanionTransport, fourth_norm_displacement


DTYPE = torch.float64
OUTPUT = Path(__file__).parent / "results" / "fourth_norm_companion_audit.json"


def independent_reference(state, parameters, gate, direction):
    p_radius = state.abs().pow(4).sum(dim=-1).pow(.25)
    if not 0 < float(p_radius) < 1:
        return state, state.new_zeros(())
    direction_u = state / state.norm()
    profile = (1 - p_radius.square()).square() * p_radius.square() / (p_radius.square() + 1e-4)
    strength = direction * 0.45 * p_radius * profile / (16 / (25 * math.sqrt(5)))
    raw = parameters.tanh()
    boost = gate * strength * raw / (1 + raw.square().sum()).sqrt()
    difference = direction_u + boost
    scale = difference.square().sum()
    angular = boost + (1 - boost.square().sum()) * difference / scale
    incoming, outgoing = (entry.abs().pow(4).sum().pow(.25) for entry in (direction_u, angular))
    angle_logdet = (state.numel() - 1) * ((1 - boost.square().sum()).log() - scale.log())
    return p_radius * angular / outgoing, angle_logdet + state.numel() * (incoming.log() - outgoing.log())


def isolated_checks(generator):
    outcomes = {}
    for dimensions in (2, 4, 8):
        axes = torch.randn((14, dimensions), generator=generator, dtype=DTYPE)
        axes /= axes.abs().pow(4).sum(dim=-1, keepdim=True).pow(.25)
        radius = torch.tensor([0., .0001, .01, .1, .37, .5, .82, .93, 1 - 1e-9, 1., 1 + 1e-9, 1.05, 2., 4.],
                              dtype=DTYPE)
        inputs = axes * radius[..., None]
        inputs[9] = torch.eye(dimensions, dtype=DTYPE)[0]
        independent = inputs.roll(4, dims=0).flip(-1)
        parameters = torch.randn((len(inputs), dimensions), generator=generator, dtype=DTYPE) * 2.5
        errors = []
        local_conditions = []
        shape_motion = []
        for state, output, weights in zip(inputs, independent, parameters, strict=True):
            gate = state.new_tensor(.79)

            def transform(vector, direction):
                movement, determinant = fourth_norm_displacement(vector, weights, gate, direction)
                return vector + movement, determinant

            forward, ld = transform(state, 1)
            reverse, ld_reverse = transform(forward, -1)
            preimage, ld_preimage = transform(output, -1)
            replay, ld_replay = transform(preimage, 1)
            reference, reference_ld = independent_reference(state, weights, gate, 1)
            reverse_reference, reverse_reference_ld = independent_reference(output, weights, gate, -1)
            j = jacrev(lambda v: transform(v, 1)[0])(state)
            reverse_jac = jacrev(lambda v: transform(v, -1)[0])(output)
            sign, exact_ld = torch.linalg.slogdet(j)
            reverse_sign, exact_reverse_ld = torch.linalg.slogdet(reverse_jac)
            assert sign == reverse_sign == 1
            errors.append((float((reference - forward).abs().max()), float((reverse_reference - preimage).abs().max()),
                           float(abs(ld - reference_ld)), float(abs(ld_preimage - reverse_reference_ld)),
                           float((state - reverse).abs().max()), float((output - replay).abs().max()),
                           float(abs(ld + ld_reverse)), float(abs(ld_preimage + ld_replay)),
                           float(abs(ld - exact_ld)), float(abs(ld_preimage - exact_reverse_ld)),
                           float(abs(forward.abs().pow(4).sum() - state.abs().pow(4).sum()))))
            local_conditions.append(float(torch.linalg.cond(j)))
            if float(state.abs().pow(4).sum()) < 1:
                shape_motion.append(float((forward - state).norm()))
        labels = ("independent_reference_forward_state", "independent_reference_inverse_state",
                  "independent_reference_forward_logdet", "independent_reference_inverse_logdet",
                  "forward_roundtrip", "independent_output_roundtrip", "forward_logdet_closure",
                  "independent_logdet_closure", "forward_full_ad_logdet", "independent_inverse_full_ad_logdet",
                  "fourth_mass_preservation_abs")
        for row in errors:
            assert max(row) < 2e-12
        outcomes[str(dimensions)] = dict(zip(labels, map(max, zip(*errors, strict=True)), strict=True)) | {
            "maximum_motion_from_interior": max(shape_motion), "maximum_observed_condition": max(local_conditions)}
    return outcomes


def seam_checks():
    axis = torch.tensor([.9, -.31, .75, .12], dtype=DTYPE)
    axis /= axis.norm(p=4)
    parameters = torch.tensor([.66, -.35, 1.3, .7], dtype=DTYPE)
    gate = axis.new_tensor(.9)
    eye = torch.eye(len(axis), dtype=DTYPE)

    def mapped(vector):
        move, ld = fourth_norm_displacement(vector, parameters, gate, 1)
        return vector + move, ld

    result = {}
    cases = {"origin": torch.zeros_like(axis), "nonaxis_shell": axis, "axis_shell": eye[0], "outside_cube": 2 * axis}
    for name, point in cases.items():
        value, logdet = mapped(point)
        j = jacrev(lambda v: mapped(v)[0])(point)
        result[name] = {"displacement": float((value - point).norm()),
                        "logdet_abs": float(logdet.abs()),
                        "jacobian_departure_from_identity": float((j - eye).norm())}
        assert max(result[name].values()) < 1e-12
    for axis_limit in (axis, eye[0]):
        derivatives_inside = []
        derivatives_outside = []
        for distance in (1e-3, 1e-5, 1e-7):
            inside = jacrev(lambda v: mapped(v)[0])(axis_limit * (1 - distance))
            outside = jacrev(lambda v: mapped(v)[0])(axis_limit * (1 + distance))
            derivatives_inside.append(float((inside - eye).norm()))
            derivatives_outside.append(float((outside - eye).norm()))
        assert all(error == 0 for error in derivatives_outside) and derivatives_inside[-1] < 2e-6
        label = "approach_axis_shell" if axis_limit is not axis else "approach_nonaxis_shell"
        result[label] = {"distances": [1e-3, 1e-5, 1e-7], "inside_jacobian_departure": derivatives_inside,
                         "outside_jacobian_departure": derivatives_outside}
    for amplitude in (1e-6, 1e-160, 1e-250, 1e-310, 1e-320):
        point = amplitude * axis
        differential = jacrev(lambda v: mapped(v)[0])(point)
        assert torch.isfinite(differential).all()
    return result


def independent_ambient_checks(generator):
    scores = {}
    for features, bands, shift in ((2, 1, 0), (4, 1, 1), (8, 1, 0), (8, 2, 1)):
        model = FourthNormCompanionTransport(features, bands=bands, heads=2, width=3, shift=shift).double()
        with torch.no_grad():
            for parameter, scale in ((model.projection.weight, .9), (model.readout.weight, .8), (model.base_table, .35)):
                parameter.copy_(torch.randn(parameter.shape, dtype=DTYPE, generator=generator) * scale)
        source = .8 * torch.randn((5, features), dtype=DTYPE, generator=generator)
        independent = torch.randn(source.shape, dtype=DTYPE, generator=generator)
        scores[f"{features}_{bands}_{shift}"] = full_jacobian(model, source, independent)
    model = FourthNormCompanionTransport(4, bands=1, heads=2, width=3).double()
    with torch.no_grad():
        model.projection.weight.copy_(torch.randn(model.projection.weight.shape, dtype=DTYPE, generator=generator))
        model.readout.weight[model.scalar_channels:].copy_(
            torch.randn(model.readout.weight[model.scalar_channels:].shape, dtype=DTYPE, generator=generator))
    axis = torch.tensor([1., -.4, .75, .1], dtype=DTYPE)
    axis /= axis.norm(p=4)
    selected = (.55 * axis * model.companion[0]).roll(1)
    anchor = torch.tensor([2., 0, 0, 0], dtype=DTYPE)
    for name, base, companion in (
        ("anchor_origin", torch.zeros_like(anchor), axis),
        ("companion_origin", anchor, 0 * axis),
        ("companion_nonaxis_shell", anchor, model.companion[0] * axis),
        ("companion_single_axis_shell", anchor, model.companion[0] * model.unit),
    ):
        state = torch.stack((base - companion, base + companion, anchor - selected, anchor + selected)) / math.sqrt(2)
        scores[name] = full_jacobian(model, state, -state)
    return scores


def lower_condition_witness():
    epsilon = 1e-4
    stationary_square = ((1 - 7 * epsilon) + math.sqrt((1 - 7 * epsilon)**2 + 60 * epsilon)) / 10
    rho = math.sqrt(stationary_square)
    results = {}
    for dimensions in (4, 8, 32, 128, 512):
        basis = torch.zeros(dimensions, dtype=DTYPE)
        basis[0] = 1
        parameters = 10 * basis
        gate = basis.new_tensor(1.)
        diffuse = (1 - basis) / math.sqrt(dimensions - 1)
        point = diffuse * rho / diffuse.norm(p=4)

        def direct(v, sign):
            displacement, _ = fourth_norm_displacement(v, parameters, gate, sign)
            return v + displacement

        mapped = direct(point, 1)
        tangent = mapped / mapped.norm()
        differential = torch.func.jvp(lambda v: direct(v, -1), (mapped,), (tangent,))[1]
        expected = float(point.norm() / mapped.norm())
        raw = math.tanh(10)
        a = (0.45 / (16 / (25 * math.sqrt(5)))) * rho * (1 - rho**2)**2
        a *= rho**2 / (rho**2 + epsilon) * raw / math.sqrt(1 + raw**2)
        lower = (2 * a / (1 + a*a)) * (dimensions - 1)**.25
        actual = float(differential.norm())
        assert abs(actual - expected) < 3e-13 and actual >= lower - 1e-13
        results[str(dimensions)] = {"stationary_fourth_radius": rho, "measured_inverse_radial_derivative": actual,
                                    "independent_ray_ratio": expected, "analytic_lower_bound": lower}
    anisotropic = {}
    for dimensions in (8, 128, 512, 2048, 8192):
        first = torch.zeros(dimensions, dtype=DTYPE)
        first[0] = 1
        diffuse = (1 - first) / math.sqrt(dimensions - 1)
        peak = (dimensions - 1)**(-.25)
        diffuse_scale = math.sqrt(1 - peak**2)
        direction = peak * first + diffuse_scale * diffuse
        tangent = diffuse_scale * first - peak * diffuse
        point = rho * direction / direction.norm(p=4)

        def direct(v):
            shift, _ = fourth_norm_displacement(v, 10 * first, first.new_tensor(1.), 1)
            return v + shift

        mapped = direct(point)
        radial = mapped / mapped.norm()
        radial_jvp = torch.func.jvp(direct, (point,), (direction,))[1]
        tangent_jvp = torch.func.jvp(direct, (point,), (tangent,))[1]
        scale = radial_jvp.dot(radial)
        shear = tangent_jvp.dot(radial) / scale
        angular = (tangent_jvp - tangent_jvp.dot(radial) * radial).norm() / scale
        restricted = torch.stack((torch.stack((torch.ones_like(shear), shear)),
                                  torch.stack((torch.zeros_like(shear), angular))))
        lower = float(shear.square() / angular)
        condition = float(torch.linalg.cond(restricted))
        assert condition >= lower - 1e-13
        anisotropic[str(dimensions)] = {"twodimensional_condition_lower_bound": condition,
                                        "shear_bound": lower, "radial_to_tangent_scale_ratio": float(1 / angular),
                                        "normalized_radial_angular_shear": float(shear)}
    return {"inverse_radial_norm": results, "condition_number": anisotropic}


def main():
    torch.set_num_threads(1)
    torch.manual_seed(850319)
    generator = torch.Generator(device="cpu").manual_seed(850319)
    with sdpa_kernel(SDPBackend.MATH):
        report = {"scope": "CPU FP64 audit of the actual fourth-norm primitive and Cartesian companion",
                  "isolated_reference": isolated_checks(generator), "seams": seam_checks(),
                  "full_ambient": independent_ambient_checks(generator),
                  "dimension_conditioning": lower_condition_witness()}
    OUTPUT.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
