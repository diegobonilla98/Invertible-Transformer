import json
import math
from pathlib import Path

import torch
from torch.func import functional_call, jacrev
from torch.nn.attention import SDPBackend, sdpa_kernel

from experiments.joint_angular_checks import full_jacobian
from src.candidates.companion_character_transport import companion_character_displacement
from src.candidates.mixed_companion_harmonic import (
    DEFAULT_CHARACTERS,
    MixedCompanionHarmonicTransport,
    mixed_companion_harmonic_displacement,
)


DTYPE = torch.float64
OUTPUT = Path(__file__).parent / "results" / "mixed_companion_harmonic_checks.json"


def chart_centers(radii, parameters, gate, characters, inner, outer, softener, limit):
    support = ((radii.new_tensor(outer).square() - radii.square()) /
               (radii.new_tensor(outer).square() - radii.new_tensor(inner).square())).clamp(0, 1)
    guard = (support.square() * (3 - 2 * support)).prod()
    softened = radii / (radii.square() + (softener * radii.new_tensor(outer)).square()).sqrt()
    coefficients = parameters.reshape(2, 2).tanh()
    coefficients = coefficients / (1 + coefficients.square().sum(dim=-1, keepdim=True)).sqrt()
    amplitudes = softened.pow(radii.new_tensor(characters)).prod(dim=-1)
    return (0.5 * limit * guard * gate * amplitudes) * torch.complex(coefficients[:, 0], coefficients[:, 1])


def analytic_reference(state, parameters, gate, sign, mode, settings):
    planes = state.reshape(2, 2)
    coordinates = torch.complex(*planes.unbind(dim=-1))
    angle = coordinates.angle()
    chars = settings["characters"]
    centers = sign * chart_centers(coordinates.abs(), parameters, gate, **settings)
    characters = (torch.exp(1j * (angle[0] * chars[0][0] + angle[1] * chars[0][1])),
                  torch.exp(1j * (angle[0] * chars[1][0] + angle[1] * chars[1][1])))
    offset = centers.conj() * torch.stack(characters)
    if mode == "interference":
        offset = offset.sum()
        shift = -2 * (1 + offset).angle() / sum(chars[0])
    else:
        shift = torch.linalg.solve(state.new_tensor(chars), -2 * (1 + offset).angle())
    mapped = coordinates * torch.exp(1j * shift)
    determinant = ((1 - offset.abs().square()) / (1 + offset).abs().square()).log().sum()
    return torch.stack((mapped.real, mapped.imag), dim=-1).flatten(), determinant


def standalone_checks(generator):
    archives = {}
    settings = {"characters": DEFAULT_CHARACTERS, "inner": (.56, .74), "outer": (.83, .96),
                "softener": .12, "limit": .74}
    for mode in ("interference", "independent"):
        reports = {}
        states = {
            "interior": torch.tensor([.45, -.11, .38, .32], dtype=DTYPE),
            "tapered_both": torch.tensor([.74, -.12, .68, .47], dtype=DTYPE),
            "first_plane_zero": torch.tensor([0., 0., .54, .11], dtype=DTYPE),
            "second_plane_zero": torch.tensor([.44, .31, 0., 0.], dtype=DTYPE),
            "first_outer_disk": torch.tensor([.83, 0., .35, .63], dtype=DTYPE),
            "second_outer_disk": torch.tensor([.31, .45, 0., .96], dtype=DTYPE),
            "both_outer_disks": torch.tensor([.83, 0., .96, 0.], dtype=DTYPE),
            "outside_one_disk_inside_cube": torch.tensor([.72, .62, -.42, .42], dtype=DTYPE),
            "outside_enclosing_box": torch.tensor([1e190, .12, .2, .5], dtype=DTYPE),
            "origin": torch.zeros(4, dtype=DTYPE),
        }
        for label, state in states.items():
            weights = torch.randn(4, dtype=DTYPE, generator=generator)
            gate = state.new_tensor(.83)
            independent = .45 * torch.randn(4, dtype=DTYPE, generator=generator)

            def transformation(x, direction):
                move, ld = mixed_companion_harmonic_displacement(x, weights, gate, direction, mode=mode, **settings)
                return x + move, ld

            moved, ld = transformation(state, 1)
            restored, ld_i = transformation(moved, -1)
            recovered, ld_b = transformation(independent, -1)
            replay, ld_f = transformation(recovered, 1)
            j = jacrev(lambda x: transformation(x, 1)[0])(state)
            ji = jacrev(lambda x: transformation(x, -1)[0])(moved)
            independent_j = jacrev(lambda x: transformation(x, -1)[0])(independent)
            sign, exact_ld = torch.linalg.slogdet(j)
            sign_independent, exact_inverse_ld = torch.linalg.slogdet(independent_j)
            reference = (state, state.new_zeros(())) if label == "outside_enclosing_box" else analytic_reference(
                state, weights, gate, 1, mode, settings)
            reverse_reference = analytic_reference(independent, weights, gate, -1, mode, settings)
            reports[label] = {
                "forward_composition_scaled": float(((restored - state).abs() / (1 + state.abs())).max()),
                "independent_inverse_composition": float((replay - independent).abs().max()),
                "reference_value_error": float(torch.maximum((moved - reference[0]).abs().max(),
                                                              (recovered - reverse_reference[0]).abs().max())),
                "reference_logdet_error": float(torch.maximum((ld - reference[1]).abs(),
                                                               (ld_b - reverse_reference[1]).abs())),
                "full_autodiff_logdet_error": float(torch.maximum((ld - exact_ld).abs(),
                                                                  (ld_b - exact_inverse_ld).abs())),
                "both_logdet_closures": float(torch.maximum((ld + ld_i).abs(), (ld_b + ld_f).abs())),
                "jacobian_product_error": float((ji @ j - torch.eye(4, dtype=DTYPE)).abs().max()),
                "jacobian_condition": float(torch.linalg.cond(j)),
            }
            assert sign == sign_independent == 1
            assert max(value for name, value in reports[label].items() if name != "jacobian_condition") < 5e-14
            if label not in ("interior", "tapered_both"):
                assert (j - torch.eye(4, dtype=DTYPE)).abs().max() < 5e-14
        archives[mode] = reports
    return archives


def folded_density_check():
    radii = torch.tensor([.63, .73], dtype=DTYPE)
    raw = torch.tensor([2.5, -1.7, -2.1, 1.3], dtype=DTYPE)
    gate = radii.new_tensor(1.)
    settings = {"characters": DEFAULT_CHARACTERS, "inner": (.8, .8), "outer": (1., 1.),
                "softener": .12, "limit": .74}
    centers = chart_centers(radii, raw, gate, **settings)
    locations = torch.arange(152, dtype=DTYPE) * (2 * math.pi / 152)
    first, second = torch.meshgrid(locations, locations, indexing="ij")
    values = torch.stack((radii[0] * first.cos(), radii[0] * first.sin(),
                          radii[1] * second.cos(), radii[1] * second.sin()), dim=-1)
    _, logp = mixed_companion_harmonic_displacement(values, raw, gate, -1, **settings)
    _, matched_logq = mixed_companion_harmonic_displacement(values, raw, gate, -1, mode="independent", **settings)
    p = logp.exp()
    p_shape, q_shape = (torch.exp(1j * (m * first + n * second)) for m, n in DEFAULT_CHARACTERS)
    m1, m2 = (p * p_shape).mean(), (p * q_shape).mean()
    mixed = (p * p_shape * q_shape).mean()
    difference = (p * p_shape * q_shape.conj()).mean()
    product_mutual_information = (p * (logp - matched_logq)).mean()
    c = 1 - centers.abs().square().sum()
    kl = -torch.log(0.5 * (c + (c.square() - 4 * centers.abs().prod().square()).sqrt()))
    individual = -torch.log1p(-centers.abs().square())
    assert abs(float(p.mean()) - 1) < 3e-13
    assert (torch.stack((m1, m2)) - centers).abs().max() < 3e-13
    assert (mixed - 2 * centers.prod()).abs() < 3e-13 and difference.abs() < 3e-13
    assert ((p * logp).mean() - kl).abs() < 3e-13
    assert (product_mutual_information - (kl - individual.sum())).abs() < 3e-13
    excluded = {}
    for name, frequency in (("first", first), ("second", second), ("sum", first + second), ("relative", first - second)):
        moments = [(p * torch.exp(1j * order * frequency)).mean().abs() for order in range(1, 12)]
        excluded[name] = float(max(moments))
        assert excluded[name] < 3e-13
    legacy = {}
    for order in (1, 2):
        _, compare = companion_character_displacement(values, raw, gate, -1, geometry="mixed", order=order)
        floor = (p * (logp - compare)).mean()
        expected = kl - compare.mean()
        assert (floor - expected).abs() < 3e-11
        legacy[str(order)] = {"reuse_actual_legacy_parameters_kl": float(floor),
                              "haar_floor_residual": float((floor - expected).abs())}
    return {"radii": radii.tolist(), "normalization": float(p.mean()),
            "poisson_amplitude_magnitudes": centers.abs().tolist(), "joint_kl_to_haar": float(kl),
            "conditional_gains_individual": individual.tolist(), "matched_independent_joint_gap": float(product_mutual_information),
            "any_single_character_kl_lower": float(individual.min()),
            "two_character_mixed_moment_abs": float(mixed.abs()), "opposite_sign_moment_abs": float(difference.abs()),
            "marginal_max_nonconstant_moment": excluded, "root_low_order_controls": legacy}


def extent_and_boundary():
    parameters = torch.tensor([2.5, -1.7, -2.1, 1.3], dtype=DTYPE)
    gate = parameters.new_tensor(1.)
    measurements = []
    for epsilon in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-7):
        state = torch.tensor([epsilon, 0, .63, -.13], dtype=DTYPE)
        changed_phase = torch.tensor([0., epsilon, .63, -.13], dtype=DTYPE)

        def direct(x):
            return mixed_companion_harmonic_displacement(x, parameters, gate, 1)[0]

        gap = (direct(state)[2:] - direct(changed_phase)[2:]).norm()
        derivative = jacrev(direct)(state).abs().max()
        measurements.append({"collapsing_plane_radius": epsilon, "difference_in_surviving_payload": float(gap),
                             "gap_over_squared_radius": float(gap / epsilon**2),
                             "residual_jacobian_max": float(derivative)})
    assert measurements[-1]["difference_in_surviving_payload"] < 1e-13
    assert measurements[-1]["residual_jacobian_max"] < 2e-6
    return measurements


def adversarial_unsoftened():
    cases = []
    center = .32
    slope = (1 + center) / (1 - center)
    m, n = DEFAULT_CHARACTERS[0]
    weights = torch.tensor([2., 0., 0., 0.], dtype=DTYPE)
    gate = weights.new_tensor(1.)
    for radius in (.12, .012, .0012, .00012, 1.2e-6):
        state = torch.tensor([0., radius, .65, 0.], dtype=DTYPE)
        input_tolerance = math.sqrt(radius**2 + .65**2) / (m + n)
        character_norm = math.hypot(m / radius, n / .65)
        lower = ((slope - 1) * input_tolerance * character_norm - 1)**2 / slope

        def direct(x, guarded):
            if guarded:
                movement, _ = mixed_companion_harmonic_displacement(x, weights, gate, 1)
                return x + movement
            planes = x.reshape(2, 2)
            phases = torch.atan2(planes[:, 1], planes[:, 0])
            phase = m * phases[0] + n * phases[1]
            angle = (-2 / (m + n)) * torch.atan2(center * phase.sin(), 1 + center * phase.cos())
            cosine, sine = angle.cos(), angle.sin()
            return torch.stack((cosine * planes[:, 0] - sine * planes[:, 1],
                                sine * planes[:, 0] + cosine * planes[:, 1]), dim=-1).flatten()

        base = jacrev(lambda x: direct(x, False))(state)
        softened = jacrev(lambda x: direct(x, True))(state)
        condition = float(torch.linalg.cond(base))
        assert condition >= lower * (1 - 1e-8)
        cases.append({"small_plane_radius": radius, "unguarded_condition": condition,
                      "unguarded_analytic_condition_lower": lower, "guarded_condition": float(torch.linalg.cond(softened))})
    return cases


def aligned_checks(generator):
    outcomes = {}
    for mode, shift in (("interference", 0), ("interference", 1), ("independent", 0)):
        model = MixedCompanionHarmonicTransport(
            8, bands=2, heads=2, width=4, shift=shift, harmonic_mode=mode, outer=(.83, .95), inner=(.69, .73),
        ).double()
        with torch.no_grad():
            for parameter, scale in ((model.projection.weight, .85), (model.readout.weight, .72), (model.base_table, .35)):
                parameter.copy_(torch.randn(parameter.shape, dtype=DTYPE, generator=generator) * scale)
        state = .85 * torch.randn((5, 8), dtype=DTYPE, generator=generator)
        independent = torch.randn(state.shape, dtype=DTYPE, generator=generator)
        record = full_jacobian(model, state, independent)
        weights = dict(model.named_parameters())
        at = weights["readout.weight"].detach()
        perturbation = torch.randn(at.shape, dtype=DTYPE, generator=generator)

        def objective(raw):
            output, ld = functional_call(model, weights | {"readout.weight": raw}, (state,))
            return .7 * output.square().sum() + ld

        ad = torch.func.jvp(objective, (at,), (perturbation,))[1]
        eps = 2e-6
        numeric = (objective(at + eps * perturbation) - objective(at - eps * perturbation)) / (2 * eps)
        record["parameter_fd_error"] = float(abs(ad - numeric).detach())
        assert record["parameter_fd_error"] < 5e-8
        outcomes[f"{mode}_{shift}"] = record
    return outcomes


def extreme_public_settings():
    cases = []
    for dtype in (torch.float32, torch.float64):
        for radius, softener in ((0, 1e-200), (.7, 1e-200), (.7, 1e200), (.7, .12)):
            values = torch.tensor([radius, 0, radius, 0], dtype=dtype, requires_grad=True)
            parameters = torch.full_like(values, 9, requires_grad=True)
            gate = torch.tensor(10.0, dtype=dtype, requires_grad=True)
            displacement, logdet = mixed_companion_harmonic_displacement(
                values, parameters, gate, 1, softener=softener,
            )
            gradients = torch.autograd.grad(displacement.sum() + logdet, (values, parameters, gate))
            assert all(value.isfinite().all() for value in (displacement, logdet, *gradients))
            cases.append({"dtype": str(dtype), "radius": radius, "requested_softener": softener,
                          "requested_gate": float(gate.detach()), "logdet": float(logdet.detach())})
    return cases


def main():
    torch.set_num_threads(1)
    torch.manual_seed(433923)
    generator = torch.Generator(device="cpu").manual_seed(433923)
    with sdpa_kernel(SDPBackend.MATH):
        results = {"isolated": standalone_checks(generator), "density": folded_density_check(),
                   "collapsed_plane": extent_and_boundary(), "bare_phase_stress": adversarial_unsoftened(),
                   "aligned": aligned_checks(generator), "extreme_public_settings": extreme_public_settings()}
    OUTPUT.write_text(json.dumps(results, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
