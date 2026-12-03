import json
import math
from pathlib import Path

import torch
from torch.func import jacrev

from src.candidates.coherent_mean_detail import CoherentMeanDetailTransport
from src.candidates.coherent_phase_window import CoherentPhaseWindowTransport
from src.candidates.multiresolution_coherent import MultiresolutionCoherentTransport


DTYPE = torch.float64
OUTPUT = Path(__file__).parent / "results" / "multiresolution_coherent_checks.json"


def chart_matrix(tokens):
    pair_count = tokens // 2
    identity = torch.eye(tokens, dtype=DTYPE)
    if pair_count == 0:
        return identity
    evens, odds = identity[:2 * pair_count:2], identity[1:2 * pair_count:2]
    return torch.cat(((evens + odds) / math.sqrt(2), (evens - odds) / math.sqrt(2), identity[2 * pair_count:]))


def configured(feedback, coarse_shift=0):
    fine = CoherentMeanDetailTransport(beta=0., heads=2, width=5).double()
    coarse = CoherentPhaseWindowTransport(heads=2, width=5, shift=coarse_shift).double()
    generator = torch.Generator(device="cpu").manual_seed(846389)
    with torch.no_grad():
        for section in (fine, coarse):
            for parameter in section.parameters():
                parameter.copy_(.68 * torch.randn(parameter.shape, dtype=DTYPE, generator=generator))
        coarse.local.bias.copy_(torch.tensor([.82, -.65, .49, -.45], dtype=DTYPE))
    return MultiresolutionCoherentTransport(fine=fine, coarse=coarse, feedback_strength=feedback).double()


def independent_reference(state, layer, direction):
    fine = layer.fine if direction == 1 else layer.fine.inverse
    coarse = layer.coarse if direction == 1 else layer.coarse.inverse
    if direction == 1:
        state, fine_ld = fine(state)
    pair_count = state.shape[-2] // 2
    basis = chart_matrix(state.shape[-2])
    coordinates = basis @ state
    means = coordinates[:pair_count]
    details = coordinates[pair_count:2 * pair_count]
    coarse_ld = state.new_zeros(())
    if pair_count >= 2:
        view = layer.feedback_axis.to(details)
        scaled_detail = details / (1 + details.square().sum(dim=-1, keepdim=True)).sqrt()
        feedback = layer.feedback_strength * (scaled_detail * view).sum(dim=-1)

        def direct_shear(values, sign):
            as_complex = torch.complex(*values.unbind(dim=-1))
            phase = sign * feedback / (1 + as_complex.abs().square()).sqrt()
            moved = as_complex * torch.exp(1j * phase)
            return torch.stack((moved.real, moved.imag), dim=-1)

        charted = direct_shear(means, 1)
        moved, coarse_ld = coarse(charted)
        physical_coarse = direct_shear(moved, -1)
        state = basis.mT @ torch.cat((physical_coarse, coordinates[pair_count:]), dim=-2)
    if direction == -1:
        state, fine_ld = fine(state)
    return state, fine_ld + coarse_ld


def complete_checks():
    generator = torch.Generator(device="cpu").manual_seed(82903147)
    results = {}
    for feedback in (0., .9):
        layer = configured(feedback)
        errors = []
        for length in (1, 2, 3, 4, 5, 6, 7, 8, 11):
            point = .72 * torch.randn((length, 2), dtype=DTYPE, generator=generator)
            for direction in (1, -1):
                map_this, map_other = (layer, layer.inverse) if direction == 1 else (layer.inverse, layer)
                state, ld = map_this(point)
                returned, ild = map_other(state)
                reference, reference_ld = independent_reference(point, layer, direction)
                jac = jacrev(lambda v: map_this(v.reshape_as(point))[0].flatten())(point.flatten())
                dual = jacrev(lambda v: map_other(v.reshape_as(point))[0].flatten())(state.flatten())
                sign, exact_ld = torch.linalg.slogdet(jac)
                assert sign == 1
                errors.append(torch.stack(((point - returned).abs().max(), (ld + ild).abs(),
                                           (state - reference).abs().max(), (ld - reference_ld).abs(),
                                           (ld - exact_ld).abs(),
                                           (dual @ jac - torch.eye(point.numel(), dtype=DTYPE)).abs().max())))
        maximums = torch.stack(errors).amax(dim=0)
        assert maximums.max() < 5e-14
        keys = ("closure", "logdet_closure", "independent_reference_state", "independent_reference_logdet",
                "full_ad_error", "jacobian_product")
        results[str(feedback)] = {name: float(error) for name, error in zip(keys, maximums.detach())}
    return results


def mechanism():
    base, feedback = configured(0.), configured(.9)
    chart = chart_matrix(8)
    means = torch.tensor([[.56, .31], [.56, .31], [.44, -.41], [-.62, .72]], dtype=DTYPE)
    details = torch.tensor([[.3, .22], [-.8, .4], [.73, .22], [0, 0]], dtype=DTYPE)
    configuration = torch.cat((means, details), dim=-2)
    second_details = details.clone()
    second_details[2] *= -1
    second_configuration = torch.cat((means, second_details), dim=-2)

    def coefficients(state, layer):
        return chart @ layer(chart.mT @ state)[0]

    reference, modified = coefficients(configuration, base), coefficients(configuration, feedback)
    reference_changed, modified_changed = coefficients(second_configuration, base), coefficients(second_configuration, feedback)
    base_delta = (reference[:4] - reference_changed[:4]).abs().max()
    feedback_delta = (modified[:2] - modified_changed[:2]).abs().max()
    base_equal = (reference[0] - reference[1]).norm()
    feedback_equal = (modified[0] - modified[1]).norm()
    assert base_delta < 1e-14 and feedback_delta > 1e-6
    assert base_equal < 1e-14 and feedback_equal > 1e-3
    assert modified[-1].abs().max() < 1e-14 and reference[-1].abs().max() < 1e-14
    j_reference = jacrev(lambda v: coefficients(v.reshape(8, 2), base)[:4].flatten())(configuration.flatten())
    j_feedback = jacrev(lambda v: coefficients(v.reshape(8, 2), feedback)[:4].flatten())(configuration.flatten())
    assert j_reference[:, 8:].abs().max() < 1e-14 and j_feedback[:4, 12:].abs().max() > 1e-6
    sample = torch.tensor([[.42, -.35]], dtype=DTYPE).expand(8, 2).clone()
    moved = feedback(sample)[0]
    changed_sum = (moved.sum(dim=-2) - sample.sum(dim=-2)).norm()
    assert changed_sum > .01
    assert (chart @ moved)[4:].abs().max() < 1e-14
    return {"baseline_coarse_mean_change_under_remote_reversal": float(base_delta.detach()),
            "feedback_remote_coarse_mean_change": float(feedback_delta.detach()),
            "baseline_output_coarse_mean_difference_from_equal_inputs": float(base_equal.detach()),
            "feedback_output_coarse_mean_difference_from_equal_inputs": float(feedback_equal.detach()),
            "baseline_upward_block": float(j_reference[:, 8:].abs().max().detach()),
            "feedback_remote_upward_block": float(j_feedback[:4, 12:].abs().max().detach()),
            "constant_sequence_sum_change": float(changed_sum.detach())}


def analytic_coarse_coherence_check():
    radius, strength = .65, .9
    coarse = CoherentPhaseWindowTransport(phase_strength=0., detail_angle=False).double()
    with torch.no_grad():
        coarse.local.bias[0] = .8
    layer = MultiresolutionCoherentTransport(coarse=coarse, feedback_strength=strength).double()
    basis = chart_matrix(4)
    means = torch.tensor([[radius, 0], [radius, 0]], dtype=DTYPE)
    opposition = torch.tensor([[1., 0], [-1., 0]], dtype=DTYPE)

    def output_first_mean(balance):
        state = torch.cat((means, balance * opposition), dim=-2)
        return (basis @ layer(basis.mT @ state)[0])[0]

    origin = torch.tensor(0., dtype=DTYPE)
    actual_radius = output_first_mean(origin).norm()
    ratio = actual_radius / radius
    formula = strength * (1 / (ratio * math.sqrt(1 + radius**2)) - (1 + actual_radius.square()).rsqrt())

    def angle(balance):
        x, y = output_first_mean(balance).unbind()
        return torch.atan2(y, x)

    derivative = jacrev(angle)(origin)
    assert derivative.abs() > 1e-2 and (formula - derivative).abs() < 1e-14
    return {"radial_scale": float(ratio.detach()), "closed_form_phase_derivative": float(formula.detach()),
            "autodiff_phase_derivative": float(derivative.detach())}


def ragged_and_tails():
    layer = configured(.9, coarse_shift=1)
    generator = torch.Generator(device="cpu").manual_seed(201204)
    outer = torch.randn((7, 2), dtype=DTYPE, generator=generator)
    basis = chart_matrix(7)
    output = layer(outer)[0]
    before_coarse = (basis @ outer)[:3]
    after_coarse = (basis @ output)[:3]
    assert torch.equal(outer[-1], output[-1]) and (before_coarse[0] - after_coarse[0]).abs().max() < 1e-14
    stress_layer = configured(.9)
    stress_basis = chart_matrix(8)
    baseline = torch.randn((8, 2), dtype=DTYPE, generator=generator)
    observations = []
    for magnitude in (1., 1e2, 1e4, 1e6):
        bumped = baseline.clone()
        bumped[0, 0] += magnitude
        bumped[6, 1] += magnitude
        state = stress_basis.mT @ bumped
        changed, ld = stress_layer(state)
        back, inverse_ld = stress_layer.inverse(changed)
        jacobian = jacrev(lambda v: stress_layer(v.reshape_as(state))[0].flatten())(state.flatten())
        singular = torch.linalg.svdvals(jacobian)
        relative = ((back - state).abs() / (1 + state.abs())).max()
        assert singular.isfinite().all() and relative < 1e-9
        observations.append({"magnitude": magnitude, "minimum_singular": float(singular.min().detach()),
                             "maximum_singular": float(singular.max().detach()),
                             "relative_closure": float(relative.detach()),
                             "logdet_closure": float((ld + inverse_ld).abs().detach())})
    fresh = MultiresolutionCoherentTransport(feedback_strength=.9).double()
    unchanged, zero = fresh(outer)
    assert torch.equal(unchanged, outer) and zero == 0
    return {"unmatched_tail_exact": True, "unmatched_coarse_mean_error": float(
                (before_coarse[0] - after_coarse[0]).abs().max().detach()),
            "identity_initialization_exact": True, "stress": observations}


def main():
    torch.set_num_threads(1)
    result = {"complete_fp64": complete_checks(), "mechanism": mechanism(),
              "analytic_coarse_coherence": analytic_coarse_coherence_check(), "ragged_and_tails": ragged_and_tails()}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
