import json
import math
from pathlib import Path

import torch
from torch.func import functional_call, jacrev

from src.candidates.coherent_mean_detail import CoherentMeanDetailTransport
from src.candidates.monomial_fibre import MonomialFibreTransport


DTYPE = torch.float64
OUTPUT = Path(__file__).parent / "results" / "coherent_mean_detail_checks.json"
ROOT_HALF = 1 / math.sqrt(2)


def physical(mean, detail):
    return ROOT_HALF * torch.stack((mean + detail, mean - detail), dim=-2).flatten(-3, -2)


def coordinates(state):
    paired = state.shape[-2] - state.shape[-2] % 2
    z, w = state[..., :paired, :].unflatten(-2, (paired // 2, 2)).unbind(-2)
    return ROOT_HALF * (z + w), ROOT_HALF * (z - w)


def invariant(state, beta):
    mean, detail = coordinates(state)
    energy = detail.square().sum(dim=-1) / 2
    return mean * ((1 + (1 + beta) * energy) / (1 + energy))[..., None]


def configured(beta, value_kind="signed", shift=0):
    model = CoherentMeanDetailTransport(beta=beta, width=4, heads=2, value_kind=value_kind, shift=shift).double()
    generator = torch.Generator(device="cpu").manual_seed(410193)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(.8 * torch.randn(parameter.shape, dtype=DTYPE, generator=generator))
        model.local.bias[0] += 1.3
    return model


def independent_reference(state, model, direction):
    mean, detail = coordinates(state)
    energy = detail.square().sum(dim=-1) / 2
    beta = model.beta
    q = invariant(state, beta)
    q_sq = q.square().sum(dim=-1)
    inner, outer = model.q_bounds
    linear_gate = ((outer**2 - q_sq) / (outer**2 - inner**2)).clamp(0, 1)
    gate = linear_gate.square() * (3 - 2 * linear_gate)
    signature = q * (gate / (1 + q_sq).sqrt())[..., None]
    theta = model._parameters_at(signature).tanh()
    strength = model.radial_limit * gate * theta[..., 0]
    center = model.angular_limit * gate * torch.complex(*theta[..., 1:].unbind(dim=-1))
    detail_complex = torch.complex(*detail.unbind(dim=-1))
    if direction == 1:
        original_energy = energy
        image_energy = energy * (1 + strength / (1 + energy))
        scaled = detail_complex * (1 + strength / (1 + energy)).sqrt()
    else:
        image_energy = energy
        coefficient = 1 + strength - image_energy
        sqrt = (coefficient.square() + 4 * image_energy).sqrt()
        original_energy = torch.where(coefficient >= 0, 2 * image_energy / (sqrt + coefficient),
                                      (sqrt - coefficient) / 2)
        scaled = detail_complex
    aim = original_energy if direction == -1 else image_energy
    product = direction * center * scaled.conj() / (1 + 2 * image_energy)
    moved = scaled * torch.exp(2j * (1 + product).angle())
    radial_ratio = 1 + strength / (1 + original_energy)
    if direction == -1:
        moved = moved / radial_ratio.sqrt()
    output_h = (1 + (1 + beta) * aim) / (1 + aim)
    output_mean = q / output_h[..., None]
    mean_ld = 2 * (((1 + (1 + beta) * energy) / (1 + energy)).log() - output_h.log())
    angular_ld = (1 - product.abs().square()).log() - 2 * (1 + product).abs().log()
    radial_ld = direction * (1 + strength / (1 + original_energy).square()).log()
    return physical(output_mean, torch.stack((moved.real, moved.imag), dim=-1)), (mean_ld + radial_ld + angular_ld).sum()


def full_audit():
    cases = {
        "interior": physical(torch.tensor([[.25, -.52], [1., .48], [-1.04, .31]], dtype=DTYPE),
                             torch.tensor([[.4, .61], [.71, -1.32], [-.46, 1.02]], dtype=DTYPE)),
        "origin_and_zero_detail": physical(torch.tensor([[0, 0], [.48, -.51], [-.7, .35]], dtype=DTYPE),
                                           torch.tensor([[0, 0], [0, 0], [.8, -.2]], dtype=DTYPE)),
        "exact_gates": physical(torch.tensor([[1.5, 0], [3, 0], [3.2, 0]], dtype=DTYPE),
                                torch.zeros((3, 2), dtype=DTYPE)),
    }
    results = {}
    for beta in (-1., -.45, 0., .55, 1.65):
        state = configured(beta)
        edge_detail = torch.tensor([[.78, -.21], [1.32, .85], [.62, -.93]], dtype=DTYPE)
        edge_energy = edge_detail.square().sum(dim=-1) / 2
        edge_h = (1 + (1 + beta) * edge_energy) / (1 + edge_energy)
        edge_q = torch.tensor([[.9, 1.2], [1.8, 2.4], [2.4, 1.]], dtype=DTYPE)
        edges = physical(edge_q / edge_h[..., None], edge_detail)
        rows = []
        for sample in (*cases.values(), edges):
            for direction in (1, -1):
                map_this, map_other = (state, state.inverse) if direction == 1 else (state.inverse, state)
                result, ld = map_this(sample)
                reconstructed, negative_ld = map_other(result)
                reference, reference_ld = independent_reference(sample, state, direction)
                shape = sample.shape
                jac = jacrev(lambda v: map_this(v.reshape(shape))[0].flatten())(sample.flatten())
                dual = jacrev(lambda v: map_other(v.reshape(shape))[0].flatten())(result.flatten())
                sign, exact_ld = torch.linalg.slogdet(jac)
                assert sign == 1
                rows.append(torch.stack(((sample - reconstructed).abs().max(), (ld + negative_ld).abs(),
                                         (result - reference).abs().max(), (ld - reference_ld).abs(),
                                         (ld - exact_ld).abs(),
                                         (dual @ jac - torch.eye(sample.numel(), dtype=DTYPE)).abs().max(),
                                         (invariant(sample, beta) - invariant(result, beta)).abs().max())))
        errors = torch.stack(rows).amax(dim=0)
        assert errors.max() < 5e-14
        names = ("closure", "logdet_closure", "independent_reference_state", "independent_reference_logdet",
                 "full_ad_error", "jacobian_product", "invariant_q")
        results[str(beta)] = {name: float(error) for name, error in zip(names, errors.detach())}
    return results


def zero_detail_and_controls():
    model = configured(.55)
    patterns = torch.tensor([[.45, .61], [.63, -.32], [-.34, .78]], dtype=DTYPE)
    coherent = physical(patterns, torch.zeros_like(patterns))
    moved, _ = model(coherent)
    assert torch.equal(coherent, moved)
    chart = torch.stack((patterns, torch.zeros_like(patterns)))

    def chart_map(variables):
        state = physical(variables[0], variables[1])
        return torch.stack(coordinates(model(state)[0]))

    derivative = jacrev(chart_map)(chart)
    zero = torch.zeros_like(patterns[..., 0])
    _, signature, window = model._signature(patterns, 1 + zero)
    strengths = model.radial_limit * window * model._parameters_at(signature).tanh()[..., 0]
    expected = torch.diag((1 + strengths).sqrt().repeat_interleave(2))
    transverse_error = (derivative[1, :, :, 1].reshape(6, 6) - expected).abs().max()
    assert transverse_error < 2e-15 and (expected.diag() - 1).abs().max() > .01
    monomial = MonomialFibreTransport(mode="angle", width=4, heads=2).double()
    with torch.no_grad():
        monomial.local.bias[:2].copy_(torch.tensor([.72, -.45], dtype=DTYPE))
    monomial_output = monomial(coherent)[0]
    seeded = physical(patterns, torch.tensor([[0, 0], [.54, -.37], [-.38, .69]], dtype=DTYPE))
    intervention = seeded.clone()
    intervention[:2] *= -1
    signed_difference = (model(seeded)[0][2:] - model(intervention)[0][2:]).abs().max()
    assert signed_difference > 1e-4
    axis = configured(.55, value_kind="axis")
    axis_difference = (axis(seeded)[0][2:] - axis(intervention)[0][2:]).abs().max()
    assert axis_difference == 0
    before_mean = coordinates(seeded)[0]
    zero_coupling_difference = (coordinates(configured(0.)(seeded)[0])[0] - before_mean).abs().max()
    coupled_difference = (coordinates(model(seeded)[0])[0] - before_mean).abs().max()
    assert zero_coupling_difference < 1e-14 and coupled_difference > 1e-3
    shifted = configured(.55, shift=-1)
    with_unmatched = torch.cat((seeded, seeded[:1]), dim=0)
    shifted_out, shifted_ld = shifted(with_unmatched)
    shifted_inverse, shifted_invld = shifted.inverse(shifted_out)
    expected_unmatched = (len(with_unmatched) - 1 + shifted.shift) % len(with_unmatched)
    assert torch.equal(with_unmatched[expected_unmatched], shifted_out[expected_unmatched])
    assert (shifted_inverse - with_unmatched).abs().max() < 1e-14
    return {"transverse_jacobian_error": float(transverse_error.detach()),
            "transverse_detail_scales": expected.diag()[::2].detach().tolist(),
            "maximum_coherent_pair_difference_monomial": float(coordinates(monomial_output)[1].norm(dim=-1).max().detach()),
            "mean_detail_remote_signed_intervention": float(signed_difference.detach()),
            "mean_detail_remote_axis_control": float(axis_difference.detach()),
            "maximum_mean_change_beta_zero": float(zero_coupling_difference.detach()),
            "maximum_mean_change_beta_default": float(coupled_difference.detach()),
            "odd_shift_reverse_logdet_closure": float((shifted_ld + shifted_invld).abs().detach())}


def parameter_check():
    model = configured(.55)
    points = physical(torch.tensor([[.68, -.42], [1., .51]], dtype=DTYPE),
                      torch.tensor([[.61, -.19], [-.72, -.58]], dtype=DTYPE))
    base = torch.zeros_like(model.local.bias)
    tangent = torch.tensor([.31, -.58, .24], dtype=DTYPE)

    def evaluate(scala):
        result, ld = functional_call(model, {"local.bias": base + scala * tangent}, points)
        return torch.cat((result.flatten(), ld.reshape(1)))

    derivative = jacrev(evaluate)(base.new_zeros(()))
    step = base.new_tensor(1e-5)
    centered = (evaluate(step) - evaluate(-step)) / (2 * step)
    relative = (derivative - centered).abs().max()
    assert relative < 1e-9 and derivative.norm() > .05
    return {"local_parameter_gradient_error": float(relative.detach())}


def fixed_q_tail_check():
    results = {}
    for beta in (-1., .55):
        model = configured(beta)
        reports = {}
        q = torch.tensor([[.32, .42], [.58, -.37]], dtype=DTYPE)
        for scale in (1., 1e2, 1e4, 1e6):
            detail = scale * torch.tensor([[0, 1.], [1., 0]], dtype=DTYPE)
            half_energy = detail.square().sum(dim=-1) / 2
            h = (1 + (1 + beta) * half_energy) / (1 + half_energy)
            point = physical(q / h[..., None], detail)
            output, ld = model(point)
            back, ld_inverse = model.inverse(output)
            jac = jacrev(lambda v: model(v.reshape_as(point))[0].flatten())(point.flatten())
            norms = torch.linalg.svdvals(jac)
            errors = ((point - back).abs() / (1 + point.abs())).max()
            assert torch.isfinite(norms).all() and errors < 1e-12
            reports[str(scale)] = {"min_singular_value": float(norms.min().detach()),
                                   "max_singular_value": float(norms.max().detach()),
                                   "relative_cycle_error": float(errors.detach()),
                                   "logdet_cycle_error": float((ld + ld_inverse).abs().detach()),
                                   "physical_reconstruction_abs_error": float((point - back).abs().max().detach())}
        results[str(beta)] = reports
    return results


def main():
    torch.set_num_threads(1)
    result = {"ambient": full_audit(), "coherence": zero_detail_and_controls(),
              "parameters": parameter_check(), "fixed_q_tail": fixed_q_tail_check()}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
