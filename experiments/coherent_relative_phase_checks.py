import json
import math
from pathlib import Path

import torch
from torch.func import jacrev

from src.candidates.coherent_phase_ordered import CoherentOrderedPhaseWindowTransport
from src.candidates.coherent_relative_phase import CoherentRelativePhaseWindowTransport, relative_detail_edge
from src.candidates.edge import RelativePhaseOracle


DTYPE = torch.float64
OUTPUT = Path(__file__).parent / "results" / "coherent_relative_phase_checks.json"


def oracle_edge(left, right, center, direction, order):
    a = torch.complex(*left.unbind(dim=-1))
    b = torch.complex(*right.unbind(dim=-1))
    c = torch.complex(*center.unbind(dim=-1))
    left_norm = torch.hypot(a.abs(), torch.ones_like(a.real))
    right_norm = torch.hypot(b.abs(), torch.ones_like(b.real))
    coordinate = ((a.conj() / left_norm) * (b / right_norm) / left_norm).pow(order)
    offset = direction * c * coordinate
    phase = (2 / order) * (1 + offset).angle()
    left_out = a * torch.exp(1j * phase * (right_norm / (left_norm + right_norm)))
    right_out = b * torch.exp(-1j * phase * (left_norm / (left_norm + right_norm)))
    logdet = (1 - offset.abs().square()).log() - 2 * (1 + offset).abs().log()
    return torch.stack((left_out.real, left_out.imag), dim=-1), torch.stack((right_out.real, right_out.imag), dim=-1), logdet


def primitive_check():
    cases = (
        ("interior", [[.7, -.54], [1.01, .62]], [.88, -.41]),
        ("left_zero", [[0, 0], [1., -2.]], [.91, -.69]),
        ("right_zero", [[.63, -.93], [0, 0]], [.79, .64]),
        ("both_zero", [[0, 0], [0, 0]], [.66, -.71]),
        ("pole", [[1., 0], [-1e4, .005]], [1.9995, 0]),
    )
    results = {}
    for order in (1, 2):
        rows = []
        for label, pair, coefficient in cases:
            point = torch.tensor(pair, dtype=DTYPE)
            center = torch.tensor(coefficient, dtype=DTYPE)
            for direction in (1, -1):
                def apply(values, sign=direction):
                    left, right, ld = relative_detail_edge(values[0], values[1], center, sign, order=order)
                    return torch.stack((left, right)), ld

                mapped, ld = apply(point)
                recovered, reverse_ld = apply(mapped, -direction)
                expected_left, expected_right, expected_ld = oracle_edge(*point, center, direction, order)
                jac = jacrev(lambda v: apply(v.reshape_as(point))[0].flatten())(point.flatten())
                dual = jacrev(lambda v: apply(v.reshape_as(point), -direction)[0].flatten())(mapped.flatten())
                sign, exact_ld = torch.linalg.slogdet(jac)
                assert sign == 1
                relative_ref = ((mapped - torch.stack((expected_left, expected_right))).abs() /
                                (1 + mapped.abs())).max()
                relative_closure = ((point - recovered).abs() / (1 + point.abs())).max()
                rows.append(torch.stack((relative_closure, (ld + reverse_ld).abs(), relative_ref,
                                         (ld - expected_ld).abs(), (ld - exact_ld).abs(),
                                         (dual @ jac - torch.eye(point.numel(), dtype=DTYPE)).abs().max())))
                if label != "pole":
                    assert rows[-1].max() < 5e-14
        errors = torch.stack(rows).amax(dim=0)
        assert errors.max() < 1e-8
        names = ("closure", "logdet_closure", "independent_reference", "independent_reference_logdet",
                 "full_ad_error", "jacobian_product")
        results[str(order)] = {name: float(error) for name, error in zip(names, errors)}
    original = RelativePhaseOracle(2, strength=.91, balanced=True, topology="adjacent").double()
    point = torch.tensor([[.21, -.91], [.68, 1.65], [-.81, .39], [1.1, -.83]], dtype=DTYPE)
    left, right, ld = relative_detail_edge(point[::2], point[1::2], torch.tensor([.91, 0], dtype=DTYPE), 1)
    result = torch.stack((left, right), dim=-2).flatten(-3, -2)
    expected, expected_ld = original(point)
    assert (result - expected).abs().max() < 1e-14 and (ld.sum() - expected_ld).abs() < 1e-14
    results["existing_edge_agreement"] = {"state_error": float((result - expected).abs().max()),
                                          "logdet_error": float((ld.sum() - expected_ld).abs())}
    return results


def coords(state):
    a, b = state.unflatten(-2, (state.shape[-2] // 2, 2)).unbind(-2)
    return (a + b) / math.sqrt(2), (a - b) / math.sqrt(2)


def assemble(mean, detail):
    return torch.stack((mean + detail, mean - detail), dim=-2).flatten(-3, -2) / math.sqrt(2)


def configured(model, seed):
    model = model.double()
    generator = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(.54 * torch.randn(parameter.shape, dtype=DTYPE, generator=generator))
        recipe = [.62, .51, -.51, .49, .62, -.55]
        model.local.bias.copy_(torch.tensor(recipe[:len(model.local.bias)], dtype=DTYPE))
    return model


def independent_reference(model, base, inputs, direction):
    if model.phase_mode == "marginal":
        return base(inputs) if direction == 1 else base.inverse(inputs)
    if direction == 1:
        inputs, old_ld = base(inputs)
    shift = model.shift
    state = inputs.roll(-shift, dims=-2) if shift else inputs
    paired = state.shape[-2] - state.shape[-2] % 2
    edge_ld = state.new_zeros(())
    if paired >= 4:
        mean, physical_detail = coords(state[:paired])
        detail = physical_detail / math.sqrt(model.detail_scale)
        energies = detail.square().sum(dim=-1) / 2
        _, _, signatures = model._mean_fields(mean, energies / (1 + energies))
        centers = model._parameters_at(signatures).tanh()[..., 2:4]
        offsets = model.edge_offsets if direction == 1 else model.edge_offsets[::-1]
        for offset in offsets:
            updated = list(detail.unbind(0))
            for index in range(offset, len(updated) - 1, 2):
                center = centers[index:index + 2].mean(dim=0)
                center = model.relative_limit * center / (1 + center.square().sum()).sqrt()
                updated[index], updated[index + 1], contribution = oracle_edge(
                    updated[index], updated[index + 1], center, direction, model.edge_order)
                edge_ld = edge_ld + contribution
            detail = torch.stack(updated)
        state = torch.cat((assemble(mean, detail * math.sqrt(model.detail_scale)), state[paired:]), dim=-2)
    output = state.roll(shift, dims=-2) if shift else state
    if direction == -1:
        output, old_ld = base.inverse(output)
    return output, old_ld + edge_ld


def complete_checks():
    generator = torch.Generator(device="cpu").manual_seed(519301)
    results = {}
    settings = (
        ("marginal", (0, 1), 1, "prefix_neighbor", "circular"),
        ("relative", (0, 1), 1, "prefix_neighbor", "circular"),
        ("relative", (1, 0), 2, "prefix", "circular"),
        ("joint", (1,), 1, "neighbor", "radial"),
    )
    for initial_seed, (mode, offsets, harmonic, order, antipodal) in enumerate(settings, start=9201):
        kwargs = {"width": 20, "detail_scale": .01, "independent_axes": True, "order": order,
                  "antipodal": antipodal, "shift": 1}
        flow = configured(CoherentRelativePhaseWindowTransport(phase_mode=mode, edge_offsets=offsets,
                                                               edge_order=harmonic, **kwargs), initial_seed)
        base = CoherentOrderedPhaseWindowTransport(detail_angle=mode in ("marginal", "joint"), **kwargs).double()
        base.load_state_dict(flow.state_dict())
        assert sum(parameter.numel() for parameter in flow.parameters()) * 2 == 2176
        rows = []
        for length in (1, 2, 3, 5, 8, 11, 16, 17):
            point = .48 * torch.randn((length, 2), dtype=DTYPE, generator=generator)
            if length > 4:
                point[2] = point[1]
            for direction in (1, -1):
                initial = point if direction == 1 else -.71 * point.flip(0)
                apply, reverse = (flow, flow.inverse) if direction == 1 else (flow.inverse, flow)
                mapped, ld = apply(initial)
                recovered, rld = reverse(mapped)
                reference, reference_ld = independent_reference(flow, base, initial, direction)
                if mode == "marginal":
                    assert torch.equal(mapped, reference) and ld == reference_ld
                jac = jacrev(lambda v: apply(v.reshape_as(initial))[0].flatten())(initial.flatten())
                dual = jacrev(lambda v: reverse(v.reshape_as(initial))[0].flatten())(mapped.flatten())
                sign, exact_ld = torch.linalg.slogdet(jac)
                assert sign == 1
                rows.append(torch.stack(((initial - recovered).abs().max(), (ld + rld).abs(),
                                         (mapped - reference).abs().max(), (ld - reference_ld).abs(), (ld - exact_ld).abs(),
                                         (dual @ jac - torch.eye(initial.numel(), dtype=DTYPE)).abs().max())))
        errors = torch.stack(rows).amax(dim=0).detach()
        assert errors.max() < 5e-13
        names = ("reconstruction", "logdet_closure", "separate_stage_reference", "reference_logdet", "full_ad_logdet",
                 "inverse_jacobian_defect")
        results[f"{mode},{offsets},{harmonic},{order},{antipodal}"] = {name: float(error)
                                                                     for name, error in zip(names, errors)}
    return results


def two_shift_fp32_smoke():
    generator = torch.Generator(device="cpu").manual_seed(885031)
    first, second = [CoherentRelativePhaseWindowTransport(shift=shift, width=20, detail_scale=.01, independent_axes=True,
                                                         order="prefix_neighbor") for shift in (0, 1)]
    assert sum(parameter.numel() for layer in (first, second) for parameter in layer.parameters()) == 2176
    state = .08 * torch.randn((8, 16, 2), generator=generator)
    direct, ld_first = first(state)
    direct, ld_second = second(direct)
    assert torch.equal(direct, state) and (ld_first + ld_second).eq(0).all()
    for index, layer in enumerate((first, second)):
        configured(layer, index + 3194).float()
    with torch.no_grad():
        direct, ld_first = first(state)
        direct, ld_second = second(direct)
        revived, ild_second = second.inverse(direct)
        revived, ild_first = first.inverse(revived)
        independent = -.7 * state.flip(-2)
        encoded, ex_second = second.inverse(independent)
        encoded, ex_first = first.inverse(encoded)
        replay, el_first = first(encoded)
        replay, el_second = second(replay)
        state_error = max((revived - state).abs().max(), (replay - independent).abs().max())
        determinant_error = max((ld_first + ld_second + ild_first + ild_second).abs().max(),
                                (ex_first + ex_second + el_first + el_second).abs().max())
        assert state_error < 2e-6 and determinant_error < 2e-5
    return {"both_state_closure": float(state_error), "both_logdet_closure": float(determinant_error),
            "exact_identity_start": True}


def density_witness():
    angles = 2 * math.pi * torch.arange(128, dtype=DTYPE) / 128
    u = torch.stack((angles.cos(), angles.sin()), dim=-1)
    radius_left, radius_right = 1.05, .83
    center = torch.tensor([.93, .32], dtype=DTYPE)
    left = radius_left * u[:, None, :].expand(128, 128, 2)
    right = radius_right * u[None, :, :].expand(128, 128, 2)
    rows = {}
    for order in (1, 2):
        a, b, ld = relative_detail_edge(left, right, center, 1, order=order)
        a = torch.complex(*a.unbind(dim=-1)) / radius_left
        b = torch.complex(*b.unbind(dim=-1)) / radius_right
        moment = (a * b.conj()).pow(order).mean()
        guard = (radius_left * radius_right / ((1 + radius_left**2) * math.sqrt(1 + radius_right**2)))**order
        expected = torch.complex(*center) * guard
        product_kl = -(1 - expected.abs().square()).log()
        assert (expected - moment).abs() < 2e-14 and (ld.mean() + product_kl).abs() < 2e-14
        assert max(a.mean().abs(), b.mean().abs(), a.square().mean().abs(), b.square().mean().abs()) < 2e-14
        rows[str(order)] = {"relative_moment_magnitude": float(moment.abs()),
                            "max_individual_moment_magnitude": float(max(a.mean().abs(), b.mean().abs())),
                            "kl_to_best_independent_angular_density": float(product_kl)}
    return rows


def main():
    torch.set_num_threads(1)
    result = {"primitive": primitive_check(), "full_flow": complete_checks(), "wide_fp32": two_shift_fp32_smoke(),
              "synthetic_phase_dependence": density_witness()}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
