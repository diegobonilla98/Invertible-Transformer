import json
import math
from pathlib import Path

import numpy as np
import torch

from experiments.adaptive_hyperedge_phase_checks import audited_case, jacobian, max_error
from src.candidates.adaptive_overlap_cycle_phase import AdaptiveOverlapCyclePhase, solve_weighted_cycle
from src.evaluators.mathematics import directional_check


OUTPUT = Path(__file__).parent / "results" / "adaptive_overlap_cycle_checks.json"
SEED = 64791


def pattern(vertices):
    matrix = np.zeros((vertices, 2 * vertices))
    for i in range(vertices):
        matrix[i, 2 * i:2 * i + 2] += 1
        matrix[(i + 1) % vertices, 2 * i:2 * i + 2] += (1, -1)
    return matrix


def dense_system(plus, minus, mass):
    result = np.diag(mass)
    for i, (p, m) in enumerate(zip(plus, minus, strict=True)):
        j = (i + 1) % len(plus)
        result[i, i] += p + m
        result[j, j] += p + m
        result[i, j] += p - m
        result[j, i] += p - m
    return result


def solver_audit():
    generator = np.random.default_rng(SEED + 100)
    records = []
    for length in (2, 3, 4, 5, 6, 9, 17, 31, 32, 63, 128):
        arrays = generator.uniform(-3, 3, size=(3, 4, length))
        plus, minus, mass, rhs = np.moveaxis(arrays, 1, 0)
        solution = solve_weighted_cycle(*(torch.from_numpy(a) for a in (plus, minus, mass, rhs))).numpy()
        expected = np.stack([np.linalg.solve(dense_system(np.exp(p), np.exp(m), np.exp(l)), np.exp(l) * r)
                             for p, m, l, r in zip(plus, minus, mass, rhs, strict=True)])
        error = float(abs(solution - expected).max())
        assert error < 9e-14
        assert np.all(abs(solution).max(-1) <= abs(rhs).max(-1) + 1e-13)
        records.append({"heads": length, "dense_solution_max_error": error})
    length = 8
    variables = [torch.randn(length, dtype=torch.float64, requires_grad=True) for _ in range(4)]
    with torch.no_grad():
        variables[0][0] = variables[1][0]
    plus, minus, mass, rhs = variables
    reference = torch.diag(mass.exp())
    character_matrix = torch.from_numpy(pattern(length))
    reference = reference + (character_matrix * torch.stack((plus.exp(), minus.exp()), -1).flatten()) @ character_matrix.T
    target = torch.linalg.solve(reference, mass.exp() * rhs)
    candidate = solve_weighted_cycle(*variables)
    probe = torch.randn_like(candidate)
    expected_derivatives = torch.autograd.grad((probe * target).sum(), variables)
    actual_derivatives = torch.autograd.grad((probe * candidate).sum(), variables)
    derivatives = [max_error(a, b) for a, b in zip(expected_derivatives, actual_derivatives, strict=True)]
    assert max(derivatives) < 2e-13
    return {"dense": records, "derivative_errors": derivatives}


def extreme_solver():
    results = []
    for length in (2, 4, 8, 24, 126):
        for contrast in (50.0, 300.0, 1500.0):
            positive = torch.zeros(length, dtype=torch.float64, requires_grad=True)
            negative = torch.full((length,), -contrast, dtype=positive.dtype, requires_grad=True)
            update = (1 - 2 * (torch.arange(length) % 2)).to(positive.dtype)
            log_total = torch.logaddexp(positive, negative)
            log_mass = math.log(4) + positive + negative - log_total
            solution = solve_weighted_cycle(2 * positive - log_total, 2 * negative - log_total, log_mass, update)
            expected = update * torch.sigmoid(positive.detach() - negative.detach())
            gradient = torch.autograd.grad(solution.square().sum(), (positive, negative))
            error = max_error(expected, solution)
            assert error < 2e-12 and all(bool(g.isfinite().all()) for g in gradient)
            results.append({"heads": length, "log_weight_ratio": contrast, "absolute_error": error})
    return results


def make_chart(**keywords):
    chart = AdaptiveOverlapCyclePhase(width=5, **keywords).double()
    with torch.no_grad():
        chart.project.weight.normal_(std=0.8)
        chart.project.bias.normal_(std=0.3)
        chart.readout.weight.normal_(std=0.7)
        chart.readout.bias.copy_(torch.tensor((0.6, -0.5), dtype=torch.float64))
    return chart


def dense_chart(chart, inputs, direction, static_lift=False):
    array = inputs.numpy().reshape(-1, 2)
    planes = array[:, 0] + 1j * array[:, 1]
    count = len(planes) // 2
    reflection = np.where(np.arange(count) % 2, -1, 1)
    if chart.geometry == "banked":
        second_bank = planes[count:2 * count]
        reflected = np.where(reflection < 0, np.conj(second_bank), second_bank)
        edges = np.stack((reflected, planes[:count]), axis=-1)
    else:
        edges = planes[:2 * count].reshape(count, 2)
    stride = 1
    if chart.geometry == "far":
        stride = max(1, count // 3)
        while math.gcd(stride, count) != 1:
            stride += 1
        edges = edges[stride * np.arange(count) % count]
    z = edges.reshape(-1)
    radius = abs(z)
    energy = (radius**2 / (1 + radius**2)).reshape(count, 2)
    descriptor = np.concatenate((energy, np.roll(energy, 1, axis=0)), axis=-1)
    with torch.no_grad():
        if stride != 1:
            inverse_stride = pow(stride, -1, count)
            regular = descriptor[inverse_stride * np.arange(count) % count]
            center = chart._center(torch.from_numpy(regular)).numpy()[stride * np.arange(count) % count]
        else:
            center = chart._center(torch.from_numpy(descriptor)).numpy()
    center = direction * (center[:, 0] + 1j * center[:, 1])
    k = pattern(count)
    weight = (chart.floor**2 + radius**2)**-1
    positive, negative = weight.reshape(count, 2).T
    pair_mass = 2 * positive * negative / (positive + negative)
    mass = pair_mass + np.roll(pair_mass, 1)
    diagonal = abs(k) @ weight
    guard = mass / (mass + chart.damping) * np.sqrt(mass / diagonal)
    amplitude = center * guard * np.prod(np.where(abs(k) > 0, radius * np.sqrt(weight), 1), axis=-1)
    phase = np.exp(1j * (k @ np.angle(z)))
    offset = np.conj(amplitude) * phase
    angle = -2 * np.angle(1 + offset)
    lookup = np.linalg.solve((k * weight) @ k.T, angle)
    shifts = weight * (k.T @ lookup)
    fixed_lift = k.T @ (angle / 4)
    assert np.max(abs(k @ shifts - angle)) < 3e-13
    assert np.max(abs(k @ fixed_lift - angle)) < 3e-13
    rotation = fixed_lift if static_lift else shifts
    moved = (z * np.exp(1j * rotation)).reshape(count, 2)
    if stride != 1:
        moved = moved[pow(stride, -1, count) * np.arange(count) % count]
    if chart.geometry == "banked":
        before, after = moved.T
        moved = np.concatenate((after, np.where(reflection < 0, np.conj(before), before)))
    output = np.concatenate((moved.flatten(), planes[2 * count:]))
    logdet = (np.log1p(-abs(amplitude)**2) - 2 * np.log(abs(1 + offset))).sum()
    return torch.from_numpy(np.stack((output.real, output.imag), axis=-1).reshape(inputs.shape)), logdet, float(abs(shifts - fixed_lift).max())


def ambient():
    records = []
    trials = ((4, 2, "adjacent"), (5, 2, "banked"), (6, 2, "banked"), (15, 2, "far"),
              (9, 4, "far"), (13, 4, "adjacent"), (128, 2, "banked"))
    for tokens, features, geometry in trials:
        chart = make_chart(geometry=geometry)
        x, y = (torch.randn(tokens, features, dtype=torch.float64) for _ in range(2))
        result = audited_case(chart, x, y)
        for label, sequence, direction, transform in (("forward", x, 1, chart), ("inverse", y, -1, chart.inverse)):
            expected, expected_ld, allocation_difference = dense_chart(chart, sequence, direction)
            actual, ld = transform(sequence)
            error = max(max_error(expected, actual), abs(float(ld.detach()) - expected_ld))
            assert error < 3e-12
            result[label + "_dense_error"] = error
            result[label + "_fixed_lift_difference"] = allocation_difference
        differences = [directional_check(chart, state, direction) for state, direction in ((x, 1), (y, -1))]
        assert max(item for row in differences for item in row.values()) < 2e-7
        records.append({"shape": [tokens, features], "geometry": geometry, "checks": result, "directional": differences})
    chart = make_chart(geometry="banked")
    x, y = (torch.randn(16, 2, dtype=torch.float64) for _ in range(2))
    x[2] = 0
    x[9] = 0
    return {"trials": records, "multiple_zero_planes": audited_case(chart, x, y),
            "all_zero_planes": audited_case(chart, torch.zeros_like(x), y)}


def tight_tangent_example():
    count = 8
    signs = np.where(np.arange(count) % 2, -1, 1)
    k = pattern(count)
    values = []
    for epsilon in (0.1, 0.01, 1e-3, 1e-4, 1e-5):
        radii = np.tile((epsilon, 1), count)
        shifted = k / radii
        cov = shifted @ shifted.T
        naive_j = shifted.T @ np.linalg.solve(cov, 0.2 * signs[:, None] * shifted)
        exact = 0.2 / epsilon
        measured = float(np.linalg.norm(naive_j, ord=2))
        assert abs(measured / exact - 1) < 5e-5
        values.append({"small_radius": epsilon, "jacobian_correction_norm": measured, "exact": exact})
    return values


def distant_angular_effect():
    count = 10
    chart = constant_center()
    amplitude_base = float(chart._center(torch.zeros(count, 4, dtype=torch.float64))[0, 0].detach())
    radii = np.tile((1, 2), count)
    weight = 1 / (chart.floor**2 + radii**2)
    positive, negative = weight[:2]
    mass = 4 * (positive * negative) / (positive + negative)
    diagonal = 2 * (positive + negative)
    amplitude = amplitude_base * mass / (mass + chart.damping) * math.sqrt(mass / diagonal) * np.prod((radii[:2] * np.sqrt(weight[:2]))**2)
    phases = np.full(count, math.acos(-amplitude))
    phases[0] = math.pi
    angle = torch.from_numpy(pattern(count).T @ (phases / 4))
    unit = torch.stack((angle.cos(), angle.sin()), dim=-1)
    x = unit * torch.from_numpy(radii).unsqueeze(-1)
    direction = torch.zeros_like(x)
    direction[0] = torch.stack((-unit[0, 1], unit[0, 0]))
    product = (jacobian(chart, x) @ direction.flatten()).reshape(count, 2, 2)
    block_norms = torch.linalg.vector_norm(product.flatten(-2), dim=-1)
    distant = float(block_norms[count // 2])
    assert distant > 1e-5
    return {"heads": count, "active_character_amplitude": amplitude,
            "edge_response_norms": block_norms.tolist(), "distance_five_response_norm": distant}


def constant_center():
    chart = AdaptiveOverlapCyclePhase(geometry="adjacent", positional=False, context="local").double()
    with torch.no_grad():
        chart.readout.bias[0] = 0.7
    return chart


def unit_character(values, coefficients):
    phase = torch.atan2(values[..., 1], values[..., 0])
    return torch.exp(1j * (phase @ coefficients))


@torch.no_grad()
def fixed_lift_separation():
    count = 8
    rows = torch.from_numpy(pattern(count))
    gauge = torch.zeros(2 * count, dtype=torch.float64)
    gauge[:2] = 1
    gauge[-2:] = torch.tensor((-1.0, 1.0), dtype=gauge.dtype)
    assert torch.all(rows @ gauge == 0)
    chart = constant_center()
    phase = 2 * math.pi * torch.rand(256, 2 * count, dtype=gauge.dtype)
    radius = torch.ones_like(phase)
    radius[:, 0] = 0.3 + 0.35 * torch.rand(len(phase), dtype=gauge.dtype)
    state = radius.unsqueeze(-1) * torch.stack((phase.cos(), phase.sin()), dim=-1)
    target, logdet = chart(state)
    control, control_ld, _ = zip(*(dense_chart(chart, item, 1, static_lift=True) for item in state), strict=True)
    control = torch.stack(control)
    control_ld = torch.tensor(control_ld, dtype=logdet.dtype)
    discrepancy = (unit_character(target, gauge) - unit_character(state, gauge)).abs()
    bound = discrepancy / (gauge.square() / radius.square()).sum(dim=-1).sqrt()
    actual = torch.linalg.vector_norm((target - control).flatten(-2), dim=-1)
    retained = max_error(unit_character(control, gauge), unit_character(state, gauge))
    density = max_error(logdet, control_ld)
    quotient = max_error(unit_character(target, rows.T), unit_character(control, rows.T))
    assert torch.all(actual + 1e-14 >= bound)
    assert max(retained, density, quotient) < 1e-12 and float(bound.mean()) > 1e-3

    first_rows = torch.from_numpy(pattern(2))
    angle = first_rows.T @ torch.full((2,), math.pi / 8, dtype=gauge.dtype)
    radii = torch.tensor((0.4, 1, 2, 1), dtype=gauge.dtype)
    sequence = radii.unsqueeze(-1) * torch.stack((angle.cos(), angle.sin()), dim=-1)
    first_adaptive, ld_a = chart(sequence)
    first_static, ld_s, _ = dense_chart(chart, sequence, 1, static_lift=True)
    permutation = torch.tensor((0, 2, 1, 3))
    _, next_a = chart(first_adaptive[permutation])
    _, next_s = chart(first_static[permutation])
    density_difference = abs(float(ld_a + next_a - ld_s - next_s))
    assert density_difference > 1e-3
    return {"inputs": len(state), "heads": count, "matched_head_quotient_error": quotient,
            "matched_one_layer_logdet_error": density, "fixed_gauge_error": retained,
            "supervised_floor_mean": float(bound.mean()), "supervised_floor_median": float(bound.median()),
            "quotient_exact_fixed_control_error_mean": float(actual.mean()),
            "changed_layout_two_layer_logdensity_difference_nats": density_difference}


def precision():
    chart = make_chart(geometry="banked")
    source = torch.randn(4, 3, 21, 4, dtype=torch.float64).transpose(0, 1)
    precisions = []
    for dtype, tolerance in ((torch.float64, 1e-12), (torch.float32, 5e-6), (torch.float16, 0.008), (torch.bfloat16, 0.04)):
        states = source.to(dtype)
        moved, ld = chart(states)
        restored, ild = chart.inverse(moved)
        assert moved.dtype == dtype and moved.shape == states.shape and ld.shape == states.shape[:-2]
        error = max_error(restored, states)
        assert error < tolerance
        precisions.append({"dtype": str(dtype), "roundtrip": error, "logdet_closure": max_error(ld, -ild)})
    extremes = []
    for scale in (1e-310, 1e-200, 1e200, 1e308):
        state = torch.randn(20, 2, dtype=torch.float64)
        state[1:12:2] = scale
        state.requires_grad_(True)
        mapped, ld = chart(state)
        restored, ild = chart.inverse(mapped)
        output = mapped / state.detach().abs().clamp_min(1)
        derivative = torch.autograd.grad(output.sum() + ld, state)[0]
        relative = ((restored - state) / state.abs().clamp_min(1)).abs().max().item()
        finite = [bool(item.isfinite().all()) for item in (mapped, ld, ild, derivative)]
        assert relative < 2e-12 and all(finite), (scale, relative, finite)
        extremes.append({"scale": scale, "relative_roundtrip": relative, "logdet_closure": float((ld + ild).abs().detach())})
    return {"batch_dtypes": precisions, "extreme_coordinates": extremes}


def run():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    result = {"seed": SEED, "device": "cpu", "torch": torch.__version__, "solve": solver_audit(),
              "extreme_direct_solve": extreme_solver(), "ambient": ambient(), "naive_counterexample": tight_tangent_example(),
              "distant_angular": distant_angular_effect(), "precision": precision(), "fixed_lift_separation": fixed_lift_separation()}
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    run()
