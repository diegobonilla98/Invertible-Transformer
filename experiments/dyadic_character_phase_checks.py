import json
import math
from pathlib import Path

import numpy as np
import torch

from experiments.adaptive_hyperedge_phase_checks import audited_case, jacobian, max_error
from src.candidates.dyadic_character_phase import DyadicCharacterPhase
from src.evaluators.mathematics import directional_check


OUTPUT = Path(__file__).parent / "results" / "dyadic_character_phase_checks.json"
SEED = 64251


def model(**parameters):
    chart = DyadicCharacterPhase(width=5, **parameters).double()
    with torch.no_grad():
        chart.project.weight.normal_(std=0.8)
        chart.project.bias.normal_(std=0.3)
        chart.readout.weight.normal_(std=0.6)
        chart.readout.bias.copy_(torch.tensor((0.6, -0.5), dtype=torch.float64))
    return chart


def descriptor(left, right):
    difference = left - right
    return np.array((left, right, left * right, difference, difference**2, 0.5 * (left + right)))


def reference(chart, state, direction):
    x = state.numpy().reshape(-1, 2)
    complex_x = x[:, 0] + 1j * x[:, 1]
    planes = len(complex_x)
    ordering = np.arange(planes)
    if chart.geometry == "banked":
        half = planes // 2
        ordering[:2 * half] = np.stack((np.arange(half), np.arange(half, 2 * half)), axis=-1).reshape(-1)
    z = complex_x[ordering]
    radius = abs(z)
    energy = radius**2 / (1 + radius**2)
    rows, descriptors, tags = [], [], []
    for level in range(1, planes.bit_length()):
        span = 2**level
        if chart.max_interval is not None and span > chart.max_interval:
            break
        for start in range(0, planes - span + 1, span):
            mid, end = start + span // 2, start + span
            row = np.zeros(planes)
            row[start:mid], row[mid:end] = 1, -1
            rows.append(row)
            descriptors.append(descriptor(energy[start:mid].mean(), energy[mid:end].mean()))
            tags.append((math.log(span) / max(math.log(planes), math.log(2)), 0.0))
    if chart.include_global and (chart.max_interval is None or planes <= chart.max_interval):
        rows.append(np.ones(planes))
        left, right = np.array_split(energy, 2)
        descriptors.append(descriptor(left.mean(), right.mean() if len(right) else left.mean()))
        tags.append((math.log(planes) / max(math.log(planes), math.log(2)), 1.0))
    matrix, features = np.stack(rows), np.stack(descriptors)
    if chart.positional:
        positions = (2 * math.pi / len(rows)) * (np.arange(len(rows)) + 0.5)
        harmonic = np.stack((np.sin(positions), np.cos(positions), np.sin(2 * positions), np.cos(2 * positions)), axis=-1)
        features = np.concatenate((features, harmonic, np.array(tags)), axis=-1)
    parameters = {name: value.detach().numpy() for name, value in chart.named_parameters()}
    project = np.tanh(parameters["project.weight"]) / math.sqrt(features.shape[-1])
    projections = np.tanh(features @ project.T + np.tanh(parameters["project.bias"]))
    local, query, key, value = np.split(projections, 4, axis=-1)
    if chart.context == "factored":
        query = query / np.sqrt(0.25 + (query**2).sum(-1, keepdims=True))
        key = key / np.sqrt(0.25 + (key**2).sum(-1, keepdims=True))
        weights = 1 + 0.8 * (query @ key.T)
        context = (weights / weights.sum(-1, keepdims=True)) @ value
    elif chart.context == "mean":
        context = np.broadcast_to((query + key + value).mean(axis=-2, keepdims=True) / 3, value.shape)
    else:
        context = (query + key + value) / 3
    readout = np.tanh(parameters["readout.weight"]) * (chart.readout_scale / math.sqrt(2 * chart.width))
    raw = np.concatenate((local, context), axis=-1) @ readout.T + np.tanh(parameters["readout.bias"])
    n = (matrix**2).sum(axis=-1)
    assert np.array_equal(matrix @ matrix.T, np.diag(n))
    a = abs(matrix) @ (radius**2) / n
    b = abs(matrix) @ (radius**-2) / n
    if chart.guard_exponent is None:
        guard = 4 / (b * (1 + a)**2)
    else:
        guard = (4 / ((1 + a) * (1 + b)))**chart.guard_exponent
    center = direction * chart.limit * guard * (raw[:, 0] + 1j * raw[:, 1]) / np.sqrt(1 + (raw**2).sum(axis=-1))
    character = np.exp(1j * (matrix @ np.angle(z)))
    offset = np.conj(center) * character
    moved = z * np.exp(-2j * matrix.T @ (np.angle(1 + offset) / n))
    output = np.empty_like(complex_x)
    output[ordering] = moved
    logdet = (np.log1p(-abs(center)**2) - 2 * np.log(abs(1 + offset))).sum()
    return torch.from_numpy(np.stack((output.real, output.imag), axis=-1).reshape(state.shape)), logdet, guard


def full_audit():
    records = []
    trials = ((1, 2, "dyadic", True, True, "factored", None), (2, 2, "dyadic", True, True, "factored", None),
              (5, 2, "dyadic", True, True, "factored", None), (3, 6, "banked", True, True, "factored", None),
              (7, 4, "banked", False, True, "mean", None), (5, 6, "dyadic", False, False, "local", None),
              (32, 4, "dyadic", True, True, "factored", None), (65, 4, "banked", True, True, "factored", None),
              (13, 4, "dyadic", True, True, "factored", 7), (5, 2, "banked", True, True, "factored", 5))
    variants = [(*trial, None) for trial in trials] + [(33, 2, "dyadic", True, True, "factored", None, 0.6)]
    for tokens, features, geometry, positions, global_head, context, cap, exponent in variants:
        chart = model(geometry=geometry, positional=positions, include_global=global_head,
                      context=context, max_interval=cap, guard_exponent=exponent)
        x, y = (torch.randn(tokens, features, dtype=torch.float64) for _ in range(2))
        observations = audited_case(chart, x, y)
        for name, state, direction, transform in (("forward", x, 1, chart), ("inverse", y, -1, chart.inverse)):
            expected, expected_ld, expected_guard = reference(chart, state, direction)
            actual, ld = transform(state)
            error = max(max_error(expected, actual), abs(float(ld.detach()) - expected_ld))
            assert error < 1e-12
            observations[name + "_dense_error"] = error
            guards = chart.radius_guards(state)
            assert max_error(guards, torch.from_numpy(expected_guard)) < 1e-12
            spans = chart.head_spans(state.numel() // 2)
            assert len(spans) == len(guards) and (cap is None or all(span <= cap for span in spans))
        directional = [directional_check(chart, state, direction) for direction, state in ((1, x), (-1, y))]
        assert max(error for check in directional for error in check.values()) < 2e-7
        records.append({"shape": [tokens, features], "geometry": geometry, "spans": spans, "max_interval": cap,
                        "guard_exponent": exponent, "context": context, "ambient": observations, "directional": directional})
    return records


def context_and_zeros():
    chart = model()
    state, independent = (torch.randn(7, 2, dtype=torch.float64) for _ in range(2))
    state[4] = 0
    at_zero = audited_case(chart, state, independent)
    zero_columns = max_error(jacobian(chart, state)[:, 8:10], torch.eye(14, dtype=state.dtype)[:, 8:10])
    all_zero = audited_case(chart, torch.zeros_like(state), independent)
    dormant = max_error(chart(state)[0][-1], state[-1])
    assert zero_columns < 1e-12 and dormant == 0
    chart_state = state.clone()
    chart_state[4] = torch.tensor((0.3, -0.8), dtype=state.dtype)
    phase_rotation = chart_state.clone()
    phase_rotation[-1] = torch.stack((-chart_state[-1, 1], chart_state[-1, 0]))
    phase_effect = max_error(chart(chart_state)[0][0], chart(phase_rotation)[0][0])
    chart = model(include_global=False)
    remote_energy = chart_state.clone()
    remote_energy[4] *= 3
    radial_effect = max_error(chart(chart_state)[0][0], chart(remote_energy)[0][0])
    assert min(phase_effect, radial_effect) > 1e-7
    dormant_identity = DyadicCharacterPhase(include_global=False).double()(torch.ones(1, 2, dtype=torch.float64))
    assert torch.equal(dormant_identity[0], torch.ones(1, 2, dtype=torch.float64))
    capped = model(max_interval=1)
    assert torch.equal(capped(state)[0], state) and capped.radius_guards(state).numel() == 0
    assert capped.head_spans(1) == (1,) and capped.head_spans(7) == ()
    return {"isolated_zero": at_zero, "all_zero": all_zero, "zero_columns_error": zero_columns,
            "remote_phase_effect": phase_effect, "remote_radial_attention_effect": radial_effect}


def precision_and_batches():
    chart = model(geometry="banked")
    base = torch.randn(4, 3, 17, 6, dtype=torch.float64).transpose(0, 1)
    precision = []
    for dtype, tolerance in ((torch.float64, 1e-12), (torch.float32, 3e-6),
                             (torch.float16, 0.003), (torch.bfloat16, 0.025)):
        x = base.to(dtype)
        y, logdet = chart(x)
        rebuilt, ild = chart.inverse(y)
        assert y.dtype == dtype and y.shape == x.shape and logdet.shape == x.shape[:-2]
        error = max_error(rebuilt, x)
        assert error <= tolerance
        precision.append({"dtype": str(dtype), "roundtrip": error, "logdet_closure": max_error(logdet, -ild)})
    empty, empty_ld = chart(torch.empty(0, 7, 2, dtype=torch.float64))
    assert empty.shape == (0, 7, 2) and empty_ld.shape == (0,)
    extremes = []
    for trial in (chart, model(geometry="banked", guard_exponent=0.51)):
        for scale in (1e-200, 1e200, 1e-310):
            state = torch.randn(17, 2, dtype=torch.float64)
            state[1] = scale
            state.requires_grad_(True)
            mapped, ld = trial(state)
            rebuilt, ild = trial.inverse(mapped)
            gradient = torch.autograd.grad(mapped.sum() + ld, state)[0]
            relative = ((rebuilt - state) / state.abs().clamp_min(1)).abs().max().item()
            finite = all(bool(item.isfinite().all()) for item in (mapped, ld, ild, gradient))
            assert relative < 2e-12 and finite, (trial.guard_exponent, scale, relative, finite)
            extremes.append({"guard_exponent": trial.guard_exponent, "scale": scale, "relative_roundtrip": relative,
                             "logdet_closure": float((ld + ild).abs().detach())})
    return {"batch_precisions": precision, "extremes": extremes}


def run():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    result = {"seed": SEED, "device": "cpu", "torch": torch.__version__, "closure": full_audit(),
              "zeros_and_context": context_and_zeros(), "floating_point": precision_and_batches()}
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    run()
