import json
import math
from pathlib import Path

import numpy as np
import torch

from experiments.adaptive_hyperedge_phase_checks import audited_case, jacobian, max_error
from src.candidates.adaptive_hadamard_hyperedge import AdaptiveHadamardHyperedge
from src.evaluators.mathematics import directional_check


OUTPUT = Path(__file__).parent / "results" / "adaptive_hadamard_hyperedge_checks.json"
SEED = 64169
DAMPING = 0.15


def create(heads, *, contextual=False):
    model = AdaptiveHadamardHyperedge(heads=heads, width=5, damping=DAMPING, positional=True,
                                      readout_scale=2.0).double()
    with torch.no_grad():
        model.base.normal_(std=0.65)
        if contextual:
            model.project.weight.normal_()
            model.project.bias.normal_(std=0.25)
            model.readout.weight.normal_()
    return model


def dense_characters(heads, width):
    matrix = np.ones((1, 1))
    while len(matrix) < heads:
        matrix = np.block([[matrix, matrix], [matrix, -matrix]])
    planes = np.arange(width)
    return matrix[:, planes % heads] * (1 - 2 * (planes % 2))


def unit_characters(z, matrix):
    unit = z / abs(z)
    return np.prod(np.where(matrix > 0, unit, np.conj(unit)), axis=-1)


def reference(x, gain, damping, direction):
    state = x.detach().numpy().reshape(-1, 2)
    z = state[:, 0] + 1j * state[:, 1]
    matrix = dense_characters(len(gain), len(z))
    r = abs(z)
    weighted = matrix * r**-2
    gram = matrix @ weighted.T
    allocation = np.linalg.solve(gram, weighted).T
    chi = len(gain) / math.sqrt(np.trace(gram) * np.trace(np.linalg.inv(gram)))
    g = 1 / (1 + damping * (np.mean(r**2) + np.mean(r**-1)))
    amplitude = direction * gain * g * chi
    q = unit_characters(z, matrix)
    factor = 1 + np.conj(amplitude) * q
    output = z * np.exp(-2j * (allocation @ np.angle(factor)))
    ld = (np.log1p(-abs(amplitude)**2) - 2 * np.log(abs(factor))).sum()
    return torch.from_numpy(np.stack((output.real, output.imag), axis=-1)).reshape_as(x), ld, q, amplitude


def dense_agreement():
    cases = []
    for heads, planes in [(2, 2), (2, 16), (2, 256), (4, 4), (4, 17), (4, 256)]:
        model = create(heads)
        x, y = (torch.randn(planes, 2, dtype=torch.float64) for _ in range(2))
        observations = audited_case(model, x, y)
        with torch.no_grad():
            base = torch.complex(*model.base.unbind(dim=-1)).numpy()
            gain = model.limit * base / np.sqrt(1 + abs(base)**2)
            for name, state, direction, transform in (("forward", x, 1, model), ("inverse", y, -1, model.inverse)):
                expected, expected_ld, _, _ = reference(state, gain, model.damping, direction)
                state_hat, ld = transform(state)
                error = max(max_error(state_hat, expected), abs(float(ld) - expected_ld))
                assert error < 1e-12
                observations[name + "_dense_reference_error"] = error
        checks = [directional_check(model, x), directional_check(model, y, -1)]
        assert max(error for check in checks for error in check.values()) < 2e-6
        cases.append({"heads": heads, "planes": planes, "audit": observations, "directional_checks": checks})
    return cases


@torch.no_grad()
def quotient_separation():
    rows = []
    for heads in (2, 4):
        x = torch.randn(25, 2, dtype=torch.float64)
        model = create(heads)
        matrix = dense_characters(heads, x.shape[-2])
        for head in range(heads):
            model.base.zero_()
            model.base[head] = torch.tensor([0.75, -0.55], dtype=torch.float64)
            base = torch.complex(*model.base.unbind(dim=-1)).numpy()
            gain = model.limit * base / np.sqrt(1 + abs(base)**2)
            _, _, q, amp = reference(x, gain, model.damping, 1)
            result, _ = model(x)
            state = result.numpy()
            observed = unit_characters(state[:, 0] + 1j * state[:, 1], matrix)
            target = (q + amp) / (1 + np.conj(amp) * q)
            error = float(abs(observed - target).max())
            mask = np.arange(heads) != head
            independence_error = float(abs(observed[mask] - q[mask]).max())
            moved = int(((result - x).abs().amax(dim=-1) > 1e-8).sum())
            assert error < 1e-12 and moved == len(x) and abs(observed[head] - q[head]) > 1e-3
            rows.append({"heads": heads, "active_head": head, "planes": len(x), "planes_moved": moved,
                         "expected_head_error": error, "unchanged_character_error": independence_error})
    return rows


def zero_and_precision():
    model = create(4, contextual=True)
    x, y = (torch.randn(7, 4, dtype=torch.float64) for _ in range(2))
    dynamic = audited_case(model, x, y)
    directional = [directional_check(model, state, direction) for direction, state in ((1, x), (-1, y))]
    assert max(error for check in directional for error in check.values()) < 2e-6
    batched = torch.stack((x, y)).repeat(3, 1, 1, 1).transpose(0, 1)
    transformed, determinant = model(batched)
    assert transformed.shape == batched.shape and determinant.shape == batched.shape[:-2]
    batch_error = max_error(model.inverse(transformed)[0], batched)
    assert batch_error < 1e-12

    tied = x.clone()
    tied[0, :2].zero_()
    tied[3, 2:].zero_()
    tied_state, tied_ld = model(tied)
    tied_grad = jacobian(model, tied)
    assert torch.equal(tied, tied_state) and tied_ld == 0
    assert torch.equal(tied_grad, torch.eye(x.numel(), dtype=tied_grad.dtype))
    near_zero = []
    for r in (1e-2, 1e-4, 1e-8, 1e-100, 1e-200):
        example = x.clone()
        example[0, :2] = torch.tensor([r, -2 * r], dtype=torch.float64)
        state, ld = model(example)
        backward, ild = model.inverse(state)
        identity = torch.eye(x.numel(), dtype=example.dtype)
        matrix = jacobian(model, example)
        assert state.isfinite().all() and ld.isfinite() and matrix.isfinite().all()
        guard, chi = model.radius_guards(example)
        near_zero.append({"radius_scale": r, "guard": float(guard), "chi": float(chi),
                          "ordinary_displacement": max_error(state, example),
                          "ambient_identity_error": max_error(matrix, identity),
                          "roundtrip": max_error(backward, example), "logdet_closure": float((ld + ild).detach().abs())})
    assert near_zero[-1]["ambient_identity_error"] < 1e-12
    extreme = x.clone()
    extreme[0, :2] = torch.tensor([1e-230, -2e-230], dtype=torch.float64)
    extreme[3, :2] = torch.tensor([1e200, -2e200], dtype=torch.float64)
    state, ld = model(extreme)
    recovered, ild = model.inverse(state)
    assert state.isfinite().all() and ld.isfinite() and ild.isfinite()
    extreme_error = float(((recovered - extreme) / extreme.abs().clamp_min(1)).detach().abs().max())
    extreme_closure = float((ld + ild).detach().abs())
    assert extreme_error < 1e-12
    low_precision = []
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        observed = x.to(dtype)
        state, ld = model(observed)
        recovered, ild = model.inverse(state)
        low_precision.append({"dtype": str(dtype), "roundtrip": max_error(observed, recovered),
                              "logdet_closure": float((ld + ild).detach().abs())})
    return {"contextual_ambient": dynamic, "batch_roundtrip": batch_error, "exact_zero_identity": True,
            "contextual_directional_checks": directional, "near_zero": near_zero, "low_precision": low_precision,
            "extreme_relative_roundtrip": extreme_error, "extreme_logdet_closure": extreme_closure}


@torch.no_grad()
def rayleigh_guards():
    entries = []
    for heads in (2, 4):
        model = create(heads)
        for planes in (16, 64, 256, 1024, 4096):
            n = 1024
            z = torch.randn(n, planes, 2, dtype=torch.float64)
            guard, chi = model.radius_guards(z)
            r = z.square().sum(-1).sqrt()
            mass = r.reciprocal().square().unflatten(-1, (planes // heads, heads)).sum(-2)
            exact = heads / (mass.sum(-1) * mass.reciprocal().sum(-1)).sqrt()
            assert max_error(chi, exact) < 1e-13
            entries.append({"heads": heads, "planes": planes, "samples": n, "guard_median": float(guard.median()),
                            "chi_median": float(chi.median()), "effective_guard_median": float((guard * chi).median())})
    result = {"cases": entries, "analytic_chi_limit": 1,
              "analytic_guard_limit": 1 / (1 + DAMPING * (math.sqrt(math.pi / 2) + 2))}
    return result


def audit_population():
    points = 33
    phase = np.exp(2j * np.pi * np.arange(points) / points)
    a, b, c, d = (phase.reshape(tuple(points if i == axis else 1 for i in range(4))) for axis in range(4))
    q0, q1 = a * b.conj() * c * d.conj(), a * b * c * d
    first, second = 0.21 + 0.04j, -0.15 + 0.08j

    def wrapped(unit, amplitude):
        return (1 - abs(amplitude)**2) / abs(1 - amplitude.conjugate() * unit)**2

    seen = wrapped(q0, first)
    target = seen * wrapped(q1, second)
    model = wrapped(q0, 0.13 - 0.01j)
    missed = -math.log1p(-abs(second)**2)
    model_kl = float((target * (np.log(target) - np.log(model))).mean())
    seen_kl = float((seen * (np.log(seen) - np.log(model))).mean())
    singleton_marginal_gap = max(float(abs(target.mean(axis=tuple(j for j in range(4) if j != i)) - 1).max())
                                 for i in range(4))
    subgroup_marginal_gap = float(abs(target.mean(axis=(1, 3)) - 1).max())
    assert abs(model_kl - seen_kl - missed) < 1e-12
    assert singleton_marginal_gap < 1e-12 and subgroup_marginal_gap > 1e-2
    return {"points_per_angle": points, "model_kl": model_kl, "seen_character_kl": seen_kl, "missed_character_kl": missed,
            "decomposition_error": abs(model_kl - seen_kl - missed),
            "single_phase_uniform_error": singleton_marginal_gap,
            "whole_subgroup_nonuniformity": subgroup_marginal_gap}


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    payload = {"seed": SEED, "device": "cpu", "torch": torch.__version__, "numpy": np.__version__,
               "ambient": dense_agreement(), "quotient_separation": quotient_separation(),
               "strata_and_precision": zero_and_precision(), "rayleigh": rayleigh_guards(),
               "population": audit_population()}
    OUTPUT.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
