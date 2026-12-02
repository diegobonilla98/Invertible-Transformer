import json
import math
from pathlib import Path

import torch

from src.candidates.edge import EdgeAttention
from src.candidates.periodic_mobius import PeriodicMobius
from src.evaluators.mathematics import jacobian


SEED = 64081
OUTPUT = Path(__file__).parent / "results" / "joint_phase_module_checks.json"
STEPS = (0.02, 0.01, 0.005, 0.0025)


def points(radius, phase):
    return radius[:, None] * torch.stack((phase.cos(), phase.sin()), dim=-1)


def angle_change(initial, target):
    return torch.atan2(initial[:, 0] * target[:, 1] - initial[:, 1] * target[:, 0], (initial * target).sum(-1))


def edge_layer(step, shift):
    model = EdgeAttention(
        2, heads=1, width=2, shift=shift, limit=1.5, positional=False, relative=True, balanced=True,
    ).double()
    with torch.no_grad():
        model.output.weight.zero_()
        model.output.bias.zero_()
        model.output.bias[0] = step / math.sqrt(model.limit**2 - step**2)
    return model


def local_layer(step, owner, radius, order=1):
    model = PeriodicMobius(len(radius), orders=(order,), heads=1, width=2).double()
    r = float(radius[owner])
    guard = 4 * r * r / (1 + r * r)**2
    requested = 0.5 * order * step
    with torch.no_grad():
        model.readout.weight.zero_()
        model.base.zero_()
        model.base[owner, 0, 1] = requested / math.sqrt((model.limit * guard)**2 - requested**2)
    return model


def apply_local(model, state, inverse=False):
    mapped, logdet = (model.inverse if inverse else model)(state.mT.contiguous())
    return mapped.mT.contiguous(), logdet


def apply_commutator(edge, local, state, inverse=False):
    if inverse:
        x, ld1 = apply_local(local, state)
        x, ld2 = edge(x)
        x, ld3 = apply_local(local, x, True)
        x, ld4 = edge.inverse(x)
    else:
        x, ld1 = edge(state)
        x, ld2 = apply_local(local, x)
        x, ld3 = edge.inverse(x)
        x, ld4 = apply_local(local, x, True)
    return x, ld1 + ld2 + ld3 + ld4


def matched_edges(planes, shift):
    indices = [(index + shift) % planes for index in range(planes)]
    return list(zip(indices[0:planes - planes % 2:2], indices[1:planes - planes % 2:2]))


def edge_coefficients(radius, i, j):
    r, s = float(radius[i]), float(radius[j])
    ar, br = math.hypot(1, r), math.hypot(1, s)
    kappa = r * s / (ar * ar * br)
    fraction = br / (ar + br)
    return 2 * kappa * fraction, 2 * kappa * (1 - fraction)


def inverse_and_logdet(forward, inverse, state, independent):
    with torch.no_grad():
        output, ld = forward(state)
        recovered, ild = inverse(output)
        latent, arbitrary_ild = inverse(independent)
        reproduced, arbitrary_ld = forward(latent)
    jf, jb = jacobian(forward, state), jacobian(inverse, output)
    arbitrary_jb = jacobian(inverse, independent)
    forward_sign, forward_det = torch.linalg.slogdet(jf)
    backward_sign, backward_det = torch.linalg.slogdet(jb)
    arbitrary_sign, arbitrary_det = torch.linalg.slogdet(arbitrary_jb)
    identity = torch.eye(state.numel(), dtype=state.dtype)
    errors = {
        "forward_inverse_max_absolute": float((recovered - state).abs().max()),
        "independent_inverse_forward_max_absolute": float((reproduced - independent).abs().max()),
        "forward_logdet_error": float((ld - forward_det).abs()),
        "inverse_logdet_error": float((ild - backward_det).abs()),
        "independent_inverse_logdet_error": float((arbitrary_ild - arbitrary_det).abs()),
        "logdet_closure": max(float((ld + ild).abs()), float((arbitrary_ld + arbitrary_ild).abs())),
        "ambient_jacobian_product_error": float((jb @ jf - identity).abs().max()),
    }
    assert forward_sign == backward_sign == arbitrary_sign == 1
    assert max(errors.values()) < 2e-12
    return errors


def local_witness(radius, phase, independent, owner, order):
    step = 0.001
    model = local_layer(step, owner, radius, order)
    state = points(radius, phase)
    forward = lambda x: apply_local(model, x)
    inverse = lambda x: apply_local(model, x, True)
    mapped, _ = forward(state)
    reversed_state, _ = inverse(state)
    central = (angle_change(state, mapped) - angle_change(state, reversed_state)) / (2 * step)
    prediction = phase.new_zeros(len(phase))
    prediction[owner] = (order * phase[owner]).cos()
    error = float((central - prediction).detach().abs().max())
    assert error < 1e-6
    return {"planes": len(radius), "owner": owner, "harmonic_order": order, "generator_error": error,
            "ambient": inverse_and_logdet(forward, inverse, state, independent)}


def commutator_witness(radius, phase, independent, shift):
    edges = matched_edges(len(radius), shift)
    i, j = edges[0]
    a, b = edge_coefficients(radius, i, j)
    theta_i, theta_j = (float(phase[k]) for k in (i, j))
    expected = phase.new_zeros(len(phase))
    expected[i] = -a * math.cos(theta_j) * math.cos(theta_i - theta_j)
    expected[j] = b * math.cos(theta_i)
    predicted_cross = -b * math.sin(theta_i)
    expected_edge = phase.new_zeros(len(phase))
    for source, target in edges:
        u, v = edge_coefficients(radius, source, target)
        wave = float((phase[source] - phase[target]).sin())
        expected_edge[source], expected_edge[target] = -u * wave, v * wave
    state = points(radius, phase)
    inactive = [k for k in range(len(radius)) if k not in (i, j)]
    results = []
    for step in STEPS:
        edge, local = edge_layer(step, shift), local_layer(step, j, radius)
        mapped, _ = edge(state)
        reversed_state, _ = edge.inverse(state)
        central_edge = (angle_change(state, mapped) - angle_change(state, reversed_state)) / (2 * step)

        def bracket(angles):
            start = points(radius, angles)
            end, _ = apply_commutator(edge, local, start)
            return angle_change(start, end) / step**2

        observed = bracket(phase)
        cross = torch.autograd.functional.jacobian(bracket, phase, vectorize=True)[j, i]
        other_change = float(observed[inactive].detach().abs().max())
        error = float((observed - expected).detach().abs().max())
        cross_error = abs(float(cross) - predicted_cross)
        assert all(float(central_edge[k].detach().abs()) > 1e-4 for pair in edges for k in pair)
        assert other_change < 2e-9 and float(cross) * predicted_cross > 0
        results.append({
            "step": step, "normalized_commutator": observed.detach().tolist(), "bracket_error": error,
            "normalized_cross_derivative": float(cross), "cross_error": cross_error,
            "normalized_unrelated_movement": other_change,
            "edge_generator_error": float((central_edge - expected_edge).detach().abs().max()),
        })
    assert results[-1]["bracket_error"] < results[0]["bracket_error"] / 5
    assert results[-1]["cross_error"] < results[0]["cross_error"] / 5
    assert max(results[-1]["bracket_error"], results[-1]["cross_error"]) < 2e-3
    return {
        "planes": len(radius), "shift": shift, "matching": edges, "isolated_edge": [i, j], "local_owner": j,
        "edge_coefficients": [a, b], "expected_edge_generator": expected_edge.tolist(),
        "expected_bracket": expected.tolist(), "expected_cross_derivative": predicted_cross, "steps": results,
        "edge_ambient": inverse_and_logdet(edge, edge.inverse, state, independent),
        "commutator_ambient": inverse_and_logdet(
            lambda x: apply_commutator(edge, local, x), lambda y: apply_commutator(edge, local, y, True),
            state, independent,
        ),
    }


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    radii = torch.tensor([0.65, 0.91, 1.21, 0.85, 1.62, 1.18, 0.72], dtype=torch.float64)
    phases = torch.tensor([0.31, -0.42, 0.73, 1.31, -1.13, 0.53, -0.90], dtype=torch.float64)
    cases, locals_ = [], []
    for size in (5, 7):
        radius, phase = radii[:size], phases[:size]
        independent = torch.randn(size, 2, dtype=torch.float64)
        cases.extend(commutator_witness(radius, phase, independent, shift) for shift in (0, 1))
        locals_.extend(local_witness(radius, phase, independent, 2, order) for order in (1, 2))
    result = {"seed": SEED, "device": "cpu", "torch": str(torch.__version__), "commutators": cases,
              "isolated_local_modes": locals_}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
