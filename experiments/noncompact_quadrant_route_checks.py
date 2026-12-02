import json
import math
from pathlib import Path

import torch

from experiments.localized_chamber_transport_checks import differential, verify
from src.candidates.noncompact_quadrant_route import NoncompactQuadrantRoute
from src.evaluators.mathematics import directional_check


SEED = 64068
OUTPUT = Path(__file__).parent / "results" / "noncompact_quadrant_route_checks.json"


def certificate(model):
    a, beta = (float(value) for value in model._gains(torch.zeros((), dtype=torch.float64)))
    radius, payload = model.radius_scale, model.payload_scale
    gate = 9 / (math.sqrt(2) * model.plateau)
    angular_slope, transition_slope = 2 / model.inner, 1.5 / (model.outer - model.inner)
    angular = abs(a) * (math.hypot(1, angular_slope) + 2 * radius * gate)
    payload_response = beta * (
        payload * (gate + math.hypot(1.5 / radius, 9 * transition_slope / (8 * radius))) + 2 / (3 * math.sqrt(3))
    )
    return 1 + math.hypot(angular, payload_response), 1 + math.hypot(
        angular / (1 - abs(a) * angular_slope), payload_response
    )


def full_rank():
    cases = []
    for features in (2, 4, 12, 32):
        model = NoncompactQuadrantRoute(features, payload_gain=math.pi / 2)
        reference = torch.zeros(3, features, dtype=torch.float64)
        magnitude = model.plateau + model.radius_scale / math.sqrt(2)
        for labels, donor in (([1, 1, -1], 0), ([-1, 1, 1], 2)):
            state = reference.clone()
            state[:, 0] = magnitude * state.new_tensor(labels)
            jacobian = differential(model, state).reshape(3, features, 3, features)
            singular = torch.linalg.svdvals(jacobian[1, :, donor, :])
            assert abs(float(singular[-1]) - math.sin(model.angular_gain)) < 1e-12
            assert abs(float(singular[0]) - 1) < 1e-12
            assert not torch.count_nonzero(jacobian[1, :, 2 - donor, :])
            cases.append({"features": features, "donor": donor, "minimum_singular": float(singular[-1]),
                          "maximum_singular": float(singular[0]), "selector_magnitude": magnitude,
                          "gates": model.gate(state).tolist()})
    return cases


def boundary():
    model = NoncompactQuadrantRoute(3)
    results = []
    identity = torch.eye(6, dtype=torch.float64)
    representative = torch.tensor([[model.plateau, 0.3, 0], [model.plateau, 0.4, 0.2]], dtype=torch.float64)
    for radius in (0, 1e-8, 1e-6, 1e-4):
        state = representative.clone()
        state[:, 0] += radius / math.sqrt(2)
        mapped, logdet = model(state)
        error = float(torch.linalg.matrix_norm(differential(model, state) - identity, 2))
        correction = float((mapped - state).norm())
        assert error <= 10 * radius and correction <= 10 * radius**2
        results.append({"radius": radius, "correction": correction, "identity_derivative_error": error,
                        "logdet": float(logdet)})
    one_axis = representative.clone()
    one_axis[1, 0] += 1
    observed, value = model(one_axis)
    assert torch.equal(observed, one_axis) and value == 0
    assert torch.equal(differential(model, one_axis), identity)
    return results


def unbounded_support():
    model = NoncompactQuadrantRoute(3)
    angle = math.pi / 4 + model.inner / 4
    entries = []
    for radius in (1, 16, 256, 4096, 1e12, 1e200):
        state = torch.tensor([[model.plateau + radius * math.cos(angle), 0.31, 0.11],
                              [model.plateau + radius * math.sin(angle), 0.55, -0.07]], dtype=torch.float64)
        output, logdet = model(state)
        observed = float((output[:, 0] - state[:, 0]).norm())
        assert float(logdet) < 0
        expected = 2 * radius * math.sin(0.5 * model.angular_gain * (2 / (radius + 1 / radius)) * 0.875)
        if radius <= 1e12:
            assert abs(observed - expected) < 3e-4
        errors = verify(model, state, state + 0.0001)
        entries.append({"radius": radius, "measured_first_coordinate_motion": observed,
                        "real_arithmetic_motion": expected, "ambient_logdet": float(logdet), **errors})
    return entries


def moderate_budget():
    model = NoncompactQuadrantRoute(
        4, plateau=0.6, radius_scale=0.5, payload_scale=0.8, angular_gain=0.02, payload_gain=0.035,
        outer=0.73,
    )
    bounds = certificate(model)
    assert max(bounds) < 1.75
    x = torch.zeros(3, 4, dtype=torch.float64)
    x[:2, 0] = model.plateau + model.radius_scale / math.sqrt(2)
    x[1, 2] = 0.6
    cases = []
    for fraction in (0, 0.2, 0.5, 0.7, 0.9, 1):
        trial = x.clone()
        trial[2, 0] = fraction * model.plateau
        output, _ = model(trial)
        forward = float(torch.linalg.matrix_norm(differential(model, trial), 2))
        inverse = float(torch.linalg.matrix_norm(differential(model.inverse, output), 2))
        assert forward <= bounds[0] and inverse <= bounds[1]
        cases.append({"competitor_fraction": fraction, "forward_norm": forward, "inverse_norm": inverse})
    return {"certified_forward": bounds[0], "certified_inverse": bounds[1], "fixtures": cases}


def negative_margin():
    model = NoncompactQuadrantRoute(2, learnable=True).double()
    with torch.no_grad():
        model.raw_angular.fill_(-8)
    angle = math.pi / 4 - model.inner / 2
    state = torch.tensor([[model.plateau + math.cos(angle), 0.12],
                          [model.plateau + math.sin(angle), 0.19]], dtype=torch.float64)
    positive = state + 0.02
    _, logdet = model(state)
    margin = 1 + 2 * float(model._gains(state)[0].detach()) / model.inner
    assert 0.02 < margin < 0.020001
    assert abs(float(logdet.detach()) - math.log(margin)) < 1e-12
    return {"minimum_angular_slope": margin, **verify(model, state, positive)}


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    model = NoncompactQuadrantRoute(4, learnable=True).double()
    first = torch.tensor([1.13, 1.14, 0.065, -1.16, -1.20, 1.12, 1.23], dtype=torch.float64)
    state = torch.cat((first[:, None], 0.3 * torch.randn(7, 3, dtype=torch.float64)), dim=-1)
    independent = state + 0.02 * torch.randn_like(state)
    assert 0 < model.gate(state)[0] < 1
    full = differential(model, state)
    assert full[:8, 8].abs().max() > 0.1
    gradients = {"forward": directional_check(model, state), "inverse": directional_check(model, independent, -1)}
    assert max(v for direction in gradients.values() for v in direction.values()) < 2e-6
    batch = torch.stack((state, independent, state.roll(1, dims=0)))
    mapped, ld = model(batch)
    recovered, ild = model.inverse(mapped)
    torch.testing.assert_close(recovered, batch, rtol=2e-13, atol=2e-13)
    torch.testing.assert_close(ild, -ld, rtol=2e-13, atol=2e-13)
    raw = {"seed": SEED, "device": "cpu", "torch": str(torch.__version__), "full_rank": full_rank(),
           "origin_boundaries": boundary(), "unbounded_ray": unbounded_support(), "moderate_budget": moderate_budget(),
           "joint_vjp": gradients, "full_contextual_jacobian": verify(model, state, independent),
           "negative_gain_at_margin": negative_margin(), "unpaired_identity": verify(model, state[:1], independent[:1])}
    OUTPUT.write_text(json.dumps(raw, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
