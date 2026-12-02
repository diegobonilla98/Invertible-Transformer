import json
import math
from pathlib import Path

import torch

from src.candidates.guarded_additive_radius import GuardedAdditiveRadius
from src.candidates.pair_polar_transport import PairPolarTransport
from src.evaluators.mathematics import directional_check


SEED = 64031
OUTPUT = Path(__file__).parent / "results" / "guarded_additive_radius_checks.json"


def random_state(radii, features):
    states = torch.randn(len(radii), 2 * features, dtype=torch.float64)
    states = states / states.norm(dim=-1, keepdim=True)
    return (states * states.new_tensor(radii)[:, None]).reshape(-1, features)


def axis_state(radii, features):
    pairs = torch.zeros(len(radii), 2 * features, dtype=torch.float64)
    pairs[:, 0] = pairs.new_tensor(radii)
    return pairs.reshape(-1, features)


def error(actual, expected):
    return float(((actual - expected).abs() / (1 + expected.abs())).max())


def differential(transform, state):
    matrix = torch.autograd.functional.jacobian(lambda inputs: transform(inputs)[0], state, vectorize=True)
    return matrix.reshape(state.numel(), state.numel())


def certificate(model):
    attention = math.sqrt(3 + 4 * (5 * (4 - 2 * math.sqrt(3)) / 3)**2)
    signature = 3 / (math.sqrt(2) * (model.threshold - model.inner))
    project = model.project.weight.detach().tanh() / math.sqrt(model.project.in_features)
    readout = model.readout.weight.detach().tanh() / math.sqrt(model.readout.in_features)
    coupling = model.limit * signature * attention * float(
        torch.linalg.matrix_norm(project, 2) * torch.linalg.matrix_norm(readout, 2)
    )
    deviation = 2 * model.limit / model.transition
    correction = deviation + coupling
    return correction, correction / (1 - deviation)


def verify(model, x, independent, tolerance=5e-10):
    with torch.no_grad():
        y, logdet = model(x)
        recovered, inverse_logdet = model.inverse(y)
        arbitrary_origin, arbitrary_logdet = model.inverse(independent)
        arbitrary_recovered, arbitrary_closure = model(arbitrary_origin)
    forward = differential(model, x)
    inverse = differential(model.inverse, y)
    arbitrary_inverse = differential(model.inverse, independent)
    identity = torch.eye(x.numel(), dtype=x.dtype)
    sign, direct = torch.linalg.slogdet(forward)
    inverse_sign, inverse_direct = torch.linalg.slogdet(inverse)
    arbitrary_sign, arbitrary_direct = torch.linalg.slogdet(arbitrary_inverse)
    result = {
        "forward_inverse": error(recovered, x),
        "inverse_forward_independent": error(arbitrary_recovered, independent),
        "forward_logdet": float((logdet - direct).abs()),
        "inverse_logdet": float((inverse_logdet - inverse_direct).abs()),
        "independent_inverse_logdet": float((arbitrary_logdet - arbitrary_direct).abs()),
        "logdet_closure": float((logdet + inverse_logdet).abs()),
        "independent_logdet_closure": float((arbitrary_logdet + arbitrary_closure).abs()),
        "inverse_jacobian_product": float((inverse @ forward - identity).abs().max()),
    }
    assert sign == inverse_sign == arbitrary_sign == 1
    assert max(result.values()) < tolerance, result
    forward_cap, inverse_cap = certificate(model)
    result["forward_residual_norm"] = float(torch.linalg.matrix_norm(forward - identity, 2))
    result["inverse_residual_norm"] = float(torch.linalg.matrix_norm(inverse - identity, 2))
    result["forward_certificate"] = forward_cap
    result["inverse_certificate"] = inverse_cap
    result["jacobian_condition"] = float(torch.linalg.cond(forward))
    assert result["forward_residual_norm"] < forward_cap + tolerance
    assert result["inverse_residual_norm"] < inverse_cap + tolerance
    return result


def fixed_gain(gain, limit):
    model = GuardedAdditiveRadius(2, heads=1, width=1, limit=limit).double()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.readout.bias.fill_(math.atanh(gain / limit))
    return model


def tail_witness():
    model = fixed_gain(0, 0.3)
    donor_coefficient = 0.4
    readout_coefficient = 0.75
    with torch.no_grad():
        model.project.weight[2, 0] = math.atanh(donor_coefficient * math.sqrt(5))
        model.readout.weight[0, 0] = math.atanh(readout_coefficient)
    pair_polar = PairPolarTransport(2, heads=1, width=3).double()
    with torch.no_grad():
        for parameter in pair_polar.parameters():
            parameter.normal_(0, 0.6)
    recv = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float64) / math.sqrt(2)
    positive = torch.eye(2, dtype=torch.float64) / math.sqrt(2)
    negative = positive.clone()
    negative[0, 0] *= -1
    projected = math.tanh(donor_coefficient / math.sqrt(2))
    expected_gap = 2 * model.limit * math.tanh(0.5 * readout_coefficient * projected)
    expected_scaled_derivative = (
        model.limit * (1 - math.tanh(0.5 * readout_coefficient * projected)**2)
        * (readout_coefficient / 2) * (1 - projected**2) * (donor_coefficient / 2)
    )
    results = []
    for recipient_radius, donor_radius in ((4, 4), (4, 64), (4, 1e6), (4, 1e12), (1e6, 1e6), (1e12, 1e12)):
        upper = torch.cat((recipient_radius * recv, donor_radius * positive)).requires_grad_()
        lower = torch.cat((recipient_radius * recv, donor_radius * negative))
        moved, _ = model(upper)
        with torch.no_grad():
            alternate, _ = model(lower)
            polar_upper, _ = pair_polar(upper)
            polar_lower, _ = pair_polar(lower)
        receiver_gap = float(((moved[:2] - alternate[:2]) * recv).sum().detach())
        derivative = float(torch.autograd.grad((moved[:2] * recv).sum(), upper)[0][2, 0])
        baseline_gap = float((polar_upper[:2] - polar_lower[:2]).norm())
        assert abs(receiver_gap - expected_gap) < 3e-4
        assert abs(donor_radius * derivative - expected_scaled_derivative) < 1e-12
        if donor_radius >= 64:
            assert baseline_gap == 0
        results.append({
            "recipient_radius": recipient_radius, "donor_radius": donor_radius, "receiver_gap": receiver_gap,
            "expected_gap": expected_gap, "pair_polar_gap": baseline_gap, "donor_derivative": derivative,
            "radius_scaled_donor_derivative": donor_radius * derivative,
        })
    return results


def guard_coupling():
    model = fixed_gain(0, 0.3)
    with torch.no_grad():
        model.project.weight[2, 0] = math.atanh(0.4 * math.sqrt(5))
        model.readout.weight[0, 0] = math.atanh(0.75)
    state = torch.tensor([[0.0, 4.0], [0.0, 0.0], [0.75, 0.0], [0.0, 0.0]], dtype=torch.float64)
    output, _ = model(state)
    forward = differential(model, state)
    backward = differential(model.inverse, output.detach())
    value = math.tanh(0.2)
    expected = 0.3 * (1 - math.tanh(0.375 * value)**2) * 0.375 * (1 - value**2) * 0.4 * 3
    cross = float(forward[1, 4])
    assert torch.equal(output[2:], state[2:])
    assert abs(cross - expected) < 1e-12
    assert abs(cross + float(backward[1, 4])) < 1e-12
    return {"forward_radial_to_remote_radial": cross, "inverse_radial_to_remote_radial": float(backward[1, 4])}


def scale_and_precision(model):
    lengths = []
    for length in (4, 8, 16, 32, 64):
        state = random_state([0.75 + index % 4 for index in range(length // 2)], model.features)
        independent = random_state([0.8 + index % 4 for index in range(length // 2)], model.features)
        lengths.append({"tokens": length, **verify(model, state, independent)})
    precision = []
    for dtype in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
        x = torch.randn(4, 17, model.features, dtype=dtype)
        independent = torch.randn_like(x)
        with torch.no_grad():
            y, ld = model(x)
            back, ild = model.inverse(y)
            origin, prep = model.inverse(independent)
            result, end = model(origin)
        precision.append({
            "dtype": str(dtype), "forward_inverse": error(back, x),
            "inverse_forward_independent": error(result, independent),
            "closure": float((ld + ild).abs().max()), "independent_closure": float((prep + end).abs().max()),
        })
        assert precision[-1]["forward_inverse"] < 0.02 and precision[-1]["inverse_forward_independent"] < 0.02
    return lengths, precision


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    default = GuardedAdditiveRadius(2, width=3).double()
    shifted = GuardedAdditiveRadius(3, heads=2, width=2, positional=True, shift=1).double()
    train_state = random_state((0.79, 1.21, 1.76, 2.65), 2)
    independent = random_state((2.3, 0.64, 1.33, 2.6), 2)
    odd = torch.cat((random_state((1.24, 0.99), 3), torch.zeros(1, 3)), dim=0).roll(1, dims=0)
    edges = axis_state((0.0, 0.5, 1.0, 1.5, 2.0), 2)
    extreme = random_state((1e-230, 1e200, 1.31, 0.8), 2)
    with torch.no_grad():
        assert torch.equal(default(extreme)[0][:2], extreme[:2])
    fixtures = {
        "transition_with_inactive_donor": verify(default, train_state, independent),
        "odd_shifted_positional": verify(shifted, odd, torch.randn_like(odd)),
        "singleton": verify(default, train_state[:1], independent[:1]),
        "boundaries_positive_gain": verify(fixed_gain(0.19, 0.35), edges, axis_state((0.0, 0.5, 1.0, 1.595, 2.19), 2)),
        "boundaries_negative_gain": verify(fixed_gain(-0.19, 0.35), edges, axis_state((0.0, 0.5, 1.0, 1.405, 1.81), 2)),
        "near_slope_boundary": verify(
            fixed_gain(-0.4998, 0.4999), edges, axis_state((0.0, 0.5, 1.0, 1.2501, 1.5002), 2), tolerance=2e-7
        ),
        "extreme_magnitude": verify(default, extreme, random_state((1e200, 1e-230, 0.9, 1.9), 2)),
    }
    derivatives = {"forward": directional_check(default, train_state), "inverse": directional_check(default, independent, -1)}
    assert max(discrepancy for direction in derivatives.values() for discrepancy in direction.values()) < 1e-8
    influence = tail_witness()
    lengths, precision = scale_and_precision(default)
    payload = {
        "seed": SEED, "device": "cpu", "torch": str(torch.__version__), "fixtures": fixtures,
        "directional_derivatives": derivatives, "tail_witness": influence, "guard_coupling": guard_coupling(),
        "lengths": lengths, "precision": precision,
    }
    OUTPUT.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
