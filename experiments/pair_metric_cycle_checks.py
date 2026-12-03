import json
from pathlib import Path

import torch

from src.candidates.pair_metric_cycle_phase import FixedPairMetricCyclePhase, PairMetricCyclePhase
from src.evaluators.mathematics import directional_check, examine


OUTPUT = Path(__file__).parent / "results" / "pair_metric_cycle_checks.json"


def characters(heads):
    rows = torch.zeros(heads, 2 * heads, dtype=torch.float64)
    for head in range(heads):
        prior = (head - 1) % heads
        rows[head, 2 * head:2 * head + 2] = 1
        rows[head, 2 * prior] = 1
        rows[head, 2 * prior + 1] = -1
    return rows


def exact_lift(heads):
    matrix = characters(heads)
    reversed_pairs = matrix.unflatten(-1, (heads, 2)).flip(-1).flatten(-2)
    assert torch.equal(matrix @ reversed_pairs.T, torch.zeros(heads, heads, dtype=matrix.dtype))
    radius = torch.exp(torch.linspace(-2, 2, heads, dtype=matrix.dtype))
    weight = torch.roll(radius, 1)
    log_weight = weight.log()
    mass = weight + weight.roll(1)
    coordinates = weight.repeat_interleave(2)
    weighted_matrix = (matrix * coordinates) @ matrix.T
    assert torch.allclose(weighted_matrix, torch.diag(2 * mass), atol=1e-14, rtol=0)
    shift = torch.linspace(-0.2, 0.35, heads, dtype=matrix.dtype)
    expected = ((coordinates[:, None] * matrix.T) @ torch.linalg.solve(weighted_matrix, shift))
    observed = PairMetricCyclePhase()._phase_lift(shift, log_weight, mass.log()).flatten()
    coupled = (matrix * coordinates) @ reversed_pairs.T
    allocation = coupled / (2 * mass)
    ratio = (weight - weight.roll(1)) / mass
    error = float((expected - observed).abs().max())
    cross = float((allocation - torch.diag(ratio)).abs().max())
    assert max(error, cross) < 1e-14
    return {"heads": heads, "dense_lift_error": error, "cross_layout_error": cross,
            "maximum_cross_layout_transfer": float(ratio.abs().max())}


def mathematical_audit():
    adaptive = PairMetricCyclePhase(width=3, floor=0.15, damping=0.1, positional=True).double()
    fixed = FixedPairMetricCyclePhase(width=3, floor=0.15, damping=0.1, positional=True).double()
    with torch.no_grad():
        adaptive.readout.weight.uniform_(-0.6, 0.6)
        adaptive.readout.bias.copy_(torch.tensor((0.55, -0.75)))
    fixed.load_state_dict(adaptive.state_dict())
    states = []
    for tokens, features in ((5, 2), (5, 4), (7, 2)):
        x, y = torch.randn(2, tokens, features, dtype=torch.float64)
        x[0] = 0
        if tokens == 7:
            x[1] *= 1e6
            x[-3] *= 1e-6
            y[0] = 0
        for name, model in (("adaptive", adaptive), ("fixed", fixed)):
            report = examine(model, x, y)
            determinant = max(report["forward_logdet_error"], report["inverse_logdet_error"], report["logdet_closure"])
            closure = max(report["inverse_forward_relative"], report["forward_inverse_independent_relative"],
                          report["inverse_jacobian_product_error"])
            assert determinant < 1e-11 and closure < 1e-11
            inputs = torch.randn_like(x)
            gradients = {"forward": directional_check(model, inputs), "inverse": directional_check(model, inputs, -1)}
            assert max(value for row in gradients.values() for value in row.values()) < 4e-7
            states.append({"tokens": tokens, "features": features, "name": name, "determinant_max_error": determinant,
                           "closure_max_error": closure, "condition": report["condition"], "gradients": gradients})
        ordinary = torch.randn_like(y)
        adaptive_state, adaptive_ld = adaptive(ordinary)
        fixed_state, fixed_ld = fixed(ordinary)
        assert torch.equal(adaptive_ld, fixed_ld)
        assert not torch.equal(adaptive_state, fixed_state)
    return adaptive, fixed, states


def precision_audit(original):
    checks = []
    for precision in (torch.float32, torch.float16, torch.bfloat16):
        model = PairMetricCyclePhase(width=3, floor=0.15, damping=0.1, positional=True).float()
        model.load_state_dict(original.state_dict())
        for tokens in (64, 513):
            x, y = torch.randn(2, 4, tokens, 2).to(precision)
            x[1, 3::7] = 0
            if precision == torch.float32:
                x[2] *= torch.logspace(-8, 8, tokens)[:, None]
                y[2] *= torch.logspace(8, -8, tokens)[:, None]
            with torch.no_grad():
                forward, fl = model(x)
                backward, bl = model.inverse(y)
                closed_x, inverse_ld = model.inverse(forward)
                closed_y, forward_ld = model(backward)
                delta = max(float(((closed_x.float() - x.float()).abs() / (1 + x.float().abs())).max()),
                            float(((closed_y.float() - y.float()).abs() / (1 + y.float().abs())).max()))
                logdet = max(float((fl + inverse_ld).abs().max()), float((bl + forward_ld).abs().max()))
            assert delta < (2e-6 if precision == torch.float32 else 0.02), (precision, delta)
            checks.append({"precision": str(precision), "tokens": tokens,
                           "scaled_state_closure_max": delta, "logdet_closure_max": logdet})
    return checks


def main():
    torch.manual_seed(8261)
    torch.set_num_threads(2)
    lifts = [exact_lift(heads) for heads in (2, 3, 5, 256)]
    adaptive, _, jacobians = mathematical_audit()
    precision = precision_audit(adaptive)
    report = {"torch": str(torch.__version__), "exact_lift": lifts, "full_jacobians": jacobians, "precision": precision}
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print({"largest_logdet_error": max(row["determinant_max_error"] for row in jacobians),
           "fp32_closure_max": max(row["scaled_state_closure_max"] for row in precision if row["precision"] == "torch.float32")})


if __name__ == "__main__":
    main()
