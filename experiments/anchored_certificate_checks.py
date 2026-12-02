import json
import math
from pathlib import Path

import torch

from src.architectures.budgeted_fit import BudgetedSequenceFlow, BudgetedWeightedPairedRotation


ROOT = Path(__file__).parent / "results"


def ambient_singular_values(transform, x):
    differential = torch.autograd.functional.jacobian(lambda state: transform(state)[0], x, vectorize=True)
    return torch.linalg.svdvals(differential.reshape(x.numel(), x.numel()))


def main():
    torch.manual_seed(904607)
    torch.set_num_threads(2)
    rows = []
    for positioned in (False, True):
        for width, heads, length in ((1, 1, 7), (3, 2, 8), (6, 2, 10)):
            for weight_scale in (0.0, 0.02, 0.4, 1.0, 2.5):
                angle_budget = 0.28
                layer = BudgetedWeightedPairedRotation(
                    4, angle_budget, heads, width, 0, positioned, "schatten4", 0.18,
                    certificate="headwise", exact_log_shear=True,
                ).double()
                with torch.no_grad():
                    for parameter in layer.parameters():
                        parameter.normal_(0, weight_scale)
                state = torch.randn(length, 4, dtype=torch.float64)
                state[2:4].zero_()
                state[-2:] *= 10
                output, determinant = layer(state)
                back, inverse_determinant = layer.inverse(output)
                expected = ambient_singular_values(layer, state)
                reverse = ambient_singular_values(layer.inverse, output)
                assert max(float(expected[0]), float(reverse[0])) <= math.exp(angle_budget) + 2e-12
                torch.testing.assert_close(back, state, rtol=2e-13, atol=2e-13)
                torch.testing.assert_close(determinant, -inverse_determinant, rtol=0, atol=2e-13)
                rows.append({"width": width, "heads": heads, "length": length, "positional": positioned,
                             "weight_scale": weight_scale, "angle_budget": angle_budget,
                             "headwise_coefficient": float(layer._headwise_bound(state).detach()),
                             "centered_coefficient": float(layer._centered_bound(state).detach()),
                             "amplitude": float(layer._context_scale(state).detach()),
                             "forward_spectral_norm": float(expected[0].detach()),
                             "inverse_spectral_norm": float(reverse[0].detach())})
    stack = BudgetedSequenceFlow(
        4, 3, 2.4, heads=2, width=4, weight_bound="schatten4", source_floor=0.25, positional=False,
        budget_weights=(0.17, 0.08, 0.75), weighted_certificate="headwise", exact_log_shear=True,
    ).double()
    with torch.no_grad():
        for parameter in stack.parameters():
            parameter.uniform_(-0.2, 0.2)
    prefix = torch.randn(8, 4, dtype=torch.float64)
    padded = torch.cat((prefix, torch.zeros(120, 4, dtype=torch.float64)))
    small, small_det = stack(prefix)
    long, long_det = stack(padded)
    _, singleton_det = stack(torch.zeros(1, 4, dtype=torch.float64))
    torch.testing.assert_close(small, long[:len(prefix)], rtol=2e-13, atol=2e-13)
    torch.testing.assert_close(long[len(prefix):], torch.zeros_like(long[len(prefix):]), rtol=0, atol=2e-13)
    torch.testing.assert_close(long_det, small_det + 120 * singleton_det, rtol=2e-13, atol=2e-13)
    report = {"cases": rows, "padding_state_max_error": float((small - long[:len(prefix)]).abs().max().detach()),
              "padding_determinant_error": float((long_det - small_det - 120 * singleton_det).abs().detach())}
    path = ROOT / "anchored_certificate_checks.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(len(rows), "paired forward and inverse Jacobians", path, flush=True)


if __name__ == "__main__":
    main()
