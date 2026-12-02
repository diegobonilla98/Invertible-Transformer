import json
import math
from pathlib import Path

import torch

from src.architectures.budgeted_fit import BudgetedSequenceFlow
from src.evaluators.mathematics import directional_check, examine, relative_error


ROOT = Path(__file__).parent / "results"


def build(features, depth, bound):
    model = BudgetedSequenceFlow(features, depth, bound, positional=False, width=3, weight_bound="schatten4",
                                 source_floor=0.25).double()
    with torch.no_grad():
        for value in model.parameters():
            value.normal_(std=0.7)
    return model


def full_jacobians():
    rows = []
    for label, tokens, depth, budget in (("odd", 5, 3, 1.0), ("single", 1, 2, 1.2), ("all_zero", 4, 2, 1.0),
                                         ("deep", 3, 16, 1.0)):
        model = build(2, depth, budget)
        x = torch.randn(tokens, 2, dtype=torch.float64)
        if label == "all_zero":
            x.zero_()
        independent = torch.randn_like(x)
        result = examine(model, x, independent)
        assert math.exp(-budget) <= result["sigma_min"] <= result["sigma_max"] <= math.exp(budget)
        assert max(result[k] for k in ("inverse_forward_relative", "forward_inverse_independent_relative",
                                       "forward_logdet_error", "inverse_logdet_error",
                                       "inverse_jacobian_product_error")) < 2e-12
        if label == "odd":
            result["input_parameter_derivative"] = directional_check(model, x)
            assert max(result["input_parameter_derivative"].values()) < 2e-7
        rows.append({"case": label, "tokens": tokens, "depth": depth, "total_log_budget": budget, "result": result})
    return rows


@torch.no_grad()
def padding_checks():
    model = build(4, 4, 3.0)
    x = torch.randn(2, 16, 4, dtype=torch.float64)
    x[:, 2:6].zero_()
    x[:, 8:14].zero_()
    y = torch.randn_like(x)
    y[:, 2:8].zero_()
    zero = torch.zeros(1, 4, dtype=torch.float64)
    assert torch.count_nonzero(model(zero)[0]) == 0
    logdet_zero = model(zero)[1]
    rows = []
    for tokens in (32, 128, 512, 2048):
        extra = tokens - x.shape[-2]
        for label, operation, sign, state in (("forward", model, 1, x), ("inverse", model.inverse, -1, y)):
            short, logdet = operation(state)
            long, wide_logdet = operation(torch.cat((state, state.new_zeros(2, extra, 4)), dim=-2))
            error = float((wide_logdet - (logdet + sign * extra * logdet_zero)).abs().max())
            error_x = relative_error(long[..., :16, :], short)
            new_mass = float(long[..., 16:, :].abs().max())
            assert error < 1e-10 and error_x < 1e-12 and new_mass < 1e-13
            rows.append({"tokens": tokens, "path": label, "relative_prefix_difference": error_x,
                         "additional_state_max": new_mass, "full_logdet_additivity_error": error})
    return rows


def main():
    torch.manual_seed(13959)
    torch.set_num_threads(2)
    jacobians = full_jacobians()
    padding = padding_checks()
    payload = {"jacobians": jacobians, "padding": padding}
    (ROOT / "anchored_budgeted_checks.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n",
                                                        encoding="utf-8")
    print({"max_fp64_logdet_error": max(r["result"]["forward_logdet_error"] for r in jacobians),
           "max_padding_error": max(r["relative_prefix_difference"] for r in padding),
           "max_padding_logdet_error": max(r["full_logdet_additivity_error"] for r in padding)})


if __name__ == "__main__":
    main()
