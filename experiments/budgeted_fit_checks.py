import json
import math
from pathlib import Path

import torch

from src.architectures.budgeted_fit import BudgetedSequenceFlow
from src.evaluators.mathematics import directional_check, examine, relative_error


ROOT = Path(__file__).parent / "results"


def build(depth, budget, features):
    model = BudgetedSequenceFlow(features, depth, budget, heads=2 if features % 2 == 0 else 1, width=3).double()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(std=0.9)
    return model


def jacobian_cases():
    rows = []
    for depth, tokens, features, budget in ((1, 4, 4, 0.6), (3, 5, 3, 1.0), (12, 4, 2, 1.0),
                                             (32, 3, 2, 1.0), (2, 8, 2, 1.6), (4, 1, 2, 1.0)):
        model = build(depth, budget, features)
        x = torch.randn(tokens, features, dtype=torch.float64)
        y = torch.randn_like(x)
        result = examine(model, x, y)
        assert math.exp(-budget) - 1e-12 <= result["sigma_min"] <= result["sigma_max"] <= math.exp(budget) + 1e-12
        assert abs(result["forward_full_logdet"]) <= x.numel() * (2 * budget / 3) + 1e-12
        for key in ("inverse_forward_relative", "forward_inverse_independent_relative",
                    "forward_logdet_error", "inverse_logdet_error", "inverse_jacobian_product_error"):
            assert result[key] < 2e-12
        if depth <= 3:
            result["input_parameter_derivative"] = directional_check(model, x)
            assert max(result["input_parameter_derivative"].values()) < 2e-7
        rows.append({"depth": depth, "tokens": tokens, "features": features, "budget": budget, "result": result})
    return rows


@torch.no_grad()
def storage_cases():
    rows = []
    for depth in (4, 16, 64):
        precise = build(depth, 1.0, 4)
        model = BudgetedSequenceFlow(4, depth, 1.0, heads=2, width=3)
        model.load_state_dict(precise.state_dict())
        original = torch.randn(4, 32, 4, dtype=torch.float64)
        unrelated = torch.randn_like(original)
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            x, y = original.to(dtype), unrelated.to(dtype)
            encoded, logdet = model(x)
            decoded, ild = model.inverse(encoded)
            preimage, iother = model.inverse(y)
            reencoded, fother = model(preimage)
            exact = precise(x.double())[1]
            row = {
                "depth": depth, "dtype": str(dtype), "inverse_forward_relative": relative_error(decoded.double(), x.double()),
                "forward_inverse_relative": relative_error(reencoded.double(), y.double()),
                "logdet_closure_max": max(float((logdet + ild).abs().max()), float((iother + fother).abs().max())),
                "logdet_reference_max": float((logdet - exact).abs().max()),
            }
            assert all(math.isfinite(value) for value in row.values() if isinstance(value, float))
            rows.append(row)
    return rows


def main():
    torch.manual_seed(553117)
    torch.set_num_threads(2)
    ambient = jacobian_cases()
    storage = storage_cases()
    record = {"scope": "CPU tests at independent random moderate weights and states; no model training",
              "ambient": ambient, "storage": storage}
    (ROOT / "budgeted_fit_checks.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n",
                                                   encoding="utf-8")
    print({"ambient_cases": len(ambient), "max_logdet_error": max(r["result"]["forward_logdet_error"] for r in ambient),
           "max_condition": max(r["result"]["condition"] for r in ambient),
           "storage_cases": storage})


if __name__ == "__main__":
    main()
