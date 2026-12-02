import json
from pathlib import Path

import torch

from src.candidates.directional_gram import DirectionalGramAttention
from src.candidates.gram_adaptive import GramAdaptive
from src.evaluators.mathematics import directional_check, examine


ROOT = Path(__file__).parent / "results"


def main():
    torch.manual_seed(30967)
    torch.set_num_threads(2)
    rows = []
    for mode in ("constant", "linear"):
        for weight in (0.25, 0.0625):
            for label, tokens, features in (("tall", 5, 3), ("wide", 3, 5), ("zero_probe", 5, 4),
                                            ("near_zero_probe", 4, 4), ("singleton", 1, 4)):
                factory = GramAdaptive if mode == "constant" else DirectionalGramAttention
                model = factory(features, strength=-0.65, trainable_direction=False, residual_weight=weight).double()
                x = torch.randn(tokens, features, dtype=torch.float64)
                y = torch.randn_like(x)
                if label in ("zero_probe", "near_zero_probe"):
                    x[:, 0] *= 0 if label == "zero_probe" else 1e-10
                result = examine(model, x, y)
                assertions = ("inverse_forward_relative", "forward_inverse_independent_relative",
                              "forward_logdet_error", "inverse_logdet_error", "inverse_jacobian_product_error")
                assert max(result[key] for key in assertions) < 2e-12
                if label in ("tall", "wide"):
                    finite_differences = directional_check(model, x)
                    assert max(finite_differences.values()) < 2e-7
                    result["finite_differences"] = finite_differences
                rows.append({"variant": mode, "residual_weight": weight, "shape": [tokens, features],
                             "label": label, "result": result})
    (ROOT / "weighted_probe_checks.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print({"cases": len(rows), "largest_full_logdet_discrepancy": max(
        row["result"]["forward_logdet_error"] for row in rows
    )})


if __name__ == "__main__":
    main()
