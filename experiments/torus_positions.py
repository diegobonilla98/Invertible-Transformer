import json
from pathlib import Path

import torch

from experiments.torus_checks import contextuality
from src.candidates.torus import TorusAttention
from src.evaluators.mathematics import directional_check, examine, relative_error


def main():
    torch.manual_seed(77433)
    torch.set_num_threads(2)
    cases = {}
    for kernel in ("softmax", "linear"):
        for elliptic in (False, True):
            name = f"{kernel}_{'elliptic' if elliptic else 'hyperbolic'}"
            model = TorusAttention(5, heads=3, width=4, kernel=kernel, elliptic=elliptic, positional=True).double()
            configurations = {}
            for tokens in (1, 3, 5):
                x = torch.randn(tokens, 5, dtype=torch.float64)
                independent = torch.randn_like(x)
                if tokens > 1:
                    x[-1, -3:] = 0
                result = examine(model, x, independent)
                checks = ("inverse_forward_relative", "forward_inverse_independent_relative",
                          "forward_logdet_error", "inverse_logdet_error", "inverse_jacobian_product_error")
                assert max(result[check] for check in checks) < 1e-8, result
                configurations[str(tokens)] = result
            x = torch.randn(5, 5, dtype=torch.float64)
            witness = contextuality(model, x)
            assert witness["dense_kernel_equivalence"] < 1e-12
            with torch.no_grad():
                reversed_indices = torch.arange(x.shape[-2] - 1, -1, -1)
                mismatch = relative_error(model(x[reversed_indices])[0], model(x)[0][reversed_indices])
                assert mismatch > 1e-8
            cases[name] = {
                "configurations": configurations,
                "contextuality": witness,
                "fixed_position_token_only_permutation_mismatch": mismatch,
                "forward_gradients": directional_check(model, x),
                "inverse_gradients": directional_check(model, x, -1),
            }
    path = Path(__file__).parent / "results" / "stage_a_torus_positions.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"seed": 77433, "cases": cases}, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path, "fixed-position checks passed")


if __name__ == "__main__":
    main()
