import json
from pathlib import Path

import torch

from src.candidates.attention_kernel import signed_factor_attention


OUTPUT = Path(__file__).parent / "results" / "signed_factor_attention_checks.json"


def dense(q, k, v, rho, margin):
    a = q / (margin * margin + (q * q).sum(dim=-1, keepdim=True)).sqrt()
    b = k / (margin * margin + (k * k).sum(dim=-1, keepdim=True)).sqrt()
    weights = 1 + rho * torch.einsum("...id,...jd->...ij", a, b)
    return (weights / weights.sum(dim=-1, keepdim=True)) @ v, weights.min()


def main():
    torch.manual_seed(21104)
    torch.set_num_threads(2)
    checks = []
    for dtype in (torch.float32, torch.float64):
        tol = 3e-6 if dtype == torch.float32 else 2e-13
        for tokens in (1, 7, 37, 111):
            for rho in (0.0, 0.8, 0.97):
                q = (4 * torch.randn(2, 3, tokens, 5, dtype=dtype)).requires_grad_()
                k = (9 * torch.randn_like(q)).requires_grad_()
                v = torch.randn(2, 3, tokens, 7, dtype=dtype).tanh().requires_grad_()
                actual = signed_factor_attention(q, k, v, rho, 0.5)
                expected, min_weight = dense(q, k, v, rho, 0.5)
                upstream = torch.randn_like(actual)
                observed = torch.autograd.grad(actual, (q, k, v), upstream)
                gradients = torch.autograd.grad(expected, (q, k, v), upstream)
                torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
                for first, second in zip(observed, gradients):
                    torch.testing.assert_close(first, second, rtol=tol, atol=tol)
                checks.append({"dtype": str(dtype), "tokens": tokens, "rho": rho, "min_weight": float(min_weight.detach()),
                               "state_error": float((actual - expected).detach().abs().max()),
                               "vjp_error": max(float((a - b).abs().max()) for a, b in zip(observed, gradients))})
    OUTPUT.write_text(json.dumps(checks, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(max(row["state_error"] for row in checks), max(row["vjp_error"] for row in checks))


if __name__ == "__main__":
    main()
