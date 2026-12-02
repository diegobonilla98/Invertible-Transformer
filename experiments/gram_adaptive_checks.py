import json
from pathlib import Path

import torch

from src.candidates.gram_adaptive import GramAdaptive
from src.evaluators.mathematics import directional_check, examine


def relative_scaled(actual, reference):
    scale = reference.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(torch.finfo(reference.dtype).tiny)
    difference = (actual / scale - reference / scale).norm()
    return float((difference / ((reference / scale).norm() + 1e-14)).detach())


def dense_reference(model, x):
    v = model._direction(x)
    z = x @ v
    norm = x.square().sum()
    strength = model.strength_bound * model.raw_strength.to(x).tanh()
    stretch = (1 + strength * z.square().sum() / (1 + norm)).sqrt()
    projection = torch.outer(z, z) / z.square().sum().clamp_min(torch.finfo(x.dtype).tiny)
    return x + (stretch - 1) * (projection @ x)


def jacobian_cases():
    cases = {}
    settings = (
        ("tall", 5, 3, 0.62, True),
        ("wide", 3, 5, -0.75, True),
        ("singleton", 1, 4, -0.899, False),
        ("scalar_features", 6, 1, 0.55, False),
        ("both_scalar", 1, 1, -0.85, False),
        ("identity", 4, 3, 0.0, False),
        ("zero_x", 3, 5, 0.44, True),
        ("zero_probe", 3, 5, -0.7, False),
        ("rank_one", 5, 4, -0.84, True),
        ("repeated_tokens", 4, 5, 0.75, True),
        ("large_projection", 4, 4, -0.899, False),
    )
    for label, tokens, features, gain, trainable in settings:
        x = torch.randn(tokens, features, dtype=torch.float64)
        if label == "zero_x":
            x.zero_()
        if label == "zero_probe":
            x[:, 0].zero_()
        if label == "rank_one":
            x = x[:, :1] @ x[:1, :]
        if label == "repeated_tokens":
            x = x[:1].expand(tokens, features).clone()
        if label == "large_projection":
            x *= 1e70
        independent = torch.randn_like(x) * 1.3
        model = GramAdaptive(features, gain, trainable_direction=trainable).double()
        result = examine(model, x, independent)
        mapped = model(x)[0]
        result["dense_reference_error"] = relative_scaled(mapped, dense_reference(model, x))
        if label != "large_projection":
            result["gradient_forward"] = directional_check(model, x, 1)
            result["gradient_inverse"] = directional_check(model, independent, -1)
            assert max(result["gradient_forward"].values()) < 2e-7
            assert max(result["gradient_inverse"].values()) < 2e-7
        for field in ("inverse_forward_relative", "forward_inverse_independent_relative",
                      "forward_logdet_error", "inverse_logdet_error", "logdet_closure",
                      "inverse_jacobian_product_error", "dense_reference_error"):
            assert result[field] < 2e-12, (label, field, result[field])
        assert result["forward_jacobian_sign"] == result["inverse_jacobian_sign"] == 1
        if label in ("zero_probe", "zero_x", "identity"):
            assert torch.equal(mapped, x)
            assert result["forward_full_logdet"] == 0
        cases[label] = result
    return cases


@torch.no_grad()
def precision_cases():
    work = []
    for dtype, magnitudes in (
        (torch.float64, (1e-150, 1e-6, 1.0, 100, 1e150)),
        (torch.float32, (1e-12, 1e-4, 1.0, 100, 1e20)),
        (torch.bfloat16, (0.01, 1.0, 100)),
        (torch.float16, (0.01, 1.0, 100)),
    ):
        model = GramAdaptive(5, -0.899, False)
        for magnitude in magnitudes:
            x = (torch.randn(3, 19, 5, dtype=torch.float64) * magnitude).to(dtype)
            independent = (torch.randn(3, 19, 5, dtype=torch.float64) * magnitude).to(dtype)
            y, determinant = model(x)
            recovered, inverse_determinant = model.inverse(y)
            independent_recovered, _ = model(model.inverse(independent)[0])
            error = relative_scaled(recovered.double(), x.double())
            independent_error = relative_scaled(independent_recovered.double(), independent.double())
            tolerance = {torch.float64: 2e-12, torch.float32: 1e-6, torch.float16: 0.002, torch.bfloat16: 0.012}[dtype]
            assert max(error, independent_error) < tolerance
            assert torch.isfinite(y).all() and torch.isfinite(determinant).all()
            work.append({
                "dtype": str(dtype),
                "scale": magnitude,
                "forward_roundtrip_relative": error,
                "inverse_roundtrip_relative": independent_error,
                "logdet_closure": float((determinant + inverse_determinant).abs().max()),
            })
    return work


def main():
    torch.manual_seed(20261202)
    torch.set_num_threads(2)
    cases = jacobian_cases()
    precision = precision_cases()
    report = {"seed": 20261202, "cases": cases, "precision": precision}
    path = Path(__file__).parent / "results" / "gram_adaptive_checks.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for label, result in cases.items():
        print(label, f"logdet error {result['forward_logdet_error']:.3g}",
              f"condition {result['condition']:.3g}", f"Gram drift {result['gram_drift']:.3g}")
    print(f"maximum precision round trip {max(row['forward_roundtrip_relative'] for row in precision):.3g}")


if __name__ == "__main__":
    main()
