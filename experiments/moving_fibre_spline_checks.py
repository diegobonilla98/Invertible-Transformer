import json
from pathlib import Path

import torch

from experiments.gram_adaptive_checks import relative_scaled
from src.architectures.spline_transport import rational_quadratic_spline, spline_derivatives, spline_knots
from src.candidates.moving_fibre_spline import MovingFibreSpline
from src.evaluators.mathematics import directional_check, examine, jacobian


def build(features, scale=1.6, bins=5):
    model = MovingFibreSpline(features, bins=bins, initial_a=scale).double()
    if features > 1:
        with torch.no_grad():
            model.log_widths.normal_(std=0.6)
            model.log_heights.normal_(std=0.75)
            model.log_derivatives.normal_(std=0.8)
    return model


def cases():
    results = {}
    settings = (
        ("tall", 4, 3, 1.6),
        ("wide", 3, 5, 0.53),
        ("singleton", 1, 4, 1.6),
        ("scalar_features", 5, 1, 0.53),
        ("zero_probe", 3, 5, 1.6),
        ("zero_x", 3, 5, 0.53),
        ("rank_one", 5, 4, 1.6),
        ("tailed_exact_knot", 2, 4, 1.6),
        ("large_probe", 3, 4, 2.4),
        ("large_companion", 3, 4, 0.43),
    )
    for label, tokens, features, scale in settings:
        model = build(features, scale)
        x = torch.randn(tokens, features, dtype=torch.float64)
        if label == "zero_x":
            x.zero_()
        if label == "zero_probe":
            x[:, 0].zero_()
        if label == "rank_one":
            x = x[:, :1] @ x[:1, :]
        if label == "tailed_exact_knot":
            x[:, 0] = torch.tensor([1.0, 0.0], dtype=x.dtype)
            x[0, 1:] = torch.tensor([-3.0, 3.0, 8.0], dtype=x.dtype)
        if label in ("large_probe", "large_companion"):
            x[:, 0] = torch.tensor([1.0, 0.0, 0.0], dtype=x.dtype)
            if label == "large_probe":
                x[:, 0] *= 1e60
            else:
                x[1:, 1:] *= 1e60
        independent = torch.randn_like(x) * 1.3
        result = examine(model, x, independent)
        if label not in ("large_probe", "large_companion", "tailed_exact_knot"):
            result["gradient_forward"] = directional_check(model, x, 1)
            result["gradient_inverse"] = directional_check(model, independent, -1)
            assert max(result["gradient_forward"].values()) < 2e-6, (label, result["gradient_forward"])
            assert max(result["gradient_inverse"].values()) < 2e-6, (label, result["gradient_inverse"])
        for field in ("inverse_forward_relative", "forward_inverse_independent_relative",
                      "forward_logdet_error", "inverse_logdet_error", "logdet_closure",
                      "inverse_jacobian_product_error"):
            assert result[field] < 4e-11, (label, field, result[field])
        assert result["forward_jacobian_sign"] == result["inverse_jacobian_sign"] == 1
        if label in ("zero_probe", "zero_x"):
            assert torch.equal(model(x)[0], x)
            assert result["forward_full_logdet"] == 0
        if label == "tailed_exact_knot":
            assert torch.equal(model(x)[0][:, 1:], x[:, 1:])
        if label == "rank_one":
            source_feature_axis = x[0] / x[0].norm()
            y = model(x)[0]
            row_span_shift = relative_scaled(y - (y @ source_feature_axis).unsqueeze(-1) * source_feature_axis, y)
            assert row_span_shift > 1e-6
            result["relative_feature_row_span_shift"] = row_span_shift
        results[label] = result
    return results


def approach_zero():
    model = build(4)
    x = torch.randn(4, 4, dtype=torch.float64)
    direction = x[:, 0] / x[:, 0].norm()
    identity = torch.eye(x.numel(), dtype=x.dtype)
    findings = []
    for length in (1e-1, 1e-3, 1e-5, 1e-7, 0.0):
        x[:, 0] = direction * length
        differential = jacobian(model, x)
        mapped = model(x)[0]
        findings.append({
            "projected_length": length,
            "correction": float((mapped - x).detach().norm()),
            "jacobian_shift": float((differential - identity).norm()),
        })
    assert findings[-1]["jacobian_shift"] == 0
    for previous, current in zip(findings[:3], findings[1:4]):
        assert current["jacobian_shift"] < previous["jacobian_shift"] / 50
    return findings


@torch.no_grad()
def projection_representability():
    model = MovingFibreSpline(2, bins=5).double()
    model.log_widths.copy_(torch.tensor([[2, -1, 0, 0.2, 1]], dtype=torch.float64))
    model.log_heights.copy_(torch.tensor([[-2, 1, 0, 0.9, -1]], dtype=torch.float64))
    model.log_derivatives.copy_(torch.tensor([[1, -2, 0.5, 0]], dtype=torch.float64))
    basis = torch.tensor([[72, 36], [56, 12], [32, -30], [48, -48]], dtype=torch.float64)
    assert torch.dot(basis[:, 0], basis[:, 1]) == 0
    x = basis * 2.0**200
    projected = x[:, 0] / x[:, 0].abs().max()
    unit = projected * projected.square().sum().rsqrt()
    companion_scale = x[:, 1].abs().max()
    naive_coefficient = (unit * (x[:, 1] / companion_scale)).sum() * companion_scale
    gate = x[:, 0].square().sum() / (1 + x.square().sum())
    knots_x = spline_knots(model.log_widths, model.bound, gate=gate)
    knots_y = spline_knots(model.log_heights, model.bound, gate=gate)
    derivatives = spline_derivatives(model.log_derivatives, gate=gate)
    displacement, reference_logdet = rational_quadratic_spline(
        torch.zeros(1, 1, dtype=x.dtype), knots_x, knots_y, derivatives, model.bound, 1, displacement=True
    )
    y, logdet = model(x)
    _, inverse_logdet = model.inverse(y)
    assert naive_coefficient.abs() > 1e40
    assert displacement.abs() > 0.01
    assert (reference_logdet - logdet).abs() < 1e-12
    assert torch.equal(x, y)
    assert (logdet + inverse_logdet).abs() > 0.001
    return {
        "integer_columns": basis.tolist(),
        "amplitude": 2.0**200,
        "true_input_coefficient": 0.0,
        "naive_input_coefficient": float(naive_coefficient),
        "true_spline_displacement": float(displacement.squeeze()),
        "forward_logdet_error": float((reference_logdet - logdet).abs().squeeze()),
        "output_rounds_to_input": True,
        "logdet_closure_at_rounded_output": float((logdet + inverse_logdet).abs()),
    }


@torch.no_grad()
def precision():
    results = {}
    for dtype in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
        model = build(6)
        records = []
        for magnitude in (0.01, 1, 100):
            x = (torch.randn(2, 13, 6, dtype=torch.float64) * magnitude).to(dtype)
            t = torch.randn_like(x)
            y, determinant = model(x)
            recovered, inverse_determinant = model.inverse(y)
            inverse_recovered, _ = model(model.inverse(t)[0])
            forward_error = relative_scaled(recovered.double(), x.double())
            inverse_error = relative_scaled(inverse_recovered.double(), t.double())
            tolerance = {torch.float64: 3e-13, torch.float32: 4e-6, torch.float16: 0.002, torch.bfloat16: 0.012}[dtype]
            assert max(forward_error, inverse_error) < tolerance
            records.append({
                "magnitude": magnitude,
                "forward_roundtrip_relative": forward_error,
                "inverse_roundtrip_relative": inverse_error,
                "logdet_closure": float((determinant + inverse_determinant).abs().max()),
            })
        results[str(dtype)] = records
    return results


def main():
    torch.manual_seed(20261202)
    torch.set_num_threads(2)
    results = cases()
    report = {
        "seed": 20261202,
        "cases": results,
        "approach_zero": approach_zero(),
        "precision": precision(),
        "projection_representability": projection_representability(),
    }
    path = Path(__file__).parent / "results" / "moving_fibre_spline_checks.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for label, result in results.items():
        print(label, f"logdet error {result['forward_logdet_error']:.3g}",
              f"condition {result['condition']:.3g}", f"Gram drift {result['gram_drift']:.3g}")
    print("extreme ambient-rounding logdet closure", report["projection_representability"]["logdet_closure_at_rounded_output"])


if __name__ == "__main__":
    main()
