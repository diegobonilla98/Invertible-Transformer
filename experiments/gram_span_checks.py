import json
from pathlib import Path

import torch

from experiments.gram_adaptive_checks import relative_scaled
from src.candidates.gram_span import GramSpanAdaptive, _CubicRayInverse
from src.evaluators.mathematics import directional_check, examine


def full_rank_reference(model, x):
    probes = x @ model._basis(x)
    span, _ = torch.linalg.qr(probes, mode="reduced")
    total = x.square().sum()
    determinant = torch.linalg.det(probes.mT @ probes) / (1 + total).square()
    beta = 4 * model.strength_bound * model.raw_strength.to(x).tanh()
    root = (1 + beta * determinant).sqrt()
    return x + (root - 1) * (span @ (span.mT @ x))


def jacobian_cases():
    cases = {}
    settings = (
        ("tall", 5, 3, 0.62, True),
        ("wide", 3, 5, -0.75, True),
        ("singleton", 1, 4, -0.899, False),
        ("large_square", 2, 2, -0.899, False),
        ("identity", 4, 3, 0.0, False),
        ("zero_x", 3, 5, 0.44, True),
        ("rank_one_probe", 3, 5, -0.7, False),
        ("rank_one", 5, 4, -0.84, True),
        ("rank_one_basis", 4, 5, 0.75, True),
    )
    for label, tokens, features, gain, trainable in settings:
        x = torch.randn(tokens, features, dtype=torch.float64)
        if label == "zero_x":
            x.zero_()
        if label == "rank_one_probe":
            x[:, 1].zero_()
        if label == "rank_one":
            x = x[:, :1] @ x[:1, :]
        if label == "large_square":
            x = torch.eye(2, dtype=torch.float64) * 1e60
        independent = torch.randn_like(x) * 1.3
        model = GramSpanAdaptive(features, gain, trainable_basis=trainable).double()
        if label == "rank_one_basis":
            with torch.no_grad():
                model.raw_basis[:, 1].copy_(model.raw_basis[:, 0])
        report = examine(model, x, independent)
        if label not in ("singleton", "large_square"):
            report["forward_gradient"] = directional_check(model, x)
            report["inverse_gradient"] = directional_check(model, independent, -1)
            assert max(report["forward_gradient"].values()) < 2e-7
            assert max(report["inverse_gradient"].values()) < 2e-7
        if label in ("tall", "wide", "large_square"):
            mapped = model(x)[0]
            report["dense_projector_reference"] = relative_scaled(mapped, full_rank_reference(model, x))
            assert report["dense_projector_reference"] < 2e-12
        for field in ("inverse_forward_relative", "forward_inverse_independent_relative",
                      "forward_logdet_error", "inverse_logdet_error", "logdet_closure",
                      "inverse_jacobian_product_error"):
            assert report[field] < 2e-12, (label, field, report[field])
        assert report["forward_jacobian_sign"] == report["inverse_jacobian_sign"] == 1
        cases[label] = report
    return cases


def cubic_derivative_check():
    values = torch.tensor([-0.13, -1e-12, 0.0, 1e-12, 0.1], dtype=torch.float64, requires_grad=True)
    roots = _CubicRayInverse.apply(values)
    derivatives, = torch.autograd.grad(roots.sum(), values, create_graph=True)
    seconds, = torch.autograd.grad(derivatives.sum(), values)
    absolute_residual = (roots.detach() * (1 + roots.detach()).square() - values.detach()).abs()
    assert absolute_residual.max() < 1e-15
    assert derivatives[2] == 1.0 and seconds[2] == -4.0
    return {
        "root_absolute_residuals": absolute_residual.tolist(),
        "at_zero_first_derivative": float(derivatives[2].detach()),
        "at_zero_second_derivative": float(seconds[2].detach()),
    }


def main():
    torch.manual_seed(20261202)
    torch.set_num_threads(2)
    cases = jacobian_cases()
    result = {"seed": 20261202, "cases": cases, "cubic": cubic_derivative_check()}
    path = Path(__file__).parent / "results" / "gram_span_checks.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for label, report in cases.items():
        print(label, f"logdet error {report['forward_logdet_error']:.3g}",
              f"condition {report['condition']:.3g}", f"Gram drift {report['gram_drift']:.3g}")


if __name__ == "__main__":
    main()
