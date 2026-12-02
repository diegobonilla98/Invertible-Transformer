import json
from pathlib import Path

import torch

from src.architectures.spline_transport import (
    SplineFeatureTransport,
    SplineTransport,
    rational_quadratic_spline,
    spline_derivatives,
    spline_knots,
)
from src.evaluators.mathematics import directional_check, examine, relative_error


ROOT = Path(__file__).parent / "results"


@torch.no_grad()
def initialize(model, deviation):
    for parameter in model.parameters():
        parameter.normal_(0, deviation)


def maximum_error(actual, expected):
    return float((actual - expected).detach().abs().max())


def check_identity(features):
    x = torch.randn(2, 4, 17, features, dtype=torch.float64) * 4
    records = {}
    for factory in (SplineTransport, SplineFeatureTransport):
        model = factory(features).double()
        y, logdet = model(x)
        inverse, inverse_logdet = model.inverse(x)
        record = {
            "forward": maximum_error(y, x),
            "inverse": maximum_error(inverse, x),
            "forward_logdet": maximum_error(logdet, 0),
            "inverse_logdet": maximum_error(inverse_logdet, 0),
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
        }
        assert max(error for name, error in record.items() if name != "parameters") < 1e-12
        assert logdet.shape == x.shape[:-2]
        records[factory.__name__] = record
    return records


def check_knots(model):
    x_knots = model._knots(model.log_widths).detach().mT
    y_knots = model._knots(model.log_heights).detach().mT
    interior = torch.exp(2 * (model.log_derivatives / 2).tanh()).detach().mT
    edge = torch.ones_like(interior[:1])
    derivatives = torch.cat((edge, interior, edge))
    x = x_knots[:, None, :].clone().requires_grad_()
    y = y_knots[:, None, :].clone().requires_grad_()
    forward, logdet = model(x)
    inverse, inverse_logdet = model.inverse(y)
    derivative = torch.autograd.grad(forward.sum(), x)[0]
    inverse_derivative = torch.autograd.grad(inverse.sum(), y)[0]
    record = {
        "forward_knot_value": maximum_error(forward[:, 0], y_knots),
        "inverse_knot_value": maximum_error(inverse[:, 0], x_knots),
        "forward_knot_derivative": maximum_error(derivative[:, 0], derivatives),
        "inverse_knot_derivative": maximum_error(inverse_derivative[:, 0], derivatives.reciprocal()),
        "knot_logdet": maximum_error(logdet, derivatives.log().sum(dim=-1)),
        "knot_logdet_closure": maximum_error(logdet + inverse_logdet, 0),
    }
    assert max(record.values()) < 2e-12
    return record


def check_tails(model):
    values = torch.tensor([-1e14, -3.2, 3.2, 1e14], dtype=torch.float64).unsqueeze(-1)
    x = values.repeat(1, model.features)
    y, logdet = model(x)
    inverse, inverse_logdet = model.inverse(x)
    record = {
        "forward_tail_value": maximum_error(y, x),
        "inverse_tail_value": maximum_error(inverse, x),
        "forward_tail_logdet": maximum_error(logdet, 0),
        "inverse_tail_logdet": maximum_error(inverse_logdet, 0),
    }
    assert all(value == 0 for value in record.values())
    return record


def check_saturated_parameters(features):
    records = {}
    for dtype in (torch.float64, torch.float32):
        model = SplineTransport(features).to(dtype=dtype)
        with torch.no_grad():
            model.log_widths.fill_(-100)
            model.log_widths[:, 1].fill_(100)
            model.log_heights.fill_(-100)
            model.log_heights[:, 6].fill_(100)
            model.log_derivatives[:, ::2].fill_(100)
            model.log_derivatives[:, 1::2].fill_(-100)
        x = torch.linspace(-3.1, 3.1, 2048, dtype=dtype).unsqueeze(-1).repeat(1, features).requires_grad_()
        y, logdet = model(x)
        reconstructed, inverse_logdet = model.inverse(y)
        jacobian = torch.autograd.grad(y.sum(), x)[0]
        record = {
            "max_reconstruction_error": maximum_error(reconstructed, x),
            "logdet_closure_per_coordinate": float((logdet + inverse_logdet).detach().abs() / x.numel()),
            "minimum_derivative": float(jacobian.detach().min()),
            "maximum_derivative": float(jacobian.detach().max()),
        }
        assert torch.isfinite(y).all() and torch.isfinite(jacobian).all()
        assert record["minimum_derivative"] > 0
        assert record["max_reconstruction_error"] < (2e-11 if dtype == torch.float64 else 2e-3)
        records[str(dtype)] = record
    return records


def check_reduced_precision(model):
    records = {}
    for dtype in (torch.float16, torch.bfloat16):
        reduced = SplineFeatureTransport(3).to(dtype=dtype)
        reduced.load_state_dict(model.state_dict())
        x = (torch.randn(2, 3, 32, 3) * 1.6).to(dtype).requires_grad_()
        y, logdet = reduced(x)
        inverse, inverse_logdet = reduced.inverse(y)
        (y.float().square().mean() + logdet.mean()).backward()
        record = {
            "reconstruction_relative": relative_error(inverse.float(), x.float()),
            "logdet_closure_per_coordinate": maximum_error(logdet + inverse_logdet, 0) / x[0, 0].numel(),
            "state_dtype_retained": y.dtype == dtype and inverse.dtype == dtype,
            "internal_logdet_dtype": str(logdet.dtype),
            "finite_input_gradient": bool(torch.isfinite(x.grad).all()),
            "finite_parameter_gradients": all(
                parameter.grad is not None and torch.isfinite(parameter.grad).all()
                for parameter in reduced.parameters()
            ),
        }
        assert record["state_dtype_retained"] and logdet.dtype == torch.float32
        assert record["finite_input_gradient"] and record["finite_parameter_gradients"]
        assert record["reconstruction_relative"] < 0.02
        records[str(dtype)] = record
    return records


def check_batched_kernel():
    dtype = torch.float64
    gate = torch.rand(4, 3, 1, dtype=dtype)
    gate[0].zero_()
    gate.requires_grad_()
    width = torch.randn(3, 8, dtype=dtype).requires_grad_()
    height = torch.randn(3, 8, dtype=dtype).requires_grad_()
    inner = torch.randn(3, 7, dtype=dtype).requires_grad_()
    bound = 3.0
    x_knots = spline_knots(width, bound, gate=gate)
    y_knots = spline_knots(height, bound, gate=gate)
    derivatives = spline_derivatives(inner, gate=gate)
    x = torch.linspace(-1.9, 2.1, 12, dtype=dtype).reshape(4, 3, 1).requires_grad_()
    y, logdet = rational_quadratic_spline(x, x_knots, y_knots, derivatives, bound, 1)
    restored, inverse_logdet = rational_quadratic_spline(y, x_knots, y_knots, derivatives, bound, -1)
    delta, delta_logdet = rational_quadratic_spline(x, x_knots, y_knots, derivatives, bound, 1, displacement=True)
    inverse_delta, inverse_delta_logdet = rational_quadratic_spline(
        y, x_knots, y_knots, derivatives, bound, -1, displacement=True
    )
    zero_gate_gradient = torch.autograd.grad((delta[0] + delta_logdet[0]).sum(), x, retain_graph=True)[0]
    input_gradient = torch.autograd.grad(y.sum(), x, retain_graph=True)[0]
    parameter_gradients = torch.autograd.grad(y.square().sum() + logdet.square().sum(), (width, height, inner, gate))
    record = {
        "input_shape": list(x.shape),
        "knot_shape": list(x_knots.shape),
        "point_logdet_shape": list(logdet.shape),
        "zero_gate_identity_error": maximum_error(y[0], x[0]),
        "zero_gate_logdet_error": maximum_error(logdet[0], 0),
        "max_roundtrip_error": maximum_error(restored, x),
        "max_logdet_closure": maximum_error(logdet + inverse_logdet, 0),
        "max_derivative_error": maximum_error(input_gradient, logdet.exp()),
        "forward_displacement_error": maximum_error(x + delta, y),
        "inverse_displacement_error": maximum_error(y + inverse_delta, restored),
        "forward_displacement_logdet_error": maximum_error(delta_logdet, logdet),
        "inverse_displacement_logdet_error": maximum_error(inverse_delta_logdet, inverse_logdet),
        "zero_gate_displacement_error": maximum_error(delta[0], 0),
        "zero_gate_displacement_logdet_error": maximum_error(delta_logdet[0], 0),
        "zero_gate_displacement_and_logdet_input_gradient": maximum_error(zero_gate_gradient, 0),
        "finite_parameter_gradients": all(bool(torch.isfinite(gradient).all()) for gradient in parameter_gradients),
        "parameter_gradient_norms": [float(gradient.norm()) for gradient in parameter_gradients],
    }
    assert y.shape == logdet.shape == x.shape
    assert max(record[key] for key in ("zero_gate_identity_error", "zero_gate_logdet_error", "max_roundtrip_error",
                                      "max_logdet_closure", "max_derivative_error", "forward_displacement_error",
                                      "inverse_displacement_error", "forward_displacement_logdet_error",
                                      "inverse_displacement_logdet_error")) < 2e-12
    assert max(record[key] for key in ("zero_gate_displacement_error", "zero_gate_displacement_logdet_error",
                                      "zero_gate_displacement_and_logdet_input_gradient")) == 0
    assert record["finite_parameter_gradients"] and min(record["parameter_gradient_norms"]) > 0
    return record


def main():
    torch.manual_seed(62817)
    torch.set_num_threads(2)
    feature_model = SplineFeatureTransport(3).double()
    spline = SplineTransport(3).double()
    initialize(feature_model, 0.24)
    initialize(spline, 1.2)
    x = torch.randn(5, 3, dtype=torch.float64)
    independent_y = torch.randn_like(x) * 2
    checks = {
        "identity": check_identity(3),
        "knots": check_knots(spline),
        "tails": check_tails(spline),
        "saturated": check_saturated_parameters(3),
        "reduced_precision": check_reduced_precision(feature_model),
    }
    for model in (spline, feature_model):
        checks[type(model).__name__] = examine(model, x, independent_y)
        individual = checks[type(model).__name__]
        for metric in ("inverse_forward_relative", "forward_inverse_independent_relative",
                       "forward_logdet_error", "inverse_logdet_error", "logdet_closure",
                       "inverse_jacobian_product_error"):
            assert individual[metric] < 2e-11
        for direction in (1, -1):
            gradient = directional_check(model, x if direction == 1 else independent_y, direction)
            assert max(gradient.values()) < 2e-7
            individual[f"finite_difference_{direction}"] = gradient
    checks["batched_kernel"] = check_batched_kernel()
    destination = ROOT / "spline_transport_checks.json"
    destination.write_text(json.dumps(checks, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print({name: checks[name] for name in ("knots", "saturated", "reduced_precision")})


if __name__ == "__main__":
    main()
