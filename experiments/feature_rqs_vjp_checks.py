import json
from pathlib import Path

import torch

from src.architectures.fused_feature_rqs import fused_feature_rqs
from src.architectures.spline_transport import rational_quadratic_spline, spline_derivatives, spline_knots


SEED = 64057
OUTPUT = Path(__file__).parent / "results" / "feature_rqs_vjp_checks.json"


@torch.no_grad()
def algebraic_vjp(values, x_knots, y_knots, derivatives, bound, direction, state_cotangent, logdet_cotangent):
    inside = values.abs() <= bound
    inputs = values.clamp(-bound, bound)
    left = torch.searchsorted(x_knots if direction == 1 else y_knots, inputs, right=True)
    left = left.clamp(1, x_knots.shape[-1] - 1) - 1
    right = left + 1
    x0, x1, y0, y1, d0, d1 = (
        table.gather(-1, side) for table in (x_knots, y_knots, derivatives) for side in (left, right)
    )
    width, height = x1 - x0, y1 - y0
    slope = height / width
    if direction == 1:
        fraction = (inputs - x0) / width
        complement = (x1 - inputs) / width
    else:
        y_ratio, y_complement = (inputs - y0) / height, (y1 - inputs) / height
        offset = d0 * y_complement - d1 * y_ratio
        radical = (offset.square() + 4 * slope.square() * y_ratio * y_complement).sqrt()
        numerator = torch.where(offset >= 0, 2 * slope * y_ratio, radical - offset)
        remainder = torch.where(offset >= 0, radical + offset, 2 * slope * y_complement)
        fraction = numerator / (numerator + remainder)
        complement = remainder / (numerator + remainder)
    square, opposite_square = fraction.square(), complement.square()
    cross = fraction * complement
    squared_sum = square + opposite_square
    denom = slope * squared_sum + (d0 + d1) * cross
    positive = d1 * square + 2 * slope * cross + d0 * opposite_square
    target_fraction = (slope * square + d0 * cross) / denom
    target_complement = (slope * opposite_square + d1 * cross) / denom
    map_slope = (slope / denom).square() * positive
    positive_fraction = 2 * (d1 * fraction + slope * (complement - fraction) - d0 * complement)
    denom_fraction = (d0 + d1 - 2 * slope) * (complement - fraction)
    log_fraction = positive_fraction / positive - 2 * denom_fraction / denom
    if direction == 1:
        input_weight = state_cotangent * map_slope + logdet_cotangent * log_fraction / width
        value_weight, log_weight = state_cotangent, logdet_cotangent
    else:
        input_weight = (state_cotangent - logdet_cotangent * log_fraction / width) / map_slope
        value_weight, log_weight = -input_weight, -logdet_cotangent
    ratio_slope = cross * (d1 * square - d0 * opposite_square) / denom.square()
    log_slope = 2 / slope + 2 * cross / positive - 2 * squared_sum / denom
    through_slope = value_weight * height * ratio_slope + log_weight * log_slope
    through_fraction = value_weight * width * map_slope + log_weight * log_fraction
    scale = value_weight * height * cross / denom
    contributions = (
        ((slope * through_slope - complement * through_fraction) / width,
         (-slope * through_slope - fraction * through_fraction) / width),
        (value_weight * target_complement - through_slope / width,
         value_weight * target_fraction + through_slope / width),
        (scale * target_complement + log_weight * (opposite_square / positive - 2 * cross / denom),
         -scale * target_fraction + log_weight * (square / positive - 2 * cross / denom)),
    )
    table_gradients = [
        torch.zeros_like(x_knots).scatter_add_(-1, left, torch.where(inside, low, 0))
        .scatter_add_(-1, right, torch.where(inside, high, 0))
        for low, high in contributions
    ]
    return torch.where(inside, input_weight, state_cotangent), *table_gradients


def discrepancies(expected, manual):
    fields = ("input", "x_knots", "y_knots", "derivative_knots")
    return {
        key: {"absolute": float((actual - reference).abs().max()),
              "normalized": float(((actual - reference).abs() / (1 + reference.abs())).max())}
        for key, reference, actual in zip(fields, expected, manual)
    }


def fixture(dtype, bins, width_scale, direction, bound, mode):
    features, points = 4, 277
    x_logits = width_scale * torch.randn(features, bins, dtype=dtype)
    y_logits = width_scale * torch.randn_like(x_logits)
    d_logits = width_scale * torch.randn(features, bins - 1, dtype=dtype)
    knots = (spline_knots(x_logits, bound), spline_knots(y_logits, bound), spline_derivatives(d_logits))
    control = knots[0] if direction == 1 else knots[1]
    random = torch.rand(features, points - control.shape[-1] - 2, dtype=dtype)
    values = torch.cat(((random - 0.5) * 3 * bound, control, control[:, :1] - bound, control[:, -1:] + bound), dim=-1)
    values, *tables = (v.detach().requires_grad_() for v in (values, *knots))
    forward = rational_quadratic_spline(values, *tables, bound, direction)
    fallback = fused_feature_rqs(values, *tables, bound, direction)
    assert all(torch.equal(a, b) for a, b in zip(forward, fallback))
    map_cotangent = torch.randn_like(values) if mode != "logdet_only" else torch.zeros_like(values)
    log_cotangent = torch.randn_like(values) if mode != "map_only" else torch.zeros_like(values)
    cotangents = (map_cotangent, log_cotangent)
    automatic = torch.autograd.grad(forward, (values, *tables), cotangents)
    manual = algebraic_vjp(values, *tables, bound, direction, *cotangents)
    result = discrepancies(automatic, manual)
    tolerance = 8e-4 if dtype == torch.float32 else 2e-10
    assert max(row["normalized"] for row in result.values()) < tolerance, (dtype, bins, width_scale, direction, mode, result)
    return {"dtype": str(dtype), "bins": bins, "logit_scale": width_scale, "direction": direction,
            "cotangent": mode, "errors": result}


def parameter_chain():
    dtype, features, bins, bound, points = torch.float64, 5, 8, 3.0, 134
    widths = torch.randn(features, bins, dtype=dtype, requires_grad=True)
    heights = torch.randn_like(widths, requires_grad=True)
    slopes = torch.randn(features, bins - 1, dtype=dtype, requires_grad=True)
    tables = (spline_knots(widths, bound), spline_knots(heights, bound), spline_derivatives(slopes))
    logits = (widths, heights, slopes)
    values = torch.randn(features, points, dtype=dtype)
    cotangents = (torch.randn_like(values), torch.randn_like(values))
    rows = []
    for direction in (1, -1):
        forward = rational_quadratic_spline(values, *tables, bound, direction)
        automatic = torch.autograd.grad(forward, logits, cotangents, retain_graph=True)
        manual_vjp = algebraic_vjp(values, *tables, bound, direction, *cotangents)
        reconstructed = torch.autograd.grad(tables, logits, manual_vjp[1:], retain_graph=True)
        errors = [float((reference - result).abs().max()) for reference, result in zip(automatic, reconstructed)]
        assert max(errors) < 1e-10
        rows.append({"direction": direction, "log_widths": errors[0], "log_heights": errors[1], "log_slopes": errors[2]})
    return rows


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    rows = [
        fixture(dtype, bins, width_scale, direction, 3.0, mode)
        for dtype in (torch.float32, torch.float64)
        for bins in (2, 4, 7, 8, 16, 32)
        for width_scale in (0.0, 1.0, 16.0)
        for direction in (1, -1)
        for mode in ("mixed", "map_only", "logdet_only")
    ]
    data = {"seed": SEED, "device": "cpu", "torch": str(torch.__version__), "table_vjp": rows,
            "parameter_chain": parameter_chain()}
    OUTPUT.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
