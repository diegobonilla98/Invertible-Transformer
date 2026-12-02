import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.cuda import libdevice

from src.candidates.grouped_quadratic_fibre import quadratic_spline_displacement


@triton.jit
def _interior(logits, gate, row, live, bins: tl.constexpr, tile: tl.constexpr, maximum: tl.constexpr):
    column = 1 + tl.arange(0, tile)
    interior = column < bins
    offsets = row[:, None] * (bins - 1) + column[None, :] - 1
    response = libdevice.tanh(tl.load(logits + offsets, live[:, None] & interior[None, :], 0))
    mean = tl.sum(response, 1) / (bins - 1)
    centered = tl.where(interior[None, :], response - mean[:, None], 0)
    gate_value = tl.load(gate + row, live, 0)
    deviation = (0.5 * maximum) * gate_value[:, None] * centered
    return column, offsets, response, centered, gate_value, deviation


@triton.jit
def _quadratic_rows(values, logits, gate, displacement, logdet, selected, fractions, rows,
                    bins: tl.constexpr, bound: tl.constexpr, maximum: tl.constexpr, inverse: tl.constexpr,
                    row_tile: tl.constexpr, bin_tile: tl.constexpr):
    row = tl.program_id(0) * row_tile + tl.arange(0, row_tile)
    live = row < rows
    value = tl.load(values + row, live, 0)
    inside = tl.abs(value) < bound
    clipped = tl.maximum(-bound, tl.minimum(bound, value))
    step: tl.constexpr = (bound / bins) * 2
    column, _, _, _, _, deviation = _interior(logits, gate, row, live, bins, bin_tile, maximum)
    shift = step * (tl.cumsum(deviation, axis=1) - 0.5 * deviation)
    if inverse:
        knot = step * column.to(value.dtype) - bound + shift
        index = tl.sum(((column[None, :] < bins) & (knot <= clipped[:, None])).to(tl.int32), 1)
    else:
        index = tl.minimum((bins * (0.5 + 0.5 * (clipped / bound))).to(tl.int32), bins - 1)
    left = column[None, :] == index[:, None]
    high = column[None, :] == index[:, None] + 1
    anchor_move = tl.sum(tl.where(left, shift, 0), 1)
    low_dev = tl.sum(tl.where(left, deviation, 0), 1)
    high_dev = tl.sum(tl.where(high, deviation, 0), 1)
    change = high_dev - low_dev
    anchor = step * index.to(value.dtype) - bound
    if inverse:
        normalized = (clipped - (anchor + anchor_move)) / step
        left_slope = 1 + low_dev
        right_slope = 1 + high_dev
        proportion = tl.maximum(0, tl.minimum(1, 2 * normalized / (left_slope + right_slope)))
        root = tl.sqrt((1 - proportion) * left_slope * left_slope + proportion * right_slope * right_slope)
        fraction = 2 * normalized / (left_slope + root)
    else:
        fraction = (clipped - anchor) / step
    move = anchor_move + step * fraction * (low_dev + 0.5 * change * fraction)
    log_slope = libdevice.log1p(low_dev + change * fraction)
    sign: tl.constexpr = -1 if inverse else 1
    tl.store(displacement + row, tl.where(inside, sign * move, 0), live)
    tl.store(logdet + row, tl.where(inside, sign * log_slope, 0), live)
    tl.store(selected + row, tl.where(inside, index, -1), live)
    tl.store(fractions + row, fraction, live)


@triton.jit
def _quadratic_rows_backward(logits, gate, selected, fractions, move_grad, logdet_grad, value_grad, table_grad,
                             gate_grad, rows, bins: tl.constexpr, bound: tl.constexpr, maximum: tl.constexpr,
                             inverse: tl.constexpr, row_tile: tl.constexpr, bin_tile: tl.constexpr):
    row = tl.program_id(0) * row_tile + tl.arange(0, row_tile)
    live = row < rows
    index = tl.load(selected + row, live, -1)
    inside = index >= 0
    fraction = tl.load(fractions + row, live, 0)
    delta = tl.load(move_grad + row, live & inside, 0)
    ell = tl.load(logdet_grad + row, live & inside, 0)
    column, offsets, raw, centered, gate_value, deviation = _interior(logits, gate, row, live, bins, bin_tile, maximum)
    step: tl.constexpr = (bound / bins) * 2
    left_dev = tl.sum(tl.where(column[None, :] == index[:, None], deviation, 0), 1)
    right_dev = tl.sum(tl.where(column[None, :] == index[:, None] + 1, deviation, 0), 1)
    slope_delta = left_dev + (right_dev - left_dev) * fraction
    second = (right_dev - left_dev) / step
    slope = 1 + slope_delta
    if inverse:
        input_derivative = -delta * slope_delta / slope - ell * second / (slope * slope)
        move_weight = (-delta + ell * second / slope) / slope
        log_weight = -ell / slope
    else:
        input_derivative = delta * slope_delta + ell * second / slope
        move_weight = delta
        log_weight = ell / slope
    relative = (index[:, None] - column[None, :]).to(fraction.dtype) + fraction[:, None]
    rising = tl.maximum(0, tl.minimum(1, 1 + relative))
    falling = tl.maximum(0, tl.minimum(1, 1 - relative))
    area = tl.where(relative < 0, 0.5 * rising * rising, 1 - 0.5 * falling * falling)
    hat = tl.maximum(0, 1 - tl.abs(relative))
    sensitivity = tl.where(column[None, :] < bins, move_weight[:, None] * step * area + log_weight[:, None] * hat, 0)
    sensitivity_mean = tl.sum(sensitivity, 1) / (bins - 1)
    table_derivative = (0.5 * maximum) * gate_value[:, None] * (sensitivity - sensitivity_mean[:, None]) * (1 - raw * raw)
    gate_derivative = (0.5 * maximum) * tl.sum(sensitivity * centered, 1)
    tl.store(value_grad + row, tl.where(inside, input_derivative, 0), live)
    tl.store(table_grad + offsets, table_derivative, live[:, None] & (column[None, :] < bins))
    tl.store(gate_grad + row, gate_derivative, live)


class FusedQuadraticSpline(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, logits, gate, bound, maximum, direction):
        rows = values.numel()
        bins = logits.shape[-1] + 1
        shape = (*values.shape, 1)
        displacement, logdet, fraction = (values.new_empty(shape) for _ in range(3))
        selected = torch.empty(shape, dtype=torch.int32, device=values.device)
        tile = 32
        _quadratic_rows[(triton.cdiv(rows, tile),)](
            values, logits, gate, displacement, logdet, selected, fraction, rows, bins, bound, maximum,
            direction == -1, tile, triton.next_power_of_2(bins - 1), enable_fp_fusion=False,
        )
        ctx.save_for_backward(logits, gate, selected, fraction)
        ctx.options = (bound, maximum, direction)
        return displacement, logdet

    @staticmethod
    @once_differentiable
    def backward(ctx, move_grad, logdet_grad):
        logits, gate, selected, fraction = ctx.saved_tensors
        bound, maximum, direction = ctx.options
        rows, bins = selected.numel(), logits.shape[-1] + 1
        values_gradient = fraction.new_empty(fraction.shape[:-1])
        logits_gradient, gate_gradient = torch.empty_like(logits), torch.empty_like(gate)
        tile = 32
        _quadratic_rows_backward[(triton.cdiv(rows, tile),)](
            logits, gate, selected, fraction, move_grad.contiguous(), logdet_grad.contiguous(), values_gradient,
            logits_gradient, gate_gradient, rows, bins, bound, maximum, direction == -1, tile,
            triton.next_power_of_2(bins - 1), enable_fp_fusion=False,
        )
        return values_gradient, logits_gradient, gate_gradient, None, None, None


def fused_quadratic_spline(values, logits, gate, bound, max_deviation, direction):
    if (not values.is_cuda or values.dtype not in (torch.float32, torch.float64) or values.numel() == 0
            or logits.shape[:-1] != values.shape or values.dtype != logits.dtype or values.dtype != gate.dtype
            or logits.shape[-1] > 31):
        return quadratic_spline_displacement(values, logits, gate, bound, max_deviation, direction)
    gate = gate.expand(*values.shape, 1).contiguous()
    return FusedQuadraticSpline.apply(values.contiguous(), logits.contiguous(), gate, bound, max_deviation, direction)
