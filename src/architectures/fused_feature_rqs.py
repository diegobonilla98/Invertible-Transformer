import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.cuda import libdevice

from src.architectures.spline_transport import rational_quadratic_spline


@triton.jit
def _bin_state(values, x_knots, y_knots, derivatives, points, knots: tl.constexpr, steps: tl.constexpr,
               bound: tl.constexpr, inverse: tl.constexpr, tile: tl.constexpr):
    feature = tl.program_id(0)
    point = tl.program_id(1) * tile + tl.arange(0, tile)
    live = point < points
    address = feature * points + point
    value = tl.load(values + address, live, 0)
    inside = tl.abs(value) <= bound
    clipped = tl.maximum(-bound, tl.minimum(bound, value))
    left = tl.full((tile,), 0, tl.int32)
    right = tl.full((tile,), knots - 1, tl.int32)
    search = y_knots if inverse else x_knots
    knot_offset = feature * knots
    for _ in tl.static_range(steps):
        middle = (left + right + 1) // 2
        knot = tl.load(search + knot_offset + middle)
        accept = knot <= clipped
        left = tl.where(accept, middle, left)
        right = tl.where(accept, right, middle - 1)
    index = tl.minimum(left, knots - 2)
    k = knot_offset + index
    xl, xr = tl.load(x_knots + k), tl.load(x_knots + k + 1)
    yl, yr = tl.load(y_knots + k), tl.load(y_knots + k + 1)
    dl, dr = tl.load(derivatives + k), tl.load(derivatives + k + 1)
    width, height = xr - xl, yr - yl
    slope = height / width
    if inverse:
        ratio = (clipped - yl) / height
        opposite = (yr - clipped) / height
        middle = dl * opposite - dr * ratio
        radical = tl.sqrt(middle * middle + 4 * slope * slope * ratio * opposite)
        numerator = tl.where(middle >= 0, 2 * slope * ratio, radical - middle)
        remainder = tl.where(middle >= 0, radical + middle, 2 * slope * opposite)
        fraction = numerator / (numerator + remainder)
        complement = remainder / (numerator + remainder)
    else:
        fraction = (clipped - xl) / width
        complement = (xr - clipped) / width
    return address, live, inside, index, value, xl, xr, yl, yr, width, height, slope, dl, dr, fraction, complement


@triton.jit
def _geometry(slope, dl, dr, fraction, complement):
    tt, cc = fraction * fraction, complement * complement
    cross = fraction * complement
    squared_sum = tt + cc
    denominator = slope * squared_sum + (dl + dr) * cross
    derivative_weight = dr * tt + 2 * slope * cross + dl * cc
    mapped_fraction = (slope * tt + dl * cross) / denominator
    mapped_complement = (slope * cc + dr * cross) / denominator
    return tt, cc, cross, squared_sum, denominator, derivative_weight, mapped_fraction, mapped_complement


@triton.jit
def _rqs_forward(values, x_knots, y_knots, derivatives, output, logdet, points,
                 knots: tl.constexpr, steps: tl.constexpr, bound: tl.constexpr,
                 inverse: tl.constexpr, tile: tl.constexpr):
    address, live, inside, _, value, xl, xr, yl, yr, width, height, slope, dl, dr, t, c = _bin_state(
        values, x_knots, y_knots, derivatives, points, knots, steps, bound, inverse, tile
    )
    _, _, _, _, denominator, derivative_weight, mapped_fraction, mapped_complement = _geometry(slope, dl, dr, t, c)
    if inverse:
        mapped = tl.where(t <= 0.5, xl + width * t, xr - width * c)
    else:
        mapped = tl.where(t <= 0.5, yl + height * mapped_fraction, yr - height * mapped_complement)
    point_logdet = 2 * libdevice.log(slope) + libdevice.log(derivative_weight) - 2 * libdevice.log(denominator)
    sign: tl.constexpr = -1 if inverse else 1
    tl.store(output + address, tl.where(inside, mapped, value), live)
    tl.store(logdet + address, tl.where(inside, sign * point_logdet, 0), live)


@triton.jit
def _rqs_backward(values, x_knots, y_knots, derivatives, map_gradient, logdet_gradient, value_gradient, partials,
                  points, blocks, knots: tl.constexpr, steps: tl.constexpr, bound: tl.constexpr,
                  inverse: tl.constexpr, tile: tl.constexpr, knot_tile: tl.constexpr):
    address, live, inside, index, _, _, _, _, _, width, height, slope, dl, dr, t, c = _bin_state(
        values, x_knots, y_knots, derivatives, points, knots, steps, bound, inverse, tile
    )
    grad = tl.load(map_gradient + address, live, 0)
    ell = tl.load(logdet_gradient + address, live & inside, 0)
    tt, cc, cross, squared_sum, denominator, derivative_weight, mapped_fraction, mapped_complement = _geometry(
        slope, dl, dr, t, c
    )
    ratio = slope / denominator
    map_slope = ratio * ratio * derivative_weight
    slope_denominator = (dl + dr - 2 * slope) * (c - t)
    slope_weight = 2 * (dr * t + slope * (c - t) - dl * c)
    log_fraction = slope_weight / derivative_weight - 2 * slope_denominator / denominator
    log_input = log_fraction / width
    if inverse:
        input_derivative = (grad - ell * log_input) / map_slope
        value_weight = -input_derivative
        log_weight = -ell
    else:
        input_derivative = grad * map_slope + ell * log_input
        value_weight = grad
        log_weight = ell

    fraction_slope = (cross / denominator) * ((dr * tt - dl * cc) / denominator)
    log_slope = 2 / slope + 2 * cross / derivative_weight - 2 * squared_sum / denominator
    slope_gradient = value_weight * height * fraction_slope + log_weight * log_slope
    fraction_gradient = value_weight * width * map_slope + log_weight * log_fraction
    x_left = (slope * slope_gradient - c * fraction_gradient) / width
    x_right = (-slope * slope_gradient - t * fraction_gradient) / width
    y_left = value_weight * mapped_complement - slope_gradient / width
    y_right = value_weight * mapped_fraction + slope_gradient / width
    map_derivative = value_weight * height * cross / denominator
    dl_gradient = map_derivative * mapped_complement + log_weight * (cc / derivative_weight - 2 * cross / denominator)
    dr_gradient = -map_derivative * mapped_fraction + log_weight * (tt / derivative_weight - 2 * cross / denominator)
    tl.store(value_gradient + address, tl.where(inside, input_derivative, grad), live)

    knot = tl.arange(0, knot_tile)
    here = inside & live
    left = (knot[:, None] == index[None, :]) & here[None, :]
    right = (knot[:, None] == index[None, :] + 1) & here[None, :]
    dx = tl.sum(tl.where(left, x_left[None, :], tl.where(right, x_right[None, :], 0)), 1)
    dy = tl.sum(tl.where(left, y_left[None, :], tl.where(right, y_right[None, :], 0)), 1)
    dd = tl.sum(tl.where(left, dl_gradient[None, :], tl.where(right, dr_gradient[None, :], 0)), 1)
    base = (tl.program_id(0) * (3 * knots) + knot) * blocks + tl.program_id(1)
    tl.store(partials + base, dx, knot < knots)
    tl.store(partials + base + knots * blocks, dy, knot < knots)
    tl.store(partials + base + 2 * knots * blocks, dd, knot < knots)


class FusedFeatureRQS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, x_knots, y_knots, derivatives, bound, direction):
        features, points = values.shape
        knots = x_knots.shape[-1]
        tile = 128
        mapped = torch.empty_like(values)
        logdet = torch.empty_like(values)
        _rqs_forward[(features, triton.cdiv(points, tile))](
            values, x_knots, y_knots, derivatives, mapped, logdet, points,
            knots, (knots - 1).bit_length(), bound, direction == -1, tile, enable_fp_fusion=False,
        )
        ctx.save_for_backward(values, x_knots, y_knots, derivatives)
        ctx.options = (bound, direction)
        return mapped, logdet

    @staticmethod
    @once_differentiable
    def backward(ctx, map_gradient, logdet_gradient):
        values, x_knots, y_knots, derivatives = ctx.saved_tensors
        bound, direction = ctx.options
        features, points = values.shape
        knots = x_knots.shape[-1]
        tile = 128
        blocks = triton.cdiv(points, tile)
        partials = values.new_empty((features, 3, knots, blocks))
        value_gradient = torch.empty_like(values)
        _rqs_backward[(features, blocks)](
            values, x_knots, y_knots, derivatives, map_gradient.contiguous(), logdet_gradient.contiguous(),
            value_gradient, partials, points, blocks, knots, (knots - 1).bit_length(), bound, direction == -1, tile,
            triton.next_power_of_2(knots), enable_fp_fusion=False,
        )
        x_gradient, y_gradient, derivatives_gradient = partials.sum(dim=-1).unbind(dim=1)
        return value_gradient, x_gradient, y_gradient, derivatives_gradient, None, None


def fused_feature_rqs(values, x_knots, y_knots, derivatives, bound, direction):
    tables = (x_knots, y_knots, derivatives)
    if (not values.is_cuda or torch.version.cuda is None or values.dtype not in (torch.float32, torch.float64)
            or values.ndim != 2 or not values.numel()
            or x_knots.ndim != 2 or x_knots.shape[0] != values.shape[0] or not 2 <= x_knots.shape[1] <= 33
            or any(t.shape != x_knots.shape or t.dtype != values.dtype or t.device != values.device for t in tables)
            or direction not in (1, -1)):
        return rational_quadratic_spline(values, x_knots, y_knots, derivatives, bound, direction)
    blocks = triton.cdiv(values.shape[1], 128)
    if blocks > 65_535 or max(values.numel(), 3 * x_knots.numel() * blocks) >= 2**31:
        return rational_quadratic_spline(values, x_knots, y_knots, derivatives, bound, direction)
    return FusedFeatureRQS.apply(values.contiguous(), *(t.contiguous() for t in tables), bound, direction)
