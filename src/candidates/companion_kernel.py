import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.cuda import libdevice

from src.candidates.ball_companion_transport import BallCompanionTransport, spherical_ball_displacement


BALL_STRENGTH = 0.45 / (16 / (25 * math.sqrt(5)))


@triton.jit
def _row_offset(rows, bands: tl.constexpr, pairs: tl.constexpr, stride: tl.constexpr):
    pair = rows % pairs
    band = (rows // pairs) % bands
    batch = rows // (pairs * bands)
    return batch * stride[0] + band * stride[1] + pair * stride[2]


@triton.jit
def _ball_terms(x, raw, gate, gain: tl.constexpr):
    eligible = tl.min((tl.abs(x) <= 1).to(tl.int32), axis=1) > 0
    safe = tl.where(eligible[:, None], x, 0)
    radius = tl.sum(safe * safe, axis=1)
    shell = tl.maximum(1 - radius, 0) * eligible
    profile = shell * shell
    bounded = libdevice.tanh(raw)
    normalization = libdevice.rsqrt(1 + tl.sum(bounded * bounded, axis=1))
    unit = normalization[:, None] * bounded
    typed_gain = tl.full((1,), gain, x.dtype)
    amplitude = typed_gain * profile * gate
    strength = amplitude[:, None] * unit
    projection = tl.sum(safe * strength, axis=1)
    boost_norm = tl.sum(strength * strength, axis=1)
    boost = radius * boost_norm
    denominator_change = 2 * projection + boost
    denominator = 1 + denominator_change
    numerator = radius[:, None] * strength * (1 + projection[:, None]) - (projection + boost)[:, None] * safe
    displacement = (2 * numerator) / denominator[:, None]
    return (eligible, safe, radius, shell, profile, bounded, normalization, unit, amplitude, strength,
            projection, boost_norm, boost, denominator_change, denominator, displacement)


@triton.jit
def _ball_forward(x_ptr, p_ptr, g_ptr, y_ptr, l_ptr, count, gain: tl.constexpr,
                  bands: tl.constexpr, pairs: tl.constexpr, width: tl.constexpr,
                  x_stride: tl.constexpr, p_stride: tl.constexpr, g_stride: tl.constexpr,
                  block_rows: tl.constexpr, block_width: tl.constexpr):
    row = tl.program_id(0) * block_rows + tl.arange(0, block_rows)
    axis = tl.arange(0, block_width)
    live = row < count
    mask = live[:, None] & (axis[None, :] < width)
    x_index = _row_offset(row, bands, pairs, x_stride)[:, None] + axis[None, :] * x_stride[3]
    p_index = _row_offset(row, bands, pairs, p_stride)[:, None] + axis[None, :] * p_stride[3]
    x = tl.load(x_ptr + x_index, mask, 0)
    raw = tl.load(p_ptr + p_index, mask, 0)
    gate = tl.load(g_ptr + _row_offset(row, bands, pairs, g_stride), live, 0)
    (_, _, _, _, _, _, _, _, _, _, _, _, boost, denominator_change, _, displacement) = _ball_terms(x, raw, gate, gain)
    logdet = (width - 1) * (libdevice.log1p(-boost) - libdevice.log1p(denominator_change))
    tl.store(y_ptr + row[:, None] * width + axis[None, :], displacement, mask)
    tl.store(l_ptr + row, logdet, live)


@triton.jit
def _ball_backward(x_ptr, p_ptr, g_ptr, dy_ptr, dl_ptr, dx_ptr, dp_ptr, dg_ptr, count, gain: tl.constexpr,
                   bands: tl.constexpr, pairs: tl.constexpr, width: tl.constexpr,
                   x_stride: tl.constexpr, p_stride: tl.constexpr, g_stride: tl.constexpr,
                   dy_stride: tl.constexpr, dl_stride: tl.constexpr,
                   has_dy: tl.constexpr, has_dl: tl.constexpr,
                   block_rows: tl.constexpr, block_width: tl.constexpr):
    row = tl.program_id(0) * block_rows + tl.arange(0, block_rows)
    axis = tl.arange(0, block_width)
    live = row < count
    mask = live[:, None] & (axis[None, :] < width)
    x_index = _row_offset(row, bands, pairs, x_stride)[:, None] + axis[None, :] * x_stride[3]
    p_index = _row_offset(row, bands, pairs, p_stride)[:, None] + axis[None, :] * p_stride[3]
    x = tl.load(x_ptr + x_index, mask, 0)
    raw = tl.load(p_ptr + p_index, mask, 0)
    gate = tl.load(g_ptr + _row_offset(row, bands, pairs, g_stride), live, 0)
    (eligible, safe, radius, shell, profile, bounded, normalization, unit, amplitude, strength,
     projection, boost_norm, boost, _, denominator, displacement) = _ball_terms(x, raw, gate, gain)
    if has_dy:
        dy_index = _row_offset(row, bands, pairs, dy_stride)[:, None] + axis[None, :] * dy_stride[3]
        dy = tl.load(dy_ptr + dy_index, mask, 0)
    else:
        dy = tl.full((block_rows, block_width), 0, x.dtype)
    if has_dl:
        dl = tl.load(dl_ptr + _row_offset(row, bands, pairs, dl_stride), live, 0)
    else:
        dl = tl.full((block_rows,), 0, x.dtype)
    logdet_weight = (width - 1) * dl
    typed_gain = tl.full((1,), gain, x.dtype)
    numerator_adjoint = 2 * dy / denominator[:, None]
    denominator_adjoint = -(tl.sum(dy * displacement, axis=1) + logdet_weight) / denominator
    negative_direct = tl.sum(numerator_adjoint * safe, axis=1)
    strength_direct = tl.sum(numerator_adjoint * strength, axis=1)
    projection_adjoint = 2 * denominator_adjoint + radius * strength_direct - negative_direct
    boost_adjoint = denominator_adjoint - logdet_weight / (1 - boost) - negative_direct
    radius_adjoint = (1 + projection) * strength_direct + boost_adjoint * boost_norm
    strength_adjoint = (radius * (1 + projection))[:, None] * numerator_adjoint
    strength_adjoint += projection_adjoint[:, None] * safe + (2 * radius * boost_adjoint)[:, None] * strength
    amplitude_adjoint = tl.sum(strength_adjoint * unit, axis=1)
    gate_adjoint = typed_gain * profile * amplitude_adjoint
    radius_adjoint -= 2 * shell * typed_gain * gate * amplitude_adjoint
    state_adjoint = -(projection + boost)[:, None] * numerator_adjoint + projection_adjoint[:, None] * strength
    state_adjoint = (state_adjoint + 2 * radius_adjoint[:, None] * safe) * eligible[:, None]
    unit_adjoint = amplitude[:, None] * strength_adjoint
    normalized_component = tl.sum(unit_adjoint * unit, axis=1)
    raw_adjoint = normalization[:, None] * (unit_adjoint - normalized_component[:, None] * unit)
    raw_adjoint *= 1 - bounded * bounded
    output_index = row[:, None] * width + axis[None, :]
    tl.store(dx_ptr + output_index, state_adjoint, mask)
    tl.store(dp_ptr + output_index, raw_adjoint, mask)
    tl.store(dg_ptr + row, gate_adjoint, live)


def _strides(tensor):
    return (0,) * (4 - tensor.ndim) + tensor.stride()


def _geometry(values):
    shape = (1,) * (4 - values.ndim) + values.shape
    _, bands, pairs, width = shape
    count = values.numel() // width
    block_width = triton.next_power_of_2(width)
    block_rows = 128 // block_width
    grid = (triton.cdiv(count, block_rows),)
    return grid, count, bands, pairs, width, block_rows, block_width


class _FusedBall(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, parameters, gate, direction):
        output = values.new_empty(values.shape)
        logdet = values.new_empty(values.shape[:-1])
        grid, count, bands, pairs, width, block_rows, block_width = _geometry(values)
        _ball_forward[grid](
            values, parameters, gate, output, logdet, count, direction * BALL_STRENGTH, bands, pairs, width,
            _strides(values), _strides(parameters), _strides(gate.unsqueeze(-1)), block_rows, block_width,
            num_warps=4, enable_fp_fusion=False,
        )
        ctx.direction = direction
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(values, parameters, gate)
        return output, logdet

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output, grad_logdet):
        values, parameters, gate = ctx.saved_tensors
        dx = values.new_empty(values.shape)
        dp = parameters.new_empty(parameters.shape)
        dg = gate.new_empty(gate.shape)
        grid, count, bands, pairs, width, block_rows, block_width = _geometry(values)
        _ball_backward[grid](
            values, parameters, gate, grad_output if grad_output is not None else values,
            grad_logdet if grad_logdet is not None else gate, dx, dp, dg, count, ctx.direction * BALL_STRENGTH,
            bands, pairs, width, _strides(values), _strides(parameters), _strides(gate.unsqueeze(-1)),
            _strides(grad_output) if grad_output is not None else (0, 0, 0, 0),
            _strides(grad_logdet.unsqueeze(-1)) if grad_logdet is not None else (0, 0, 0, 0),
            grad_output is not None, grad_logdet is not None, block_rows, block_width,
            num_warps=4, enable_fp_fusion=False,
        )
        return dx, dp, dg, None


def fused_ball_displacement(values, parameters, gate, direction):
    supported = (
        direction in (-1, 1) and values.is_cuda and values.ndim in (2, 3, 4)
        and values.numel() != 0 and 2 <= values.shape[-1] <= 32
        and values.shape == parameters.shape and gate.shape == values.shape[:-1]
        and values.device == parameters.device == gate.device
        and values.dtype == parameters.dtype == gate.dtype and values.dtype in (torch.float32, torch.float64)
        and not torch._C._are_functorch_transforms_active()
    )
    if supported:
        with torch.cuda.device(values.device):
            return _FusedBall.apply(values, parameters, gate, direction)
    return spherical_ball_displacement(values, parameters, gate, direction)


class FusedBallCompanionTransport(BallCompanionTransport):
    def _companion_action(self, values, parameters, gate, direction):
        if self.mode == "angular":
            return fused_ball_displacement(values, parameters, gate, direction)
        return super()._companion_action(values, parameters, gate, direction)
