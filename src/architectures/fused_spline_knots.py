import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.cuda import libdevice

from src.architectures.spline_transport import spline_knots


@triton.jit
def _knot_rows(logits, gate, output, rows, bins: tl.constexpr, bound: tl.constexpr, has_gate: tl.constexpr,
               row_tile: tl.constexpr, bin_tile: tl.constexpr):
    row = tl.program_id(0) * row_tile + tl.arange(0, row_tile)
    column = tl.arange(0, bin_tile)
    live_row = row < rows
    valid = live_row[:, None] & (column[None, :] < bins)
    raw = tl.load(logits + row[:, None] * bins + column[None, :], valid, 0)
    bounded = 3 * libdevice.tanh(raw / 3)
    if has_gate:
        bounded = bounded * tl.load(gate + row, live_row, 0)[:, None]
    score = tl.where(column[None, :] < bins, bounded, -float("inf"))
    exponential = libdevice.exp(score - tl.max(score, axis=1)[:, None])
    probability = exponential / tl.sum(exponential, axis=1)[:, None]
    fraction = 0.84 * probability + 0.16 / bins
    prefix = tl.cumsum(fraction, axis=1)
    offset = row * (bins + 1)
    tl.store(output + offset, -bound, live_row)
    tl.store(output + offset + bins, bound, live_row)
    tl.store(output + offset[:, None] + column[None, :] + 1, bound * (2 * prefix - 1),
             live_row[:, None] & (column[None, :] < bins - 1))


@triton.jit
def _knot_rows_backward(logits, gate, derivative, output_logits, output_gate, rows, bins: tl.constexpr,
                        bound: tl.constexpr, has_gate: tl.constexpr, row_tile: tl.constexpr,
                        bin_tile: tl.constexpr):
    row = tl.program_id(0) * row_tile + tl.arange(0, row_tile)
    column = tl.arange(0, bin_tile)
    live_row = row < rows
    valid = live_row[:, None] & (column[None, :] < bins)
    offset = row[:, None] * bins + column[None, :]
    slopes = tl.load(derivative + row[:, None] * (bins + 1) + column[None, :] + 1,
                     live_row[:, None] & (column[None, :] < bins - 1), 0)
    sensitivity = (1.68 * bound) * tl.cumsum(slopes, axis=1, reverse=True)
    raw = tl.load(logits + offset, valid, 0)
    activation = libdevice.tanh(raw / 3)
    bounded = 3 * activation
    if has_gate:
        amplitude = tl.load(gate + row, live_row, 0)[:, None]
        score = bounded * amplitude
    else:
        score = bounded
    score = tl.where(column[None, :] < bins, score, -float("inf"))
    exponential = libdevice.exp(score - tl.max(score, axis=1)[:, None])
    probability = exponential / tl.sum(exponential, axis=1)[:, None]
    gradient = probability * (sensitivity - tl.sum(sensitivity * probability, axis=1)[:, None])
    raw_gradient = gradient * (1 - activation * activation)
    if has_gate:
        raw_gradient = raw_gradient * amplitude
        tl.store(output_gate + row, tl.sum(gradient * bounded, axis=1), live_row)
    tl.store(output_logits + offset, raw_gradient, valid)


class FusedSplineKnots(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, gate, bound):
        bins = logits.shape[-1]
        rows = logits.numel() // bins
        output = logits.new_empty((*logits.shape[:-1], bins + 1))
        row_tile = 32
        pointer = logits if gate is None else gate
        _knot_rows[(triton.cdiv(rows, row_tile),)](
            logits, pointer, output, rows, bins, bound, gate is not None, row_tile, triton.next_power_of_2(bins)
        )
        ctx.save_for_backward(logits, gate)
        ctx.bound = bound
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, derivative):
        logits, gate = ctx.saved_tensors
        bins = logits.shape[-1]
        rows = logits.numel() // bins
        out_logits = torch.empty_like(logits)
        out_gate = torch.empty_like(gate) if gate is not None else None
        pointer = logits if gate is None else gate
        output_pointer = out_logits if out_gate is None else out_gate
        row_tile = 32
        _knot_rows_backward[(triton.cdiv(rows, row_tile),)](
            logits, pointer, derivative.contiguous(), out_logits, output_pointer, rows, bins, ctx.bound,
            gate is not None, row_tile, triton.next_power_of_2(bins)
        )
        return out_logits, out_gate, None


def fused_spline_knots(logits, bound, gate=None):
    if not logits.is_cuda or logits.dtype not in (torch.float32, torch.float64) or logits.numel() == 0:
        return spline_knots(logits, bound, gate=gate)
    if gate is not None:
        gate = gate.expand(*logits.shape[:-1], 1).contiguous()
    return FusedSplineKnots.apply(logits.contiguous(), gate, bound)
