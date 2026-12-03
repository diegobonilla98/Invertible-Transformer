import math

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from src.candidates.carrier_triangular_banded import padded_walsh


@triton.jit
def _butterfly(x, block_n: tl.constexpr, block_c: tl.constexpr, level: tl.constexpr):
    half: tl.constexpr = 1 << level
    blocks = tl.reshape(x, (block_c, block_n // (2 * half), 2, half))
    low, high = tl.split(tl.permute(blocks, (0, 1, 3, 2)))
    pairs = tl.join(low + high, low - high)
    return tl.reshape(tl.permute(pairs, (0, 1, 3, 2)), (block_c, block_n))


@triton.jit
def _walsh_kernel(source, output, length: tl.constexpr, channels: tl.constexpr,
                  inner_batch: tl.constexpr, stride_a: tl.constexpr, stride_b: tl.constexpr,
                  stride_n: tl.constexpr, stride_c: tl.constexpr, channel_groups: tl.constexpr,
                  block_n: tl.constexpr, block_c: tl.constexpr, stages: tl.constexpr, normalizer: tl.constexpr):
    task = tl.program_id(0)
    batch = task // channel_groups
    c = (task % channel_groups) * block_c + tl.arange(0, block_c)
    n = tl.arange(0, block_n)
    base = (batch // inner_batch).to(tl.int64) * stride_a + (batch % inner_batch).to(tl.int64) * stride_b
    index = base + c[:, None].to(tl.int64) * stride_c + n[None, :].to(tl.int64) * stride_n
    mask = (c[:, None] < channels) & (n[None, :] < length)
    x = tl.load(source + index, mask, 0)
    if x.dtype == tl.float16 or x.dtype == tl.bfloat16:
        x = x.to(tl.float32)
    for level in tl.static_range(stages):
        x = _butterfly(x, block_n, block_c, level)
    out = batch.to(tl.int64) * length * channels + c[:, None] + n[None, :].to(tl.int64) * channels
    tl.store(output + out, x * normalizer, mask)


@gluon.jit
def _shuffle_walsh_kernel(source, output, length: gl.constexpr, channels: gl.constexpr,
                          inner_batch: gl.constexpr, stride_a: gl.constexpr, stride_b: gl.constexpr,
                          stride_n: gl.constexpr, stride_c: gl.constexpr, channel_groups: gl.constexpr,
                          block_n: gl.constexpr, block_c: gl.constexpr, stages: gl.constexpr,
                          normalizer: gl.constexpr, warps: gl.constexpr):
    io: gl.constexpr = gl.BlockedLayout([1, 1], [block_c, 32 // block_c], [1, warps], [0, 1])
    working: gl.constexpr = gl.BlockedLayout([1, 1], [32 // block_n, block_n], [warps, 1], [1, 0])
    task = gl.program_id(0)
    batch = task // channel_groups
    c = (task % channel_groups) * block_c + gl.arange(0, block_c, layout=gl.SliceLayout(1, io))
    n = gl.arange(0, block_n, layout=gl.SliceLayout(0, io))
    base = (batch // inner_batch).to(gl.int64) * stride_a + (batch % inner_batch).to(gl.int64) * stride_b
    index = base + c[:, None].to(gl.int64) * stride_c + n[None, :].to(gl.int64) * stride_n
    mask = (c[:, None] < channels) & (n[None, :] < length)
    zeros = gl.full((block_c, block_n), 0, source.dtype.element_ty, io)
    x = gl.load(source + index, mask, zeros).to(gl.float32)
    x = gl.convert_layout(x, working)
    angles = gl.arange(0, block_n, layout=gl.SliceLayout(0, working))
    for level in tl.static_range(stages):
        other = gl.inline_asm_elementwise(
            "shfl.sync.bfly.b32 $0, $1, $2, 31, 0xffffffff;", "=f,f,r",
            [x, 1 << level], dtype=gl.float32, is_pure=True, pack=1,
        )
        x = gl.where(((angles & (1 << level)) == 0)[None, :], x + other, other - x)
    x = gl.convert_layout(x, io)
    out = batch.to(gl.int64) * length * channels + c[:, None] + n[None, :].to(gl.int64) * channels
    gl.store(output + out, x * normalizer, mask)


def _batch_layout(values):
    leading = math.prod(values.shape[:-2])
    if values.ndim == 4:
        return values, leading, values.shape[1], values.stride(0), values.stride(1)
    if values.ndim == 3:
        return values, leading, 1, values.stride(0), 0
    if values.ndim == 2:
        return values, leading, 1, 0, 0
    values = values.reshape(leading, *values.shape[-2:])
    return values, leading, 1, values.stride(0), 0


def _geometry(length, channels):
    stages = (length - 1).bit_length()
    block_n = 1 << stages
    limit = 8 if block_n <= 128 else 4 if block_n <= 512 else 2
    block_c = min(limit, triton.next_power_of_2(channels))
    warps = 4 if block_n * block_c > 128 else 1
    return stages, block_n, block_c, warps


def _launch(values):
    shape = values.shape
    length, channels = shape[-2:]
    source, leading, inner, stride_a, stride_b = _batch_layout(values)
    stages, block_n, block_c, warps = _geometry(length, channels)
    groups = triton.cdiv(channels, block_c)
    output = values.new_empty(shape)
    arguments = (source, output, length, channels, inner, stride_a, stride_b, source.stride(-2), source.stride(-1),
                 groups, block_n, block_c, stages, 1 / math.sqrt(block_n))
    if block_n <= 32 and values.dtype != torch.float64:
        _shuffle_walsh_kernel[(leading * groups,)](*arguments, warps, num_warps=warps, enable_fp_fusion=False)
    else:
        _walsh_kernel[(leading * groups,)](*arguments, num_warps=warps, enable_fp_fusion=False)
    return output


class _FusedWalsh(torch.autograd.Function):
    @staticmethod
    def forward(values):
        return _launch(values)

    @staticmethod
    def setup_context(ctx, inputs, output):
        pass

    @staticmethod
    def backward(ctx, grad_output):
        return fused_walsh(grad_output)


def fused_walsh(values):
    if values.ndim < 2:
        raise ValueError("the Walsh transform expects (..., sequence length, channels)")
    length = values.shape[-2]
    if length <= 1 or values.numel() == 0:
        return values
    if (values.is_cuda and length <= 2048 and values.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
            and not torch._C._are_functorch_transforms_active()):
        with torch.cuda.device(values.device):
            return _FusedWalsh.apply(values)
    return padded_walsh(values)
