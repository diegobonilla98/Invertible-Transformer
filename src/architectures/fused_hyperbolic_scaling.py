import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.cuda import libdevice

from src.candidates.signed_fibre_transport import SignedFibreTransport, hyperbolic_scaling


@triton.jit
def _hyperbolic_forward(x_ptr, t_ptr, y_ptr, l_ptr, count, tile: tl.constexpr):
    index = tl.program_id(0) * tile + tl.arange(0, tile)
    live = index < count
    x = tl.load(x_ptr + index, live, 0)
    time = tl.load(t_ptr + index, live, 0)
    magnitude = tl.abs(x)
    central = magnitude <= 16
    small = tl.where(central, magnitude, 0)
    large = tl.where(central, 17, magnitude)
    scale = libdevice.exp(time)
    inside = libdevice.asinh(scale * libdevice.sinh(small))
    decay = libdevice.exp(-large)
    scaled = -0.5 * scale * libdevice.expm1(-2 * large)
    increment = libdevice.log(libdevice.hypot(decay, scaled) + scaled)
    output = tl.where(central, inside, large + increment)
    difference = tl.where(central, small - inside, -increment)
    log_slope = time + difference + (
        libdevice.log1p(libdevice.exp(-2 * magnitude)) - libdevice.log1p(libdevice.exp(-2 * output)))
    output = tl.where(x < 0, -output, output)
    tl.store(y_ptr + index, tl.where(time == 0, x, output), live)
    tl.store(l_ptr + index, tl.where(time == 0, 0, log_slope), live)


@triton.jit
def _hyperbolic_backward(x_ptr, y_ptr, l_ptr, dy_ptr, dl_ptr, dx_ptr, dt_ptr, count, tile: tl.constexpr):
    index = tl.program_id(0) * tile + tl.arange(0, tile)
    live = index < count
    x = tl.load(x_ptr + index, live, 0)
    y = tl.load(y_ptr + index, live, 0)
    slope = libdevice.exp(tl.load(l_ptr + index, live, 0))
    dy = tl.load(dy_ptr + index, live, 0)
    dl = tl.load(dl_ptr + index, live, 0)
    tanh_y = libdevice.tanh(y)
    decay = libdevice.exp(-2 * tl.abs(y))
    scale = 1 + decay
    sech_squared = 4 * decay / (scale * scale)
    derivative = libdevice.tanh(x) - tanh_y * slope
    tl.store(dx_ptr + index, dy * slope + dl * derivative, live)
    tl.store(dt_ptr + index, dy * tanh_y + dl * sech_squared, live)


class FusedHyperbolicScaling(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, time):
        state = torch.empty_like(x)
        logdet = torch.empty_like(x)
        tile = 256
        _hyperbolic_forward[(triton.cdiv(x.numel(), tile),)](
            x, time, state, logdet, x.numel(), tile, enable_fp_fusion=False)
        ctx.save_for_backward(x, state, logdet)
        return state, logdet

    @staticmethod
    @once_differentiable
    def backward(ctx, state_gradient, logdet_gradient):
        x, state, logdet = ctx.saved_tensors
        input_gradient = torch.empty_like(x)
        time_gradient = torch.empty_like(x)
        tile = 256
        _hyperbolic_backward[(triton.cdiv(x.numel(), tile),)](
            x, state, logdet, state_gradient.contiguous(), logdet_gradient.contiguous(),
            input_gradient, time_gradient, x.numel(), tile, enable_fp_fusion=False)
        return input_gradient, time_gradient


def fused_hyperbolic_scaling(x, time):
    if not x.is_cuda or x.dtype not in (torch.float32, torch.float64) or x.dtype != time.dtype or x.numel() == 0:
        return hyperbolic_scaling(x, time)
    x, time = torch.broadcast_tensors(x, time)
    return FusedHyperbolicScaling.apply(x.contiguous(), time.contiguous())


class FusedSignedFibreTransport(SignedFibreTransport):
    scalar_map = staticmethod(fused_hyperbolic_scaling)
