import math

import torch
from torch import nn
from torch.nn.functional import linear, silu

from src.candidates.attention_kernel import two_harmonics


def hyperbolic_scaling(x, time):
    central_limit = 4 if x.dtype == torch.float16 else 16
    central = x.abs() <= central_limit
    small = torch.where(central, x, 0)
    central_output = (time.exp() * small.sinh()).asinh()
    central_log_slope = time + torch.logaddexp(small, -small) - torch.logaddexp(central_output, -central_output)
    tail = torch.where(central, 17, x.abs())
    scaled = -0.5 * time.exp() * (-2 * tail).expm1()
    increment = (torch.hypot((-tail).exp(), scaled) + scaled).log()
    moved_tail = tail + increment
    tail_log_slope = time - increment + (-2 * tail).exp().log1p() - (-2 * moved_tail).exp().log1p()
    value = torch.where(central, central_output, x.sign() * moved_tail)
    return value, torch.where(central, central_log_slope, tail_log_slope)


class SignedFibreTransport(nn.Module):
    scalar_map = staticmethod(hyperbolic_scaling)

    def __init__(self, heads=2, width=6, gauge=0.55, time_limit=1.0, shift_limit=1.0,
                 positional=False, receiver="signed", learn_gauge=False):
        super().__init__()
        if not isinstance(heads, int) or not isinstance(width, int) or min(heads, width) < 1:
            raise ValueError("heads and width must be positive integers")
        if not -2 <= gauge <= 2 or not 0 < time_limit <= 2 or not 0 < shift_limit < math.inf:
            raise ValueError("use gauge magnitude at most 2, time limit in (0, 2], and finite positive shift limit")
        if receiver not in ("signed", "energy", "no_direct"):
            raise ValueError("receiver must be signed, energy, or no_direct")
        if learn_gauge and abs(gauge) >= 2:
            raise ValueError("a learned gauge must initialize with magnitude strictly below 2")
        self.heads = heads
        self.width = width
        self.gauge = gauge
        self.time_limit = time_limit
        self.shift_limit = shift_limit
        self.positional = positional
        self.receiver = receiver
        self.active_chart = learn_gauge or bool(gauge)
        self.raw_gauge = nn.Parameter(torch.tensor(math.atanh(gauge / 2))) if learn_gauge else None
        self.project = nn.Linear(5 if positional else 1, 3 * heads * width)
        self.output = nn.Linear(heads * width + 1, 2)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def _gauge_strength(self, like):
        return 2 * self.raw_gauge.to(like).tanh() if self.raw_gauge is not None else self.gauge

    def _chart(self, first, second):
        if not self.active_chart:
            return first
        return self.scalar_map(first, -self._gauge_strength(first) * second.tanh())[0]

    def _condition(self, summary):
        signed = summary[..., None].tanh()
        observed = signed.square() if self.receiver == "energy" else signed
        descriptor = torch.cat((observed, two_harmonics(observed)), dim=-1) if self.positional else observed
        qkv = linear(descriptor, self.project.weight.to(descriptor), self.project.bias.to(descriptor))
        qkv = qkv.unflatten(-1, (3, self.heads, self.width))
        q, k, v = (part.transpose(-2, -3).tanh() for part in qkv.unbind(dim=-3))
        q, k = 1 + 0.5 * q, 1 + 0.5 * k
        context = (q @ (k.mT @ (v / summary.shape[-1]))) / (q @ k.mean(dim=-2, keepdim=True).mT)
        context = silu(context.transpose(-2, -3).flatten(-2))
        direct = observed if self.receiver != "no_direct" else torch.zeros_like(observed)
        features = torch.cat((direct, context), dim=-1)
        shift, time = linear(features, self.output.weight.to(features), self.output.bias.to(features)).tanh().unbind(-1)
        return self.shift_limit * shift, self.time_limit * time

    def _map(self, sequence, direction):
        if sequence.ndim < 2 or not sequence.shape[-2] or sequence.shape[-1] != 2 or not sequence.is_floating_point():
            raise ValueError("expected a nonempty floating sequence with two channels")
        original_dtype = sequence.dtype
        state = sequence.float() if original_dtype in (torch.float16, torch.bfloat16) else sequence
        first, second = state.unbind(dim=-1)
        summary = self._chart(first, second)
        shift, time = self._condition(summary)
        if direction == 1:
            moved, log_slope = self.scalar_map(second, time)
            moved = moved + shift
        else:
            moved, log_slope = self.scalar_map(second - shift, -time)
        if self.active_chart:
            gate_delta = self._gauge_strength(first) * (moved.tanh() - second.tanh())
            first, chart_slope = self.scalar_map(first, gate_delta)
            log_slope = log_slope + chart_slope
        return torch.stack((first, moved), dim=-1).to(original_dtype), log_slope.sum(dim=-1)

    def forward(self, sequence):
        return self._map(sequence, 1)

    def inverse(self, sequence):
        return self._map(sequence, -1)
