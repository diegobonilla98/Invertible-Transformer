import math

import torch
from torch import nn

from src.architectures.spline_transport import rational_quadratic_spline
from src.candidates.energy_tree import EnergyTreeTransport


def packed_haar(state):
    tokens = state.shape[-2]
    if tokens < 1 or tokens & (tokens - 1):
        raise ValueError("a power of two token count is required for the Haar chart")
    bands = []
    current = state
    while current.shape[-2] > 1:
        first, second = current.unflatten(-2, (-1, 2)).unbind(-2)
        bands.append((first - second) * math.sqrt(0.5))
        current = (first + second) * math.sqrt(0.5)
    return torch.cat((current, *reversed(bands)), dim=-2)


def inverse_packed_haar(state):
    tokens = state.shape[-2]
    if tokens < 1 or tokens & (tokens - 1):
        raise ValueError("a power of two token count is required for the Haar chart")
    current = state[..., :1, :]
    for level in range(tokens.bit_length() - 1):
        start = 2**level
        detail = state[..., start:2 * start, :]
        current = torch.stack((current + detail, current - detail), dim=-2).flatten(-3, -2) * math.sqrt(0.5)
    return current


class HaarConjugate(nn.Module):
    def __init__(self, transform):
        super().__init__()
        self.transform = transform

    def _apply_chart(self, inputs, direction):
        state = inputs.float() if inputs.dtype in (torch.float16, torch.bfloat16) else inputs
        coefficients = packed_haar(state)
        moved, logdet = self.transform(coefficients) if direction == 1 else self.transform.inverse(coefficients)
        return (state + inverse_packed_haar(moved - coefficients)).to(inputs.dtype), logdet

    def forward(self, inputs):
        return self._apply_chart(inputs, 1)

    def inverse(self, outputs):
        return self._apply_chart(outputs, -1)


class CalibratedEnergySpline(EnergyTreeTransport):
    def __init__(self, features, group_size, source_knots, target_knots, derivatives, log_centers, bandwidth,
                 share_cutoff=0.025, context="parent", root_inner=(0.12, 3.8), root_outer=(0.04, 5.0)):
        depth = group_size.bit_length() - 1
        if context not in ("pooled", "root", "parent"):
            raise ValueError("choose pooled, root or parent energy conditioning")
        if source_knots.ndim != 2 or source_knots.shape[0] != depth or source_knots.shape[1] < 3:
            raise ValueError("expected one source knot table per tree depth")
        if target_knots.shape != derivatives.shape or target_knots.ndim != 3 or target_knots.shape[::2] != source_knots.shape:
            raise ValueError("output knots and derivatives must match depth, context count and source knot count")
        if (log_centers.shape != target_knots.shape[:-1] or bandwidth.shape != (depth,) or (bandwidth <= 0).any()
                or not log_centers.isfinite().all() or not bandwidth.isfinite().all()):
            raise ValueError("context centers and positive bandwidths must match the calibrated tables")
        if (not (source_knots.diff(dim=-1) > 0).all() or not (target_knots.diff(dim=-1) > 0).all()
                or not (derivatives > 0).all() or not derivatives.isfinite().all()):
            raise ValueError("all knots must increase strictly and derivatives must be positive")
        edges = source_knots.new_tensor([-1, 1])
        if not ((source_knots[..., [0, -1]] == edges).all() and (target_knots[..., [0, -1]] == edges).all()
                and (derivatives[..., [0, -1]] == 1).all()):
            raise ValueError("both interval endpoints must be fixed with unit slope")
        super().__init__(features, group_size=group_size, readout_scale=0, share_cutoff=share_cutoff,
                         share_guard=share_cutoff / 4, root_inner=root_inner, root_outer=root_outer)
        del self.base_table
        self.context = context
        self.register_buffer("source_knots", source_knots)
        self.register_buffer("target_knots", target_knots)
        self.register_buffer("derivatives", derivatives)
        self.register_buffer("log_centers", log_centers)
        self.register_buffer("bandwidth", bandwidth)

    def _profiles(self, level, context, gate):
        original = self.source_knots[level].to(context)
        mapped = self.target_knots[level].to(context)
        slopes = self.derivatives[level].to(context)
        if self.context == "pooled":
            target = mapped[0]
            derivative = slopes[0]
        else:
            safe = context.clamp_min(torch.finfo(context.dtype).tiny).log()
            distance = (safe[..., None] - self.log_centers[level].to(context)) / self.bandwidth[level].to(context)
            weights = (-0.5 * distance.square()).softmax(dim=-1)
            target = weights @ mapped
            derivative = weights @ slopes
        output = torch.lerp(original, target, gate[..., None])
        derivative = torch.lerp(torch.ones_like(original), derivative, gate[..., None])
        output = torch.cat((torch.full_like(output[..., :1], -1), output[..., 1:-1], torch.ones_like(output[..., :1])), dim=-1)
        derivative = torch.cat((torch.ones_like(derivative[..., :1]), derivative[..., 1:-1], torch.ones_like(derivative[..., :1])), dim=-1)
        return original.expand_as(output).contiguous(), output, derivative

    def _transform(self, inputs, direction):
        if inputs.ndim < 2 or inputs.shape[-1] != self.features or inputs.shape[-2] < 1 or not inputs.is_floating_point():
            raise ValueError("expected a floating tensor with a nonempty token axis and the configured number of features")
        state = inputs.float() if inputs.dtype in (torch.float16, torch.bfloat16) else inputs
        count = state.shape[-2] // self.group_size
        if count == 0:
            return inputs, state.new_zeros(state.shape[:-2])
        groups = self._layout(state, count)
        rms, root_gate, fractions, gates, _ = self._statistics(groups)
        root = torch.where(root_gate > 0, rms, 1).square()
        parent = root
        logdet = state.new_zeros(state.shape[:-2])
        leaf_log_scale = torch.zeros_like(root)
        half = 0.5 - self.share_cutoff
        for level, (shares, gate) in enumerate(zip(fractions, gates)):
            context = parent if self.context == "parent" else root.expand_as(gate)
            original, mapped, derivatives = self._profiles(level, context, gate)
            point = (shares[..., 0] - 0.5) / half
            delta, log_slope = rational_quadratic_spline(point[..., None], original, mapped, derivatives, 1.0, direction,
                                                       displacement=True)
            delta = half * delta
            safe_shares = torch.where((point.abs() < 1)[..., None], shares, 1)
            change = torch.cat((delta, -delta), dim=-1)
            scale = (change / safe_shares).log1p()
            beta_exponent = self.features * self.group_size / (4 * 2**level) - 1
            logdet = logdet + (log_slope[..., 0] + beta_exponent * scale.sum(dim=-1)).sum(dim=(-2, -1))
            leaf_log_scale = (leaf_log_scale[..., None] + scale).flatten(-2)
            if self.context == "parent":
                source_shares = shares if direction == 1 else shares + change
                parent = (2 * parent[..., None] * source_shares).flatten(-2)
        changed = groups + (0.5 * leaf_log_scale).expm1()[..., None] * groups
        body = changed.flatten(-3, -2)
        result = torch.cat((body, state[..., body.shape[-2]:, :]), dim=-2)
        return result.to(inputs.dtype), logdet
