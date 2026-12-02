import math

import torch
from torch import nn
from torch.nn.functional import linear

from src.candidates.attention_kernel import signed_factor_attention, two_harmonics


class EnergyOddsTree(nn.Module):
    def __init__(self, features, group_size=4, active_depths=None, *, layout="adjacent", shift=0,
                 guard_energy=0.05, strength_limit=4.0, heads=0, width=8, readout_scale=1.0, positional=False,
                 context="factored"):
        super().__init__()
        if type(features) is not int or features < 1:
            raise ValueError("the feature dimension must be positive")
        if type(group_size) is not int or group_size < 2 or group_size & (group_size - 1):
            raise ValueError("the group size must be a power of two greater than one")
        if layout not in ("adjacent", "interleaved") or type(shift) is not int:
            raise ValueError("choose a valid layout and integer shift")
        if not (0 < guard_energy < math.inf and 0 < strength_limit <= 8 and 0 <= readout_scale < math.inf):
            raise ValueError("choose a finite positive guard, a strength limit in (0, 8], and finite nonnegative readout scale")
        if type(heads) is not int or heads < 0 or type(width) is not int or width < 1:
            raise ValueError("choose a nonnegative head count and positive head width")
        if context not in ("factored", "local", "mean"):
            raise ValueError("choose factored, local, or mean conditioning")
        depth = group_size.bit_length() - 1
        levels = tuple(range(depth)) if active_depths is None else tuple(active_depths)
        if (not levels or any(type(level) is not int or not 0 <= level < depth for level in levels)
                or len(set(levels)) != len(levels)):
            raise ValueError("choose distinct valid active depths")
        self.features, self.group_size, self.depth = features, group_size, depth
        self.active_depths = tuple(sorted(levels))
        self._level_index = {level: index for index, level in enumerate(self.active_depths)}
        self.layout, self.shift = layout, shift
        self.guard_energy, self.strength_limit = guard_energy, strength_limit
        self.heads, self.width, self.positional = heads, width, positional
        self.context = context
        self.readout_scale = readout_scale if heads else 0.0
        self.raw_strength = nn.Parameter(torch.zeros(len(levels)))
        if self.readout_scale > 0:
            self.project = nn.Linear(1 + 4 * int(positional), 3 * heads * width)
            self.readout = nn.Linear(heads * width, len(levels), bias=False)
            nn.init.zeros_(self.readout.weight)

    @torch.no_grad()
    def set_strengths(self, strengths):
        values = torch.as_tensor(strengths, dtype=self.raw_strength.dtype, device=self.raw_strength.device)
        if values.shape != self.raw_strength.shape or not torch.all(values.abs() < self.strength_limit):
            raise ValueError("specify one finite strength strictly inside the limit per active depth")
        self.raw_strength.copy_((values / self.strength_limit).atanh())
        return self

    def _statistics(self, groups):
        floor = min(1.0, max(math.sqrt(self.guard_energy), math.sqrt(torch.finfo(groups.dtype).tiny)))
        peak = groups.detach().abs().amax(dim=-1).clamp_min(floor)
        power = (groups / peak[..., None]).square().sum(dim=-1)
        pairs = []
        for _ in range(self.depth):
            child_peak = peak.unflatten(-1, (-1, 2))
            peak = child_peak.amax(dim=-1)
            relative = (child_peak / peak[..., None]).square()
            children = power.unflatten(-1, (-1, 2)) * relative
            power = children.sum(dim=-1)
            pairs.append((children, power, peak))
        return pairs

    def _log_mean(self, power, peak, dimension):
        positive = power >= torch.finfo(power.dtype).tiny
        safe_power = torch.where(positive, power, 1)
        return (safe_power.log() + 2 * peak.log() - math.log(dimension)), positive

    def _strengths(self, root_mean, positive):
        base = self.raw_strength.to(root_mean)
        if self.readout_scale == 0:
            return self.strength_limit * base.tanh()
        energy = torch.where(positive, root_mean.sigmoid(), 0)
        damping = torch.where(positive, (-root_mean).sigmoid(), 1)
        descriptor = energy[..., None]
        if self.positional:
            descriptor = torch.cat((descriptor, two_harmonics(descriptor)), dim=-1)
        weights = self.project.weight.to(descriptor).tanh() / math.sqrt(self.project.in_features)
        projected = linear(descriptor, weights, self.project.bias.to(descriptor).tanh()).tanh()
        query, key, value = (part.transpose(-3, -2) for part in projected.unflatten(-1, (3, self.heads, self.width)).unbind(-3))
        if self.context == "factored":
            attended = signed_factor_attention(query, key, value)
        else:
            attended = (query + key + value) / 3
            if self.context == "mean":
                attended = attended.mean(dim=-2, keepdim=True)
        context = (query + attended).transpose(-3, -2).flatten(-2)
        weights = self.readout.weight.to(context).tanh() * (self.readout_scale / math.sqrt(self.readout.in_features))
        offsets = linear(context, weights)
        return self.strength_limit * (base + damping[..., None] * offsets).tanh()

    def _transform(self, inputs, inverse):
        if inputs.ndim < 2 or inputs.shape[-2] < 1 or inputs.shape[-1] != self.features or not inputs.is_floating_point():
            raise ValueError("expected a floating tensor with a nonempty token axis and the configured number of features")
        state = inputs.float() if inputs.dtype in (torch.float16, torch.bfloat16) else inputs
        count = state.shape[-2] // self.group_size
        if count == 0:
            return inputs, state.new_zeros(state.shape[:-2])
        shifted = state.roll(-self.shift, dims=-2) if self.shift else state
        body = shifted[..., :count * self.group_size, :]
        if self.layout == "adjacent":
            groups = body.unflatten(-2, (count, self.group_size))
        else:
            groups = body.unflatten(-2, (self.group_size, count)).transpose(-3, -2)
        pairs = self._statistics(groups)
        root_mean, root_nonzero = self._log_mean(*pairs[-1][1:], self.group_size * self.features)
        strength = self._strengths(root_mean[..., 0], root_nonzero[..., 0])
        log_scale = torch.zeros_like(root_mean)
        logdet = state.new_zeros(state.shape[:-2])
        last_active = self.active_depths[-1]
        for depth, (child, parent, peak) in enumerate(reversed(pairs)):
            if depth > last_active:
                break
            index = self._level_index.get(depth)
            if index is None:
                log_scale = log_scale.repeat_interleave(2, dim=-1)
                continue
            dimension = (self.group_size >> depth) * self.features
            mean, nonzero = self._log_mean(parent, peak, dimension)
            if inverse:
                mean = mean + log_scale
            energy_guard = torch.where(nonzero, (mean - math.log(self.guard_energy)).sigmoid(), 0)
            coefficient = strength[..., index]
            if self.readout_scale > 0:
                coefficient = coefficient[..., None]
            log_dilation = (-coefficient if inverse else coefficient) * energy_guard
            dilation = log_dilation.exp()
            total = torch.where(nonzero, parent, 1)
            left, right = child.unbind(dim=-1)
            left_is_large = left >= right
            signed_balance = (left - right) / total
            distance = torch.where(left_is_large, signed_balance, -signed_balance)
            small_share = torch.where(left_is_large, right, left) / total
            denominator = distance + (2 * small_share) * dilation
            denominator = torch.where(nonzero, denominator, 1)
            denominator_change = (2 * small_share) * log_dilation.expm1()
            log_denominator = torch.where(log_dilation.abs() < 0.5, denominator_change.log1p(), denominator.log())
            log_small = log_dilation - log_denominator
            log_large = (-distance * denominator_change / (denominator * (1 + distance))).log1p()
            log_ratios = torch.stack((torch.where(left_is_large, log_large, log_small),
                                      torch.where(left_is_large, log_small, log_large)), dim=-1)
            logdet = logdet + (log_dilation - 2 * log_denominator
                               + (dimension / 4 - 1) * log_ratios.sum(dim=-1)).sum(dim=(-2, -1))
            log_scale = (log_scale[..., None] + log_ratios).flatten(-2)
        remaining = self.group_size >> (last_active + 1)
        if remaining > 1:
            log_scale = log_scale.repeat_interleave(remaining, dim=-1)
        output = groups * (0.5 * log_scale).exp()[..., None]
        if self.layout == "interleaved":
            output = output.transpose(-3, -2)
        output = output.flatten(-3, -2)
        if output.shape[-2] != shifted.shape[-2]:
            output = torch.cat((output, shifted[..., output.shape[-2]:, :]), dim=-2)
        if self.shift:
            output = output.roll(self.shift, dims=-2)
        return output.to(inputs.dtype), logdet

    def forward(self, state):
        return self._transform(state, False)

    def inverse(self, state):
        return self._transform(state, True)
