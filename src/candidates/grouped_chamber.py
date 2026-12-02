import math

import torch
from torch import nn
from torch.nn.functional import linear, pad

from src.candidates.attention_kernel import bounded_attention, signed_factor_attention, two_harmonics


def _softplus(values):
    return torch.logaddexp(values, values.new_zeros(()))


def _sign_pairs(positive):
    size = positive.shape[-1]
    positions = torch.arange(size, device=positive.device).expand_as(positive)
    negative = ~positive
    negative_count = negative.sum(dim=-1, keepdim=True)
    offset = torch.where(positive, negative_count, 0)
    rank = torch.where(positive, positive.cumsum(dim=-1), negative.cumsum(dim=-1)) - 1
    slot = offset + rank
    ordered = torch.empty_like(positions).scatter(-1, slot, positions)
    earlier = rank.remainder(2) == 0
    neighbor = slot + torch.where(earlier, 1, -1)
    paired = (neighbor >= offset) & (neighbor < torch.where(positive, size, negative_count))
    partner = ordered.gather(-1, neighbor.clamp(0, size - 1))
    return partner, earlier, paired


class GroupedChamberTransport(nn.Module):
    def __init__(self, features, group_size=4, shift=0, heads=2, width=8, inner=0.85, outer=4.0, coordinate=0,
                 learned_projection=False, matching="sign", context="attention", positional=False,
                 initial_angle=math.pi / 2, context_limit=0.45, local_limit=0.0, attention_kind="positive"):
        super().__init__()
        if features < 1 or heads < 1 or width < 1 or not isinstance(group_size, int) or group_size < 1:
            raise ValueError("features and attention dimensions must be positive, with an integer group size")
        if not isinstance(shift, int) or not isinstance(coordinate, int) or not 0 <= coordinate < features:
            raise ValueError("shift must be an integer and coordinate must index a configured feature")
        if not 0 < inner < outer or not math.isfinite(outer):
            raise ValueError("expected a finite energy collar with 0 < inner < outer")
        if matching not in ("sign", "static") or context not in ("attention", "pooled"):
            raise ValueError("matching must be sign or static, and context must be attention or pooled")
        if attention_kind not in ("positive", "signed"):
            raise ValueError("attention kind must be positive or signed")
        if not -math.pi < initial_angle < math.pi or not 0 <= context_limit <= math.pi or not 0 <= local_limit <= math.pi:
            raise ValueError("initial angle must lie inside (-pi, pi), and limits must lie inside [0, pi]")
        self.features, self.group_size, self.shift = features, group_size, shift
        self.heads, self.width = heads, width
        self.inner, self.outer = inner, outer
        self.coordinate, self.matching, self.context = coordinate, matching, context
        self.attention_kind = attention_kind
        self.positional, self.context_limit = positional, context_limit
        self.local_limit = local_limit
        self.radius = math.sqrt(outer)
        self.chart_floor = math.log1p(math.exp(-self.radius))
        self.chart_ceiling = self.radius + self.chart_floor
        self.cartesian_limit = self.chart_ceiling + self.radius + 1
        self.probe = nn.Parameter(torch.zeros(features - 1)) if learned_projection and features > 1 else None
        self.base_angle = nn.Parameter(torch.tensor(math.atanh(initial_angle / math.pi)))
        self.local_weights = nn.Parameter(torch.zeros(features)) if local_limit else None
        self.project = nn.Linear(features + 3 + (4 if positional else 0), 3 * heads * width)
        self.readout = nn.Linear(heads * width, 1, bias=False)
        nn.init.zeros_(self.readout.weight)

    @staticmethod
    def _flip_axis(values):
        return torch.cat((-values[..., :1], values[..., 1:]), dim=-1)

    @staticmethod
    def _reflect(values, reflector):
        factor = (2 / reflector.square().sum()) * (values * reflector).sum(dim=-1, keepdim=True)
        return values - factor * reflector

    def _coordinate_chart(self, values, direction):
        if direction == 1 and self.coordinate:
            values = values.roll(-self.coordinate, dims=-1)
        if self.probe is not None:
            tail = self.probe.to(values).tanh()
            reflector = torch.cat((tail.new_ones(1), tail))
            if direction == 1:
                values = self._flip_axis(self._reflect(values, reflector))
            else:
                values = self._reflect(self._flip_axis(values), reflector)
        if direction == -1 and self.coordinate:
            values = values.roll(self.coordinate, dims=-1)
        return values

    def _groups(self, x):
        if x.ndim < 2 or x.shape[-2] < 1 or x.shape[-1] != self.features:
            raise ValueError("expected a nonempty token axis and the configured number of features")
        tokens = x.shape[-2]
        size = min(self.group_size, tokens)
        count = (tokens + size - 1) // size
        padding = count * size - tokens
        shifted = x.roll(-self.shift, dims=-2) if self.shift else x
        shifted = pad(shifted, (0, 0, 0, padding)) if padding else shifted
        positions = torch.arange(count * size, device=x.device).reshape(count, size)
        return shifted.unflatten(-2, (count, size)), positions, positions < tokens

    def _chart(self, groups, valid):
        bounded = (groups.detach().abs() < self.cartesian_limit).all(dim=(-2, -1))
        safe = torch.where(bounded[..., None, None], groups, 0)
        coordinates = self._coordinate_chart(safe, 1)
        positive = coordinates[..., 0] > 0
        absolute = coordinates[..., 0].abs()
        first_inside = (absolute > self.chart_floor) & (absolute < self.chart_ceiling)
        eligible = bounded & (first_inside | ~valid).all(dim=-1)
        eligible = eligible & ((coordinates[..., 1:].abs() < self.radius).all(dim=-1) | ~valid).all(dim=-1)
        observed = eligible[..., None] & valid
        absolute = torch.where(observed, absolute, math.log(2))
        first = absolute + (-(-absolute).expm1()).log()
        first = torch.where(observed, first, 0)
        remaining = torch.where(observed[..., None], coordinates[..., 1:], 0)
        z = torch.cat((first[..., None], remaining), dim=-1)
        energy = z.square().sum(dim=(-2, -1))
        ramp = ((self.outer - energy) / (self.outer - self.inner)).clamp(0, 1)
        collar = torch.where(eligible, ramp.square() * (3 - 2 * ramp), 0)
        return z, positive, energy, collar

    def _partners(self, positive, valid):
        size = positive.shape[-1]
        positions = torch.arange(size, device=positive.device).expand_as(positive)
        if self.matching == "static":
            earlier = positions.remainder(2) == 0
            neighbor = positions + torch.where(earlier, 1, -1)
            paired = neighbor < size
            partner = neighbor.clamp(0, size - 1)
        else:
            partner, earlier, paired = _sign_pairs(positive)
        paired = paired & valid & valid.expand_as(positive).gather(-1, partner)
        return torch.where(paired, partner, positions), earlier, paired

    @staticmethod
    def _bounded_linear(inputs, projection):
        weight = projection.weight.to(inputs).tanh() / math.sqrt(projection.in_features)
        bias = projection.bias.to(inputs).tanh() if projection.bias is not None else None
        return linear(inputs, weight, bias)

    def _offsets(self, pair_power, positive, paired, collar, energy, tokens):
        powers = pair_power / (1 + energy[..., None, None])
        signs = torch.where(positive, 1, -1).to(pair_power)
        signature = torch.cat((powers, signs[..., None], paired[..., None].to(pair_power), torch.ones_like(signs[..., None])), dim=-1)
        signature = (collar[..., None, None] * signature).flatten(-3, -2)[..., :tokens, :]
        if self.positional:
            signature = torch.cat((signature, two_harmonics(signature)), dim=-1)
        projection = self._bounded_linear(signature, self.project).tanh().unflatten(-1, (3, self.heads, self.width))
        query, key, value = (part.transpose(-3, -2) for part in projection.unbind(-3))
        if self.context == "pooled":
            query = query.mean(dim=-2, keepdim=True).expand_as(query)
        if self.attention_kind == "signed":
            context = signed_factor_attention(query, key, value)
        else:
            context = bounded_attention(query, key, value, "linear")
        context = context.transpose(-3, -2).flatten(-2)
        offsets = self._bounded_linear(context, self.readout).squeeze(-1).tanh()
        count, size = pair_power.shape[-3:-1]
        padding = count * size - tokens
        if padding:
            offsets = pad(offsets, (0, padding))
        return offsets.unflatten(-1, (count, size))

    def routing(self, x):
        state = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        groups, positions, valid = self._groups(state)
        _, positive, _, collar = self._chart(groups, valid)
        partner, _, paired = self._partners(positive, valid)
        tokens = state.shape[-2]
        original_partner = (partner + positions[:, :1] + self.shift).remainder(tokens).flatten(-2)[..., :tokens]
        active = (paired & (collar > 0)[..., None]).flatten(-2)[..., :tokens]
        if self.shift:
            original_partner = original_partner.roll(self.shift, dims=-1)
            active = active.roll(self.shift, dims=-1)
        return original_partner, active

    def _transform(self, inputs, direction):
        dtype = inputs.dtype
        x = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        groups, _, valid = self._groups(x)
        z, positive, energy, collar = self._chart(groups, valid)
        partner, earlier, paired = self._partners(positive, valid)
        donor = z.gather(-2, partner[..., None].expand_as(z))
        pair_power = z.square() + donor.square()
        offsets = self._offsets(pair_power, positive, paired, collar, energy, x.shape[-2])
        common_offset = 0.5 * (offsets + offsets.gather(-1, partner))
        gain = math.pi * self.base_angle.to(z).tanh() + self.context_limit * common_offset
        if self.local_weights is not None:
            local = self.local_weights.to(z).tanh() / math.sqrt(self.features)
            gain = gain + self.local_limit * (pair_power * local).sum(dim=-1).tanh()
        angle = direction * collar[..., None] * gain
        orientation = torch.where(earlier, 1, -1)
        rotated = angle.cos()[..., None] * z + (orientation * angle.sin())[..., None] * donor
        first_delta = torch.where(positive, 1, -1) * (_softplus(rotated[..., 0]) - _softplus(z[..., 0]))
        chart_delta = torch.cat((first_delta[..., None], rotated[..., 1:] - z[..., 1:]), dim=-1)
        active = paired & (collar > 0)[..., None]
        chart_delta = torch.where(active[..., None], chart_delta, 0)
        delta = self._coordinate_chart(chart_delta, -1).flatten(-3, -2)[..., :x.shape[-2], :]
        if self.shift:
            delta = delta.roll(self.shift, dims=-2)
        logdet = _softplus(-z[..., 0]) - _softplus(-rotated[..., 0])
        return (x + delta).to(dtype), torch.where(active, logdet, 0).sum(dim=(-2, -1))

    def forward(self, x):
        return self._transform(x, 1)

    def inverse(self, y):
        return self._transform(y, -1)
