import math

import torch
from torch import nn
from torch.nn import functional as F


class _StaticPairAttention(nn.Module):
    def __init__(
        self,
        features,
        heads=1,
        width=8,
        shift=0,
        kernel="softmax",
        limit=0.8,
        positional=True,
        topology="adjacent",
        group_size=None,
        partner_feature_shift=0,
        damp_context=True,
    ):
        super().__init__()
        if features < 1 or heads < 1 or features % heads or width < 1:
            raise ValueError("features must be divisible by the positive head count, with positive attention width")
        if kernel not in ("softmax", "linear") or topology not in ("adjacent", "bipartite"):
            raise ValueError("choose a supported attention kernel and static pairing topology")
        if not 0 < limit < 1:
            raise ValueError("limit must lie strictly between zero and one")
        head_features = features // heads
        group_size = head_features if group_size is None else group_size
        if group_size < 1 or head_features % group_size:
            raise ValueError("group_size must be a positive divisor of the head width")
        self.features = features
        self.heads = heads
        self.groups = head_features // group_size
        self.group_size = group_size
        self.width = width
        self.shift = shift
        self.kernel = kernel
        self.limit = limit
        self.positional = positional
        self.topology = topology
        self.partner_feature_shift = partner_feature_shift
        self.damp_context = damp_context
        statistics = heads * self.groups
        conditioning_features = statistics + (4 if positional else 0)
        self.local = nn.Parameter(torch.zeros(heads, 1, self.groups, 2))
        self.project = nn.Linear(conditioning_features, 3 * heads * width)
        self.output = nn.Linear(heads * width + conditioning_features, statistics)
        nn.init.normal_(self.output.weight, std=0.1)
        nn.init.zeros_(self.output.bias)

    def _orders(self, tokens, device):
        positions = torch.arange(tokens, device=device)
        if self.topology == "adjacent":
            order = positions
        else:
            pairs = tokens // 2
            order = torch.stack((positions[:pairs] + (tokens + 1) // 2, positions[:pairs]), dim=-1).flatten()
            if tokens % 2:
                order = torch.cat((order, positions[pairs:pairs + 1]))
        offsets = self.shift + torch.arange(self.heads, device=device)[:, None]
        order = (order + offsets) % tokens
        undo = torch.empty_like(order).scatter(-1, order, positions.expand_as(order))
        return order, undo

    @staticmethod
    def _gather(x, order):
        return x.gather(-3, order[..., None, None].expand(x.shape))

    def _context(self, pair_fraction):
        inputs = pair_fraction.transpose(-3, -2).flatten(-2)
        if self.positional:
            edges = inputs.shape[-2]
            angle = (2 * math.pi / edges) * (
                torch.arange(edges, device=inputs.device, dtype=inputs.dtype) + 0.5
            )
            clock = torch.stack((angle.sin(), angle.cos(), (2 * angle).sin(), (2 * angle).cos()), dim=-1)
            inputs = torch.cat((inputs, clock.expand(*inputs.shape[:-1], 4)), dim=-1)
        projected = F.linear(inputs, self.project.weight.to(inputs), self.project.bias.to(inputs))
        projected = projected.reshape(*inputs.shape[:-1], 3, self.heads, self.width)
        query, key, value = (part.transpose(-2, -3).tanh() for part in projected.unbind(dim=-3))
        if self.kernel == "softmax":
            attended = F.scaled_dot_product_attention(query, key, value)
        else:
            query = query * (0.5 / self.width)
            summary = key.mT @ (value / inputs.shape[-2])
            normalization = 1 + query @ key.mean(dim=-2, keepdim=True).mT
            attended = (value.mean(dim=-2, keepdim=True) + query @ summary) / normalization
        attended = attended.transpose(-2, -3).reshape(*inputs.shape[:-1], -1)
        combined = torch.cat((inputs, attended), dim=-1)
        context = F.linear(combined, self.output.weight.to(inputs), self.output.bias.to(inputs)).tanh()
        return context.unflatten(-1, (self.heads, self.groups)).transpose(-3, -2)

    def _strength(self, pair_fraction, inverse_norm):
        context = self._context(pair_fraction)
        if self.damp_context:
            context = context * inverse_norm
        slope, bias = self.local.to(pair_fraction).unbind(dim=-1)
        return self.limit * (slope.tanh() * pair_fraction + bias + context).tanh()

    def _working_input(self, inputs):
        if inputs.ndim < 2 or inputs.shape[-1] != self.features or inputs.shape[-2] < 1:
            raise ValueError("expected a nonempty sequence with the configured feature count")
        if inputs.dtype != torch.float64 and 1 - self.limit < 32 * torch.finfo(torch.float32).eps:
            return inputs.double()
        return inputs.float() if inputs.dtype in (torch.float16, torch.bfloat16) else inputs

    def _prepare_pairs(self, x):
        tokens = x.shape[-2]
        pairs = tokens // 2
        blocks = x.reshape(*x.shape[:-1], self.heads, self.groups, self.group_size).transpose(-4, -3)
        order, undo = self._orders(tokens, x.device)
        ordered = self._gather(blocks, order)
        left, right = ordered[..., ::2, :, :], ordered[..., 1::2, :, :]
        if self.partner_feature_shift:
            right = right.roll(shifts=self.partner_feature_shift, dims=-2)
        if tokens % 2:
            right = torch.cat((right, torch.zeros_like(left[..., -1:, :, :])), dim=-3)
        return left, right, ordered[..., 2 * pairs:, :, :], undo

    def _reassemble(self, x, left, right, tail, undo):
        if self.partner_feature_shift:
            right = right.roll(shifts=-self.partner_feature_shift, dims=-2)
        packed = torch.stack((left, right), dim=-3).flatten(-4, -3)
        packed = torch.cat((packed, tail), dim=-3)
        return self._gather(packed, undo).transpose(-4, -3).reshape_as(x)

    def forward(self, x):
        return self._transform(x, False)

    def inverse(self, y):
        return self._transform(y, True)


class RadialPairAttention(_StaticPairAttention):
    @staticmethod
    def _statistics(left, right):
        scale = torch.maximum(left.detach().abs().amax(dim=-1), right.detach().abs().amax(dim=-1)).clamp_min(1)
        left_energy = (left / scale[..., None]).square().sum(dim=-1)
        right_energy = (right / scale[..., None]).square().sum(dim=-1)
        pair_energy = left_energy + right_energy
        reciprocal = scale.reciprocal()
        inverse_norm = (pair_energy + reciprocal.square()).rsqrt()
        return pair_energy * inverse_norm.square(), left_energy * inverse_norm.square(), reciprocal * inverse_norm

    def _transform(self, inputs, inverse):
        x = self._working_input(inputs)
        pairs = x.shape[-2] // 2
        if pairs == 0:
            return inputs, x.new_zeros(x.shape[:-2])
        left, right, tail, undo = self._prepare_pairs(x)
        if inverse:
            left, right = right, left
        pair_fraction, first_fraction, inverse_norm = self._statistics(left, right)
        strength = self._strength(pair_fraction, inverse_norm)
        log_a = torch.log1p(strength * pair_fraction)[..., :pairs, :]
        log_b = torch.log1p(strength * first_fraction)[..., :pairs, :]
        updated_left = left[..., :pairs, :, :] * (0.5 * (log_a - log_b)).exp()[..., None]
        updated_right = right[..., :pairs, :, :] * (-0.5 * log_b).exp()[..., None]
        if inverse:
            updated_left, updated_right = updated_right, updated_left
        output = self._reassemble(x, updated_left, updated_right, tail, undo)
        logdet = self.group_size * (0.5 * log_a - log_b)
        return output.to(inputs.dtype), logdet.sum(dim=(-3, -2, -1))
