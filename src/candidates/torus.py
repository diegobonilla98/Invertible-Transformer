import math

import torch
from torch import nn
from torch.nn import functional as F


class TorusAttention(nn.Module):
    def __init__(self, features, heads=2, width=8, kernel="softmax", limit=1.2, elliptic=False, positional=False):
        super().__init__()
        if features < 2 or heads < 1 or width < 1:
            raise ValueError("features must be at least two, with positive heads and width")
        if kernel not in ("softmax", "linear"):
            raise ValueError("kernel must be softmax or linear")
        if not 0 < limit < 2:
            raise ValueError("limit must lie strictly between zero and two")
        self.features = features
        self.heads = heads
        self.width = width
        self.kernel = kernel
        self.limit = limit
        self.elliptic = elliptic
        self.positional = positional
        self.pair_features = features - (3 if features % 2 else 0)
        self.project = nn.Linear(features // 2 + (4 if positional else 0), 3 * heads * width)
        self.output = nn.Linear(heads * width, features)
        nn.init.normal_(self.output.weight, std=0.1)
        nn.init.zeros_(self.output.bias)

    @staticmethod
    def _scaled_energy(blocks):
        scale = blocks.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1)
        scaled = blocks / scale
        scaled_radius_squared = scaled.square().sum(dim=-1, keepdim=True)
        reciprocal_scale = scale.reciprocal()
        denominator = scaled_radius_squared + reciprocal_scale.square()
        energy = scaled_radius_squared / denominator
        unit = reciprocal_scale.square() / denominator
        normalized = scaled * (reciprocal_scale / denominator)
        return energy, unit, normalized

    def _partition(self, x):
        pair = x[..., :self.pair_features]
        pair = pair.reshape(*x.shape[:-1], self.pair_features // 2, 2)
        if self.pair_features == self.features:
            return (pair,)
        triple = x[..., self.pair_features:].unsqueeze(-2)
        return (pair, triple) if self.pair_features else (triple,)

    def _conditioning_features(self, energy):
        if not self.positional:
            return energy
        tokens = energy.shape[-2]
        position = (2 * math.pi / tokens) * (torch.arange(tokens, dtype=energy.dtype, device=energy.device) + 0.5)
        harmonics = torch.stack((position.sin(), position.cos(), (2 * position).sin(), (2 * position).cos()), dim=-1)
        coordinates = harmonics.expand(*energy.shape[:-2], tokens, 4)
        return torch.cat((energy, coordinates), dim=-1)

    def _attention(self, energy):
        inputs = self._conditioning_features(energy)
        projection = F.linear(inputs, self.project.weight.to(energy), self.project.bias.to(energy))
        projection = projection.reshape(*energy.shape[:-1], 3, self.heads, self.width)
        query, key, value = (part.transpose(-2, -3).tanh() for part in projection.unbind(dim=-3))
        if self.kernel == "softmax":
            attended = F.scaled_dot_product_attention(query, key, value)
        else:
            query = 1 + 0.5 * query
            key = 1 + 0.5 * key
            context = key.mT @ (value / energy.shape[-2])
            normalization = query @ key.mean(dim=-2, keepdim=True).mT
            attended = (query @ context) / normalization
        attended = attended.transpose(-2, -3).reshape(*energy.shape[:-1], -1)
        return F.linear(attended, self.output.weight.to(energy), self.output.bias.to(energy))

    def _direction(self, context, sign):
        scale = context.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1)
        scaled_context = context / scale
        context_norm = scaled_context.square().sum(dim=-1, keepdim=True)
        return sign * self.limit * scaled_context * torch.rsqrt(context_norm + scale.reciprocal().square())

    def _mobius(self, blocks, stats, context, sign):
        energy, unit, normalized = stats
        direction = self._direction(context, sign)
        dot = (direction * normalized).sum(dim=-1, keepdim=True)
        magnitude = direction.square().sum(dim=-1, keepdim=True) * energy * unit
        denominator = 1 + 2 * dot + magnitude
        tangent_scale = (1 - magnitude) / denominator
        output = tangent_scale * blocks + (2 * (1 + dot) * energy / denominator) * direction
        logdet = (blocks.shape[-1] - 1) * (torch.log1p(-magnitude) - torch.log1p(2 * dot + magnitude))
        return output, logdet.sum(dim=(-3, -2, -1))

    @staticmethod
    def _rotation_delta(x, cosine_delta, sine):
        first, second = x[..., :1], x[..., 1:2]
        return torch.cat((cosine_delta * first - sine * second,
                          sine * first + cosine_delta * second,
                          torch.zeros_like(x[..., 2:])), dim=-1)

    def _elliptic(self, blocks, stats, context, sign):
        energy, unit, normalized = stats
        direction = self._direction(context, 1)
        theta = sign * math.pi * context[..., :1].tanh() * energy * unit
        sine = theta.sin()
        cosine_delta = -2 * (0.5 * theta).sin().square()
        dot = (direction * normalized).sum(dim=-1, keepdim=True)
        magnitude = direction.square().sum(dim=-1, keepdim=True) * energy * unit
        gap = 1 - magnitude
        delta_c = self._rotation_delta(direction, cosine_delta, sine)
        delta_w = self._rotation_delta(normalized, cosine_delta, sine)
        delta_z = self._rotation_delta(blocks, cosine_delta, sine)
        delta_projected = (direction * (gap * delta_w + 2 * (1 + dot) * energy * unit * delta_c)).sum(
            dim=-1, keepdim=True
        )
        denominator_offset = -2 * delta_projected / gap.square()
        tangent_scale = (1 + denominator_offset).reciprocal()
        correction = (2 * energy / gap.square()) * (gap * (1 + dot) * delta_c + delta_projected * direction)
        output = tangent_scale * (blocks + delta_z + correction)
        logdet = -(blocks.shape[-1] - 1) * torch.log1p(denominator_offset)
        return output, logdet.sum(dim=(-3, -2, -1))

    def _transform(self, inputs, sign):
        if inputs.ndim < 2 or inputs.shape[-1] != self.features or inputs.shape[-2] == 0:
            raise ValueError("expected a nonempty sequence with the configured feature count")
        dtype = inputs.dtype
        x = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        blocks = self._partition(x)
        stats = tuple(self._scaled_energy(block) for block in blocks)
        energy = torch.cat(tuple(stat[0].squeeze(-1) for stat in stats), dim=-1)
        directions = self._partition(self._attention(energy))
        action = self._elliptic if self.elliptic else self._mobius
        mapped = tuple(action(block, stat, direction, sign) for block, stat, direction in zip(blocks, stats, directions))
        outputs, logdets = zip(*mapped)
        return torch.cat(tuple(output.flatten(-2) for output in outputs), dim=-1).to(dtype), sum(logdets)

    def forward(self, x):
        return self._transform(x, 1)

    def inverse(self, y):
        return self._transform(y, -1)
