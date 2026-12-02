import math

import torch
from torch import nn

from src.candidates.radial_pair import _StaticPairAttention


class ProjectivePairAttention(_StaticPairAttention):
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
        super().__init__(
            features, heads, width, shift, kernel, limit, positional, topology,
            group_size, partner_feature_shift, damp_context,
        )
        dimensions = 2 * self.group_size
        scale = 1 / math.sqrt(dimensions)
        shape = (self.heads, 1, self.groups, dimensions)
        self.read_direction = nn.Parameter(scale * torch.randn(shape))
        self.write_direction = nn.Parameter(scale * torch.randn(shape))

    @staticmethod
    def _bounded_direction(raw, like):
        direction = raw.to(like)
        scale = direction.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1)
        reduced = direction / scale
        denominator = reduced.square().sum(dim=-1, keepdim=True) + scale.reciprocal().square()
        return reduced * denominator.rsqrt()

    @staticmethod
    def _normalized_log_square_ratio(reduced_output, energy, fraction, correction):
        use_ratio = fraction > 0.25
        log_origin = torch.log1p(torch.where(use_ratio, 0, correction))
        output_energy = reduced_output.square().sum(dim=-1)
        numerator = torch.where(use_ratio, output_energy, 1)
        denominator = torch.where(use_ratio, energy, 1)
        return torch.where(use_ratio, (numerator / denominator).log(), log_origin)

    def _transform(self, inputs, inverse):
        x = self._working_input(inputs)
        pairs = x.shape[-2] // 2
        if pairs == 0:
            return inputs, x.new_zeros(x.shape[:-2])
        left, right, tail, undo = self._prepare_pairs(x)
        states = torch.cat((left, right), dim=-1)
        scale = states.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1)
        reduced = states / scale
        energy = reduced.square().sum(dim=-1)
        reciprocal = scale.squeeze(-1).reciprocal()
        inverse_denominator = (energy + reciprocal.square()).rsqrt()
        fraction = energy * inverse_denominator.square()
        strength = self._strength(fraction, reciprocal * inverse_denominator)[..., :pairs, :]
        reduced = reduced[..., :pairs, :, :]
        scale = scale[..., :pairs, :, :]
        energy = energy[..., :pairs, :]
        fraction = fraction[..., :pairs, :]
        inverse_denominator = inverse_denominator[..., :pairs, :]
        a = self._bounded_direction(self.write_direction, reduced)
        b = self._bounded_direction(self.read_direction, reduced)
        dual_pair = (a * b).sum(dim=-1)
        determinant_delta = strength * fraction * dual_pair
        logdet_linear = torch.log1p(determinant_delta)
        if inverse:
            strength = -strength / (1 + determinant_delta)
            logdet_linear = -logdet_linear
        projection_b = (b * reduced).sum(dim=-1)
        displacement = strength * fraction * projection_b
        linear = reduced + a * displacement[..., None]
        normalized_b = projection_b * inverse_denominator
        normalized_a = (a * reduced).sum(dim=-1) * inverse_denominator
        correction = strength * normalized_b * (
            2 * normalized_a + strength * fraction * a.square().sum(dim=-1) * normalized_b
        )
        log_square_ratio = self._normalized_log_square_ratio(linear, energy, fraction, correction)
        output = (linear * (-0.5 * log_square_ratio).exp()[..., None]) * scale
        new_left, new_right = output.split(self.group_size, dim=-1)
        mapped = self._reassemble(x, new_left, new_right, tail, undo)
        logdet = logdet_linear - self.group_size * log_square_ratio
        return mapped.to(inputs.dtype), logdet.sum(dim=(-3, -2, -1))
