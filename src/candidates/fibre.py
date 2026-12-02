import math

import torch
from torch import nn


class GramFibre(nn.Module):
    def __init__(
        self,
        features: int,
        heads: int = 2,
        radial_limit: float = 0.6,
        rotation_limit: float = 0.7,
    ):
        super().__init__()
        if features < 1 or heads < 1:
            raise ValueError("features and heads must be positive")
        if not 0 <= radial_limit < 1 or not 0 <= rotation_limit < 1:
            raise ValueError("radial_limit and rotation_limit must lie in [0, 1)")
        rank = 2 * heads
        self.features = features
        self.radial_limit = radial_limit
        self.rotation_limit = rotation_limit
        self.feature_probes = nn.Parameter(torch.randn(features, heads + 1) / math.sqrt(features))
        self.position_mix = nn.Parameter(torch.eye(rank) + 0.4 * torch.randn(rank, rank))
        self.gain = nn.Parameter(torch.full((heads,), 0.75))
        self.bias = nn.Parameter(torch.linspace(-0.2, 0.2, heads))
        self.radial_weight = nn.Parameter(torch.tensor(0.35))
        self.register_buffer("frequencies", torch.arange(heads))
        self.register_buffer("head_index", torch.arange(heads).repeat_interleave(2))
        self.register_buffer(
            "skew_blocks",
            torch.kron(torch.eye(heads), torch.tensor([[0.0, -1.0], [1.0, 0.0]])),
        )

    @staticmethod
    def _bounded(values, dim):
        scale = values.detach().abs().amax(dim=dim, keepdim=True).clamp_min(1)
        scaled = values / scale
        norm = scaled.square().sum(dim=dim, keepdim=True)
        return scaled * torch.rsqrt(norm + scale.reciprocal().square())

    def _statistics(self, x):
        scale = x.detach().abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1)
        reduced = x / scale
        squared_norm = reduced.square().sum(dim=(-2, -1))
        inverse_scale_squared = scale[..., 0, 0].reciprocal().square()
        denominator = squared_norm + inverse_scale_squared
        normalized = reduced * torch.rsqrt(denominator)[..., None, None]
        probes = self._bounded(self.feature_probes.to(x), 0)
        projected = (normalized @ probes).square().sum(dim=-2)
        return projected, squared_norm / denominator, inverse_scale_squared / denominator

    def _dictionary(self, x):
        tokens = x.shape[-2]
        positions = (torch.arange(tokens, dtype=x.dtype, device=x.device) + 0.5) / tokens
        phases = 2 * math.pi * positions[:, None] * self.frequencies.to(x)
        harmonics = torch.stack((torch.cos(phases), torch.sin(phases)), dim=-1).flatten(-2)
        harmonics = torch.cat((harmonics[:, :1], 2 * positions[:, None] - 1, harmonics[:, 2:]), dim=-1)
        bank = harmonics @ self._bounded(self.position_mix.to(x), (0, 1))
        return self._bounded(bank, (0, 1))

    def _rotate(self, x, statistics, sign):
        gates = self.rotation_limit * torch.tanh(
            2 * torch.tanh(self.gain.to(x)) * statistics[..., 1:] + self.bias.to(x)
        )
        blocks = sign * gates[..., self.head_index, None] * self.skew_blocks.to(x)
        dictionary = self._dictionary(x)
        gram = dictionary.T @ dictionary
        identity = torch.eye(gram.shape[-1], dtype=x.dtype, device=x.device)
        system = identity - blocks @ gram
        right_hand_side = blocks @ (dictionary.T @ x)
        coefficients = torch.linalg.solve_ex(system, right_hand_side).result
        return x + 2 * (dictionary @ coefficients)

    @staticmethod
    def _log_det(x, radial_fraction, unit_fraction):
        size = x.shape[-2] * x.shape[-1]
        return 0.5 * size * torch.log1p(radial_fraction) + torch.log1p(
            radial_fraction * unit_fraction / (1 + radial_fraction)
        )

    def forward(self, x):
        if x.shape[-1] != self.features or x.shape[-2] < 1:
            raise ValueError("expected a nonempty sequence with the configured feature count")
        dtype = x.dtype
        if dtype in (torch.float16, torch.bfloat16):
            x = x.float()
        statistics, norm_fraction, unit_fraction = self._statistics(x)
        radial_fraction = self.radial_limit * torch.tanh(self.radial_weight.to(x)) * statistics[..., 0]
        squared_scale = 1 + radial_fraction
        scaled = x * torch.sqrt(squared_scale)[..., None, None]
        statistic_multiplier = squared_scale / (unit_fraction + squared_scale * norm_fraction)
        y = self._rotate(scaled, statistics * statistic_multiplier[..., None], 1)
        return y.to(dtype), self._log_det(x, radial_fraction, unit_fraction)

    def inverse(self, y):
        if y.shape[-1] != self.features or y.shape[-2] < 1:
            raise ValueError("expected a nonempty sequence with the configured feature count")
        dtype = y.dtype
        if dtype in (torch.float16, torch.bfloat16):
            y = y.float()
        statistics, norm_fraction, unit_fraction = self._statistics(y)
        output_fraction = self.radial_limit * torch.tanh(self.radial_weight.to(y)) * statistics[..., 0]
        linear = unit_fraction - norm_fraction
        quadratic = norm_fraction + output_fraction
        root = torch.sqrt(1 + 4 * unit_fraction * output_fraction)
        use_rationalized = linear >= 0
        rationalized_denom = torch.where(use_rationalized, linear + root, 1)
        ordinary_denom = torch.where(use_rationalized, 1, 2 * quadratic)
        inverse_scale_squared = torch.where(
            use_rationalized,
            2 * unit_fraction / rationalized_denom,
            (root - linear) / ordinary_denom,
        )
        rotated = self._rotate(y, statistics, -1)
        x = rotated * torch.sqrt(inverse_scale_squared)[..., None, None]
        denominator = unit_fraction + inverse_scale_squared * norm_fraction
        radial_fraction = inverse_scale_squared * output_fraction / denominator
        return x.to(dtype), -self._log_det(x, radial_fraction, unit_fraction / denominator)
