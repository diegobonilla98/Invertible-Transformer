import math

import torch
from torch import nn


class GramAdaptive(nn.Module):
    strength_bound = 0.9

    def __init__(self, features, strength=0.25, trainable_direction=True, residual_weight=1.0):
        super().__init__()
        if features < 1:
            raise ValueError("the feature count must be positive")
        if not math.isfinite(strength) or abs(strength) >= self.strength_bound:
            raise ValueError("the initial strength must lie strictly inside the strength bound")
        if not math.isfinite(residual_weight) or not 0 < residual_weight <= 1:
            raise ValueError("the residual weight must be in (0, 1]")
        self.features = features
        self.residual_weight = residual_weight
        self.raw_strength = nn.Parameter(torch.tensor(math.atanh(strength / self.strength_bound)))
        if trainable_direction:
            self.raw_direction = nn.Parameter(torch.randn(features))
        else:
            direction = torch.zeros(features)
            direction[0] = 1
            self.register_buffer("raw_direction", direction)
        self.trainable_direction = trainable_direction

    def _direction(self, like):
        direction = self.raw_direction.to(like)
        if not self.trainable_direction:
            return direction
        scale = direction.detach().abs().amax().clamp_min(1)
        reduced = direction / scale
        denominator = reduced.square().sum() + scale.reciprocal().square()
        return reduced * denominator.rsqrt()

    def _strength(self, projected, projected_energy):
        return self.strength_bound * self.raw_strength.to(projected).tanh()

    def _transform(self, inputs, inverse):
        if inputs.ndim < 2 or inputs.shape[-2] < 1 or inputs.shape[-1] != self.features:
            raise ValueError("expected nonempty token matrices with the configured feature count")
        dtype = inputs.dtype
        x = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        scale = x.detach().abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1)
        scaled = x / scale
        inverse_norm = (scaled.square().sum(dim=(-2, -1), keepdim=True) + scale.reciprocal().square()).rsqrt()
        normalized = scaled * inverse_norm
        z = normalized @ self._direction(x)[..., None]
        covector = normalized.mT @ z
        energy = z.square().sum(dim=(-2, -1))
        gram_energy = covector.square().sum(dim=(-2, -1))
        gamma = self._strength(z[..., 0], energy)
        if self.residual_weight != 1:
            safe_energy = torch.where(energy > 0, energy, 1)
            projected_total = gram_energy / safe_energy
            unity = (inverse_norm / scale).square().squeeze(-1).squeeze(-1)
            normalization = self.residual_weight + (1 - self.residual_weight) * (unity + projected_total)
            energy = energy / normalization
            gram_energy = gram_energy / normalization.square()
        gram_residual = (energy - gram_energy).clamp(0, 0.25)
        if inverse:
            subdet = (1 + 4 * gamma * gram_residual).sqrt()
            delta = 2 * gamma * energy / (1 + subdet)
            root = (1 + delta).sqrt()
            coefficient = -2 * gamma / ((1 + subdet) * root * (1 + root))
            derivative_part = 4 * gamma * gram_residual / (1 + subdet).square()
        else:
            delta = gamma * energy
            root = (1 + delta).sqrt()
            coefficient = gamma / (1 + root)
            derivative_part = gamma * gram_residual / (1 + delta)
        if self.residual_weight != 1:
            coefficient = coefficient / normalization
        displacement = (coefficient[..., None, None] / inverse_norm) * (z @ covector.mT)
        mapped = x + displacement * scale
        logdet = 0.5 * (x.shape[-2] + x.shape[-1] - 1) * torch.log1p(delta)
        logdet = logdet + torch.log1p(derivative_part)
        return mapped.to(dtype), -logdet if inverse else logdet

    def forward(self, x):
        return self._transform(x, False)

    def inverse(self, y):
        return self._transform(y, True)
