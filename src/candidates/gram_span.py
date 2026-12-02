import math

import torch
from torch import nn


class _CubicRayInverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        half_angle = (6.75 * value.abs()).sqrt()
        positive = (4 / 3) * (half_angle.asinh() / 3).sinh().square()
        negative = -(4 / 3) * (half_angle.asin() / 3).sin().square()
        root = torch.where(value >= 0, positive, negative)
        ctx.save_for_backward(root)
        return root

    @staticmethod
    def backward(ctx, grad):
        root, = ctx.saved_tensors
        return grad / ((1 + root) * (1 + 3 * root))


class GramSpanAdaptive(nn.Module):
    strength_bound = 0.9

    def __init__(self, features, strength=0.25, trainable_basis=True):
        super().__init__()
        if features < 2:
            raise ValueError("the rank-two map requires at least two features")
        if not math.isfinite(strength) or abs(strength) >= self.strength_bound:
            raise ValueError("the initial strength must lie strictly inside the strength bound")
        self.features = features
        self.raw_strength = nn.Parameter(torch.tensor(math.atanh(strength / self.strength_bound)))
        if trainable_basis:
            self.raw_basis = nn.Parameter(torch.randn(features, 2))
        else:
            self.register_buffer("raw_basis", torch.eye(features, 2))
        self.trainable_basis = trainable_basis

    def _basis(self, like):
        basis = self.raw_basis.to(like)
        if not self.trainable_basis:
            return basis
        scale = basis.detach().abs().amax().clamp_min(1)
        reduced = basis / scale
        denominator = reduced.square().sum() + scale.reciprocal().square()
        return reduced * denominator.rsqrt()

    @staticmethod
    def _gram_components(z):
        gram = z.mT @ z
        a = gram[..., 0, 0]
        b = gram[..., 0, 1]
        c = gram[..., 1, 1]
        adjugate = torch.stack((c, -b, -b, a), dim=-1).reshape(gram.shape)
        determinant = (a * c - b.square()).clamp(0, 0.25)
        return adjugate, determinant

    def _transform(self, inputs, inverse):
        if inputs.ndim < 2 or inputs.shape[-2] < 1 or inputs.shape[-1] != self.features:
            raise ValueError("expected nonempty token matrices with the configured feature count")
        dtype = inputs.dtype
        x = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        if x.shape[-2] < 2:
            return inputs, x.new_zeros(x.shape[:-2])
        scale = x.detach().abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1)
        reduced = x / scale
        inverse_norm = (reduced.square().sum(dim=(-2, -1), keepdim=True) + scale.reciprocal().square()).rsqrt()
        normalized = reduced * inverse_norm
        z = normalized @ self._basis(x)
        adjugate, determinant = self._gram_components(z)
        covectors = normalized.mT @ z
        weighted_covectors = covectors @ adjugate
        projector_energy = (weighted_covectors * covectors).sum(dim=(-2, -1))
        gram_residual = (determinant - projector_energy).clamp(0, 1 / 27)
        beta = (4 * self.strength_bound) * self.raw_strength.to(x).tanh()
        if inverse:
            root = _CubicRayInverse.apply(beta * gram_residual)
            weight = (1 + root).square()
            delta = beta * determinant / weight
            gain = (1 + delta).sqrt()
            coefficient = -beta / (weight * gain * (1 + gain))
            derivative_part = 2 * root / (1 + root)
        else:
            delta = beta * determinant
            gain = (1 + delta).sqrt()
            coefficient = beta / (1 + gain)
            derivative_part = 2 * beta * gram_residual / (1 + delta)
        displacement = (coefficient[..., None, None] / inverse_norm) * (z @ weighted_covectors.mT)
        mapped = x + displacement * scale
        logdet = (x.shape[-2] + x.shape[-1] - 2) * torch.log1p(delta) + torch.log1p(derivative_part)
        return mapped.to(dtype), -logdet if inverse else logdet

    def forward(self, x):
        return self._transform(x, False)

    def inverse(self, y):
        return self._transform(y, True)
