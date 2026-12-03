import torch

from src.candidates.tiled_resolvent import TileResolvent


def projective_update(value, basis, valid, inverse=False):
    features = value.size(-1)
    mask = valid[None, :, :, None]
    packed = (value * mask).flatten(-2).unsqueeze(-1)
    magnitude = packed.detach().abs().amax(-2,keepdim=True).clamp_min(1)
    packed = packed / magnitude
    energy = packed.square().sum(-2, keepdim=True)
    inverse_magnitude = magnitude.reciprocal()
    full_energy = inverse_magnitude.square() + energy
    reciprocal = full_energy.reciprocal()
    power = inverse_magnitude * full_energy.rsqrt()
    alpha = energy * reciprocal * power
    gram = basis @ basis.mT
    eye = torch.eye(gram.size(-1), dtype=gram.dtype, device=gram.device)
    factor = torch.linalg.cholesky(eye + alpha * gram)
    projected = basis @ packed
    core = projected if inverse else -torch.cholesky_solve(projected, factor)
    adjustment = basis.mT @ core
    quadratic = (packed * adjustment).sum(-2, keepdim=True)
    residual = adjustment.square().sum(-2, keepdim=True)
    twice = reciprocal * power * (2 * quadratic + alpha * residual)
    log_ratio = 0.5 * twice.log1p()
    output = (packed + alpha * adjustment) * (-log_ratio).exp() * magnitude
    group_logdet = 2 * factor.diagonal(dim1=-2, dim2=-1).log().sum(-1)
    if not inverse:
        group_logdet = -group_logdet
    dim = features * valid.sum(-1)
    logdet = (group_logdet - dim * log_ratio.squeeze(-1).squeeze(-1)).sum(-1)
    return output.reshape_as(value), logdet


class ProjectiveTiles(TileResolvent):
    def forward(self, address, value, inverse=False):
        scale = (0.7 * self.base.tanh() * (-1 if inverse else 1)).exp()
        value = value * scale
        logdet = 2 * address.size(1) * scale.log().sum() + value.new_zeros(len(value))
        plans = self.plans(address, factorize=False)
        for indices, valid, restore, basis, _ in plans + list(reversed(plans)):
            tiled, contribution = projective_update(value[:, indices], basis, valid, inverse)
            value = tiled.flatten(1,2)[:, restore]
            logdet = logdet + contribution
        return value * scale, logdet
