import math

import torch
from torch import nn

from src.architectures.spline_transport import SplineFeatureTransport


def spatial_modes(tokens, device=None, dtype=None):
    indices = torch.arange(tokens, device=device)
    side = math.isqrt(tokens)
    if side * side == tokens:
        row = (indices // side + 0.5).to(dtype=dtype) * (2 / side) - 1
        column = (indices % side + 0.5).to(dtype=dtype) * (2 / side) - 1
    else:
        row = (indices + 0.5).to(dtype=dtype) * (2 / tokens) - 1
        column = torch.zeros_like(row)
    return torch.stack((row, column, row.square() - row.square().mean(),
                        column.square() - column.square().mean(), row * column), dim=-1)


class PositionalSplineFeatureTransport(SplineFeatureTransport):
    def __init__(self, features, bins=8, bound=3.0, reference_tokens=49):
        super().__init__(features, bins, bound)
        if reference_tokens < 1:
            raise ValueError("the reference grid must have at least one token")
        design = spatial_modes(reference_tokens, dtype=torch.float64)
        self.register_buffer("reference_modes", design, persistent=False)
        self.position_affine = nn.Parameter(torch.zeros(design.shape[-1], 2 * features))

    def _feature_affine(self, x):
        tokens = x.shape[-2]
        if tokens == self.reference_modes.shape[-2]:
            design = self.reference_modes.to(x)
        else:
            design = spatial_modes(tokens, device=x.device, dtype=x.dtype)
        log_offset, bias_offset = (design @ self.position_affine.to(x)).chunk(2, dim=-1)
        return (self.log_scale.to(x) + log_offset).tanh(), self.bias.to(x) + bias_offset
