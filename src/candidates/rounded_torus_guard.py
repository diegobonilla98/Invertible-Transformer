import math

import torch

from src.candidates.contextual_companion_frame import ContextualCompanionFrameTransport
from src.candidates.orthogonal_anchor_transport import smooth_step


def rounded_torus_profile(coordinates, basis, margin):
    precision = torch.finfo(coordinates.dtype).eps
    inward_padding = 32 * precision
    width = max(margin, 32 * math.sqrt(precision))
    radii = coordinates.unflatten(-1, (2, 2)).square().sum(dim=-1)
    projection = basis.unflatten(-1, (2, 2)).square().sum(dim=-1)
    first, second = (projection * radii[..., None, :]).unbind(dim=-1)
    squared_upper = first + second + 2 * (first * second + inward_padding**2).sqrt()
    face = smooth_step((1 - squared_upper - inward_padding) / width)
    a, b, c, d = face.unbind(dim=-1)
    return (a * b) * (c * d)


class RoundedTorusFrameTransport(ContextualCompanionFrameTransport):
    def _angle_profile(self, coordinates, basis, squared_radius):
        return rounded_torus_profile(coordinates, basis, 1 - self.guard_inner**2)
