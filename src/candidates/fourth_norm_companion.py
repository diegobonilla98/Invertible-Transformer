import math

import torch

from src.candidates.ball_companion_transport import BallCompanionTransport


def fourth_norm_displacement(values, parameters, gate, direction):
    eligible = (values.detach().abs() <= 1).all(dim=-1, keepdim=True)
    safe = torch.where(eligible, values, 0)
    maximum = safe.detach().abs().amax(dim=-1, keepdim=True)
    nonzero = maximum > 0
    scale = torch.where(nonzero, maximum, 1)
    scaled = safe / scale
    squares = scaled.square()
    fourth_power = torch.where(nonzero, squares.square().sum(dim=-1, keepdim=True), 1)
    squared_norm = torch.where(nonzero, squares.sum(dim=-1, keepdim=True), 1)
    squared_shell = scale.square() * fourth_power.sqrt() * nonzero
    relative_radius = (fourth_power.sqrt() / squared_norm).sqrt()
    profile = (1 - squared_shell).clamp_min(0).square() * (squared_shell / (squared_shell + 1e-4))
    cap = 16 / (25 * math.sqrt(5))
    bounded = parameters.tanh()
    bounded = bounded / (1 + bounded.square().sum(dim=-1, keepdim=True)).sqrt()
    strength = direction * (0.45 / cap) * profile * eligible * relative_radius * gate[..., None] * bounded
    projection = (safe * strength).sum(dim=-1, keepdim=True)
    squared_radius = scale.square() * squared_norm * nonzero
    squared_boost = squared_radius * strength.square().sum(dim=-1, keepdim=True)
    denominator_change = 2 * projection + squared_boost
    change = 2 * (squared_radius * strength * (1 + projection) - (projection + squared_boost) * safe)
    spherical_change = change / (1 + denominator_change)
    spherical = safe + spherical_change
    moved_scaled = spherical / scale
    moved_fourth = torch.where(nonzero, moved_scaled.square().square().sum(dim=-1, keepdim=True), 1)
    log_correction = -0.25 * torch.log1p((moved_fourth - fourth_power) / fourth_power)
    displacement = spherical_change + log_correction.expm1() * spherical
    dimension = values.shape[-1]
    logdet = (dimension - 1) * (torch.log1p(-squared_boost) - torch.log1p(denominator_change))
    return displacement, (logdet + dimension * log_correction).squeeze(-1)


class FourthNormCompanionTransport(BallCompanionTransport):
    def _companion_action(self, values, parameters, gate, direction):
        return fourth_norm_displacement(values, parameters, gate, direction)
