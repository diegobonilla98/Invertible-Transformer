import math

import torch
from torch import nn
from torch.nn.functional import scaled_dot_product_attention

from src.candidates.attention_kernel import two_harmonics
from src.candidates.large_motion import large_motion_transport
from src.candidates.orthogonal_anchor_transport import OrthogonalAnchorTransport


def ball_geometry(values):
    eligible = (values.detach().abs() <= 1).all(dim=-1, keepdim=True)
    safe = torch.where(eligible, values, 0)
    squared_radius = safe.square().sum(dim=-1, keepdim=True)
    profile = (1 - squared_radius).clamp_min(0).square() * eligible
    return safe, squared_radius, profile


def spherical_ball_displacement(values, parameters, gate, direction):
    safe, squared_radius, profile = ball_geometry(values)
    maximum = 16 / (25 * math.sqrt(5))
    bounded = parameters.tanh()
    bounded = bounded / (1 + bounded.square().sum(dim=-1, keepdim=True)).sqrt()
    strength = direction * (0.45 / maximum) * profile * gate[..., None] * bounded
    projection = (safe * strength).sum(dim=-1, keepdim=True)
    squared_boost = squared_radius * strength.square().sum(dim=-1, keepdim=True)
    denominator_change = 2 * projection + squared_boost
    displacement = 2 * (squared_radius * strength * (1 + projection) - (projection + squared_boost) * safe)
    logdet = (values.shape[-1] - 1) * (torch.log1p(-squared_boost) - torch.log1p(denominator_change))
    return displacement / (1 + denominator_change), logdet.squeeze(-1)


def paired_rotation_change(values, angles, crossing):
    a, b, c, d = values.unbind(dim=-1)
    sine_one, sine_two = angles.sin().unbind(dim=-1)
    cosine_one, cosine_two = (-2 * (angles * 0.5).sin().square()).unbind(dim=-1)
    if crossing:
        axes = (cosine_one * a - sine_one * c, cosine_two * b - sine_two * d,
                sine_one * a + cosine_one * c, sine_two * b + cosine_two * d)
    else:
        axes = (cosine_one * a - sine_one * b, sine_one * a + cosine_one * b,
                cosine_two * c - sine_two * d, sine_two * c + cosine_two * d)
    return torch.stack(axes, dim=-1)


def rotating_ball_displacement(values, parameters, gate, direction):
    safe, _, profile = ball_geometry(values)
    angles = direction * 0.9 * profile * gate[..., None] * parameters.tanh()
    adjacent, crossing = angles.split(2, dim=-1)
    if direction == 1:
        change = paired_rotation_change(safe, adjacent, False)
        change = change + paired_rotation_change(safe + change, crossing, True)
    else:
        change = paired_rotation_change(safe, crossing, True)
        change = change + paired_rotation_change(safe + change, adjacent, False)
    return change, torch.zeros_like(gate)


def coordinate_displacement(values, parameters, gate, direction):
    gain = 0.45 * gate[..., None] * parameters.tanh()
    displacement, logdet = large_motion_transport(values, gain, direction)
    return displacement, logdet.sum(dim=-1)


class BallCompanionTransport(OrthogonalAnchorTransport):
    def __init__(self, features, mode="angular", **settings):
        super().__init__(features, **settings)
        if self.companion_coordinates != self.band_width:
            raise ValueError("the companion action requires a fully movable chart")
        if mode not in ("angular", "rotation", "coordinate") or (mode == "rotation" and self.band_width != 4):
            raise ValueError("choose a supported companion action for the band width")
        self.mode = mode
        self.scalar_channels = self.table_width * self.table_channels
        self.readout = nn.Linear(self.heads * self.width, self.bands * (self.scalar_channels + self.band_width), bias=False)
        nn.init.zeros_(self.readout.weight)

    def _parameters_at(self, signature):
        signature = signature.transpose(-3, -2).flatten(-2)
        if self.positional:
            signature = torch.cat((signature, two_harmonics(signature)), dim=-1)
        projected = self._bounded_linear(signature, self.projection).tanh().unflatten(-1, (3, self.heads, self.width))
        query, key, value = (part.transpose(-3, -2) for part in projected.unbind(-3))
        context = scaled_dot_product_attention(query, key, value).transpose(-3, -2).flatten(-2)
        channels = self.scalar_channels + self.band_width
        logits = self._bounded_linear(context, self.readout).unflatten(-1, (self.bands, channels)).transpose(-3, -2)
        tables = logits[..., :self.scalar_channels].unflatten(-1, (self.table_width, self.table_channels))
        return tables + self.base_table.to(tables).unsqueeze(-3), logits[..., self.scalar_channels:]

    def _companion_action(self, values, parameters, gate, direction):
        if self.mode == "angular":
            return spherical_ball_displacement(values, parameters, gate, direction)
        if self.mode == "rotation":
            return rotating_ball_displacement(values, parameters, gate, direction)
        return coordinate_displacement(values, parameters, gate, direction)

    def _transform(self, inputs, direction):
        dtype = inputs.dtype
        state = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        shifted, pairs = self._layout(state)
        if pairs.shape[-3] == 0:
            return inputs, state.new_zeros(inputs.shape[:-2])
        anchor, frame, coordinates, gate, signature = self._chart(pairs)
        tables, parameters = self._parameters_at(signature)
        if direction == -1:
            extra, extra_logdet = self._companion_action(coordinates[..., 1:], parameters, gate, direction)
            coordinates = torch.cat((coordinates[..., :1], coordinates[..., 1:] + extra), dim=-1)
        change, point_logdet = self.spline_builder(coordinates, tables, gate[..., None, None], 1.0,
                                                  self.max_deviation, direction)
        change = change.squeeze(-1)
        if direction == 1:
            extra, extra_logdet = self._companion_action(coordinates[..., 1:] + change[..., 1:],
                                                        parameters, gate, direction)
        log_radius_change = self.radial[0] * change[..., 0]
        anchor_delta = log_radius_change.expm1()[..., None] * anchor
        coords_delta = self.companion[0] * (change[..., 1:] + extra)
        partner_delta = (frame @ coords_delta[..., None]).squeeze(-1)
        first_delta = (anchor_delta - partner_delta) * math.sqrt(0.5)
        second_delta = (anchor_delta + partner_delta) * math.sqrt(0.5)
        moved = pairs + torch.stack((first_delta, second_delta), dim=-2)
        moved = moved.flatten(-3, -2).transpose(-3, -2).flatten(-2)
        if shifted.shape[-2] != moved.shape[-2]:
            moved = torch.cat((moved, shifted[..., -1:, :]), dim=-2)
        if self.shift:
            moved = moved.roll(self.shift, dims=-2)
        logdet = self.band_width * log_radius_change + point_logdet.squeeze(-1).sum(dim=-1) + extra_logdet
        return moved.to(dtype), logdet.sum(dim=(-1, -2))
