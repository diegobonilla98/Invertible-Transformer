import math

import torch
from torch import nn

from src.candidates.localized_chamber_transport import smooth_step


def _norm(state):
    peak = state.detach().abs().amax(dim=-1)
    live = peak > 0
    scaled = state / torch.where(live, peak, 1)[..., None]
    return peak * torch.where(live, scaled.square().sum(dim=-1), 1).sqrt()


def _bump(coordinate):
    size = coordinate.abs()
    excess = (1 - size).clamp_min(0)
    value = torch.where(size <= 0.5, 1 - 2 * coordinate.square(), 2 * excess.square())
    slope = torch.where(size <= 0.5, -4 * coordinate, -4 * coordinate.sign() * excess)
    return value, slope


def _inverse_bump(value, gain):
    point = value.clamp(-1, 1)
    left_y, right_y = -0.5 + 0.5 * gain, 0.5 + 0.5 * gain
    left, center = point < left_y, point < right_y
    anchor = torch.where(left, -1, torch.where(center, -0.5, 0.5))
    origin = torch.where(left, -1, torch.where(center, left_y, right_y))
    slope = torch.where(left, 1, torch.where(center, 1 + 2 * gain, 1 - 2 * gain))
    quadratic = torch.where(left | ~center, 2 * gain, -2 * gain)
    delta = point - origin
    root = (slope.square() + 4 * quadratic * delta).sqrt()
    return anchor + 2 * delta / (slope + root)


def _rotation_change(left, right, angle):
    sine = angle.sin()[..., None]
    cosine_change = -2 * (0.5 * angle).sin().square()[..., None]
    return cosine_change * left + sine * right, cosine_change * right - sine * left


class NoncompactQuadrantRoute(nn.Module):
    def __init__(
        self, features, plateau=0.4, radius_scale=1.0, payload_scale=2.0, angular_gain=0.1,
        payload_gain=1.25, inner=0.45, outer=0.65, phase=0, learnable=False,
    ):
        super().__init__()
        if features < 2 or not 0 < plateau < math.inf or not 0 < radius_scale < math.inf:
            raise ValueError("use at least two features and positive finite route and radius scales")
        if not 0 < inner < outer < math.pi / 4 or not 0 <= angular_gain < inner / 2:
            raise ValueError("angular support must fit inside the quadrant with a strictly positive slope margin")
        if not 0 <= payload_gain <= math.pi / 2 or phase not in (0, 1):
            raise ValueError("payload rotation must remain in [0, pi / 2] and path phase must be 0 or 1")
        self.features, self.plateau, self.radius_scale = features, plateau, radius_scale
        self.payload_scale = payload_scale
        if not 0 < self.payload_scale < math.inf:
            raise ValueError("payload scale must be positive and finite")
        self.inner, self.outer, self.phase = inner, outer, phase
        self.angular_gain, self.payload_gain = angular_gain, payload_gain
        if learnable:
            if not 0 <= angular_gain < 0.49 * inner or not 0 < payload_gain < math.pi / 2:
                raise ValueError("learnable initial gains must be interior to their respective bounded ranges")
            self.raw_angular = nn.Parameter(torch.tensor(math.atanh(angular_gain / (0.49 * inner))))
            self.raw_payload = nn.Parameter(torch.tensor(math.log(payload_gain / (math.pi / 2 - payload_gain))))
        else:
            self.register_parameter("raw_angular", None)
            self.register_parameter("raw_payload", None)

    def _gains(self, like):
        if self.raw_angular is None:
            return self.angular_gain, self.payload_gain
        return (0.49 * self.inner) * self.raw_angular.to(like).tanh(), (math.pi / 2) * self.raw_payload.to(like).sigmoid()

    def gate(self, inputs):
        x = (inputs[..., 0] / self.plateau).clamp(-1, 1)
        score = 0.5 * x * (3 - x.square())
        compatibility = 0.5 * (1 + score[..., :-1] * score[..., 1:])
        eligible = smooth_step(compatibility, 0.75, 1.0)
        blocking = smooth_step(compatibility, 0.5, 0.75)
        unit = torch.ones_like(blocking[..., :1])
        exclude_left = torch.cat((unit, 1 - blocking[..., :-1]), dim=-1)
        exclude_right = torch.cat((1 - blocking[..., 1:], unit), dim=-1)
        high = ((torch.arange(eligible.shape[-1], device=inputs.device) + self.phase) % 2).bool()
        return eligible * torch.where(high, 1, exclude_left * exclude_right)

    def _transform(self, inputs, direction):
        if inputs.ndim < 2 or inputs.shape[-1] != self.features or inputs.shape[-2] == 0:
            raise ValueError("expected a nonempty token axis and the configured feature count")
        dtype = inputs.dtype
        x = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        if x.shape[-2] == 1:
            return inputs, x.new_zeros(x.shape[:-2])
        gates = self.gate(x)
        signs = x[..., 0].sign()
        difference = x[..., 0].abs() - self.plateau
        valid = (gates > 0) & (difference[..., :-1] > 0) & (difference[..., 1:] > 0)
        distances = torch.stack((difference[..., :-1], difference[..., 1:]), dim=-1)
        safe = torch.where(valid[..., None], distances, 1)
        scale = safe.detach().amax(dim=-1)
        coordinates = safe / scale[..., None]
        radius = scale * coordinates.square().sum(dim=-1).sqrt()
        theta = torch.atan2(coordinates[..., 1], coordinates[..., 0])
        angle_offset = theta - math.pi / 4
        outer_guard = 1 - smooth_step(angle_offset.abs(), self.inner, self.outer)
        relative = torch.minimum(radius, radius.new_tensor(self.radius_scale)) / radius.clamp_min(self.radius_scale)
        angular_gain, payload_gain = self._gains(x)
        amplitude = torch.where(valid, gates * angular_gain * (2 * relative / (1 + relative.square())), 0)
        normalized = angle_offset / self.inner
        coordinate = normalized if direction == 1 else _inverse_bump(normalized, amplitude / self.inner)
        bump, slope = _bump(coordinate)
        offset = -direction * amplitude * bump
        dl, dr = _rotation_change(safe[..., :1], safe[..., 1:], offset)
        dl, dr = dl * signs[..., :-1, None], dr * signs[..., 1:, None]

        payload_left, payload_right = x[..., :-1, 1:], x[..., 1:, 1:]
        norm = _norm(torch.cat((payload_left, payload_right), dim=-1))
        decay = self.payload_scale / torch.hypot(norm, norm.new_tensor(self.payload_scale))
        radius_gate = smooth_step(radius, 0, self.radius_scale)
        payload = torch.where(valid, gates * payload_gain * radius_gate * outer_guard * decay, 0)
        ul, ur = _rotation_change(payload_left, payload_right, direction * payload)
        left, right = torch.cat((dl, ul), dim=-1), torch.cat((dr, ur), dim=-1)
        pad = torch.zeros_like(x[..., :1, :])
        output = x + torch.cat((left, pad), dim=-2) + torch.cat((pad, right), dim=-2)
        logdet = direction * torch.log1p(amplitude * (slope / self.inner)).sum(dim=-1)
        return output.to(dtype), logdet

    def forward(self, x):
        return self._transform(x, 1)

    def inverse(self, y):
        return self._transform(y, -1)
