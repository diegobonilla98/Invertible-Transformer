import math

import torch
from torch import nn
from torch.nn.functional import linear

from src.candidates.attention_kernel import bounded_attention, two_harmonics


def _scale_change(payload, offset, mass):
    increment = (offset * (2 * payload + offset)).sum(dim=-1)
    base = 2 - mass
    root = (base.square() + 4 * increment).sqrt()
    return 2 * increment / (root + base)


def _local_logdet(scale_change, mass, moved_mass, payload_width):
    return (-(payload_width + 1) * torch.log1p(scale_change)
            + torch.log1p((moved_mass - mass) / (2 - moved_mass)))


def _rotate(payload, angle):
    first, second = payload[..., 0], payload[..., 1]
    cosine_change = -2 * (0.5 * angle).sin().square()
    sine = angle.sin()
    rotated_first = first + cosine_change * first - sine * second
    rotated_second = second + cosine_change * second + sine * first
    return torch.cat((rotated_first[..., None], rotated_second[..., None], payload[..., 2:]), dim=-1)


def joint_angular_ball(values, translation, twist, direction):
    if values.shape[-1] < 2 or direction not in (1, -1):
        raise ValueError("use at least two ball dimensions and direction ±1")
    mass = 1 - values.square().sum(dim=-1)
    source = values if direction == 1 else _rotate(values, -twist * mass.square())
    offset = direction * mass[..., None] * translation
    scale_change = _scale_change(source, offset, mass)
    scale = 1 + scale_change
    moved_mass = mass / scale
    moved = source + (offset - scale_change[..., None] * source) / scale[..., None]
    if direction == 1:
        moved = _rotate(moved, twist * moved_mass.square())
    return moved, _local_logdet(scale_change, mass, moved_mass, values.shape[-1])


class JointAngularBallTransport(nn.Module):
    def __init__(self, features, heads=2, width=8, limit=0.75, twist_limit=1.0, positional=False, shift=0):
        super().__init__()
        if features < 4 or min(heads, width) < 1:
            raise ValueError("use at least four features and positive attention dimensions")
        if not (0 < limit < 1 and 0 <= twist_limit < math.inf and isinstance(shift, int)):
            raise ValueError("use a translation limit in (0, 1), a finite twist limit, and integer shift")
        self.features, self.heads, self.width = features, heads, width
        self.limit, self.twist_limit, self.positional, self.shift = limit, twist_limit, positional, shift
        self.project = nn.Linear(1 + (4 if positional else 0), 3 * heads * width)
        self.readout = nn.Linear(heads * width, 3 * (features - 1))
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def _coefficients(self, energy):
        descriptor = energy[..., None]
        if self.positional:
            descriptor = torch.cat((descriptor, two_harmonics(descriptor)), dim=-1)
        weight = self.project.weight.to(descriptor).tanh() / math.sqrt(self.project.in_features)
        qkv = linear(descriptor, weight, self.project.bias.to(descriptor).tanh()).tanh()
        qkv = qkv.unflatten(-1, (3, self.heads, self.width))
        query, key, value = (part.transpose(-3, -2) for part in qkv.unbind(dim=-3))
        context = bounded_attention(query, key, value, "linear").transpose(-3, -2).flatten(-2)
        matrix = self.readout.weight.to(context).tanh() / math.sqrt(self.readout.in_features)
        return linear(context, matrix, self.readout.bias.to(context).tanh()).unflatten(-1, (3, self.features - 1))

    @staticmethod
    def _radial(state):
        peak = state.detach().abs().amax(dim=-1)
        nonzero = peak > 0
        scaled = state / torch.where(nonzero, peak, 1)[..., None]
        norm = torch.where(nonzero, scaled.square().sum(dim=-1), 1).sqrt()
        unit = scaled / norm[..., None]
        radius = peak * norm
        small = radius.clamp_max(1)
        reciprocal = radius.clamp_min(1).reciprocal()
        energy = torch.where(radius <= 1, small.square() / (1 + small.square()), 1 / (1 + reciprocal.square()))
        damping = torch.where(radius <= 1, small / (1 + small.square()), reciprocal / (1 + reciprocal.square()))
        return unit, energy, damping

    @staticmethod
    def _phase_mass(anchor):
        mass = anchor.square().sum(dim=-1)
        norm = torch.linalg.vector_norm(anchor, dim=-1)
        modes = torch.cat((mass[..., None], norm[..., None] * anchor), dim=-1)
        return mass, modes

    def _transform(self, inputs, direction):
        if inputs.ndim < 2 or inputs.shape[-1] != self.features or not inputs.shape[-2]:
            raise ValueError("expected a nonempty sequence with the configured feature count")
        if not inputs.is_floating_point():
            raise ValueError("the ball chart requires real floating point input")
        dtype = inputs.dtype
        state = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        if self.shift:
            state = state.roll(-self.shift, dims=-1)
        unit, energy, damping = self._radial(state)
        anchor, payload = state[..., :2], state[..., 2:]
        anchor_unit, payload_unit = unit[..., :2], unit[..., 2:]
        mass, modes = self._phase_mass(anchor_unit)
        coefficients = self._coefficients(energy).tanh() / 3
        shift = self.limit * coefficients[..., :-1] / math.sqrt(self.features - 2)
        twist = self.twist_limit * coefficients[..., -1]
        if direction == -1:
            angle = -damping * mass * (modes * twist).sum(dim=-1)
            payload, payload_unit = _rotate(payload, angle), _rotate(payload_unit, angle)
        grouped_offset = direction * (shift * modes[..., None]).sum(dim=-2)
        scale_change = _scale_change(payload_unit, damping[..., None] * grouped_offset, mass)
        scale = 1 + scale_change
        moved_mass = mass / scale
        anchor = anchor * scale.rsqrt()[..., None]
        payload = payload + (energy[..., None] * grouped_offset - scale_change[..., None] * payload) / scale[..., None]
        if direction == 1:
            final_modes = modes / scale[..., None]
            angle = damping * moved_mass * (final_modes * twist).sum(dim=-1)
            payload = _rotate(payload, angle)
        mapped = torch.cat((anchor, payload), dim=-1)
        if self.shift:
            mapped = mapped.roll(self.shift, dims=-1)
        logdet = _local_logdet(scale_change, mass, moved_mass, self.features - 2)
        return mapped.to(dtype), logdet.sum(dim=-1)

    def forward(self, inputs):
        return self._transform(inputs, 1)

    def inverse(self, outputs):
        return self._transform(outputs, -1)
