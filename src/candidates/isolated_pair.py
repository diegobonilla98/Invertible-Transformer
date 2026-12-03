import math

import torch
from torch import nn

from src.candidates.stable_slot_transport import hyperbolic_stretch


CROWD_LOW = .04
CROWD_HIGH = .09
NEAR_SQUARED = .25 ** 2
FAR_SQUARED = 1.


def descending_gate(value, low, high):
    fraction = ((value - low) / (high - low)).clamp(0, 1)
    lower = fraction < .5
    near = torch.where(lower, fraction, 1 - fraction)
    endpoint = near.pow(3) * (10 + near * (-15 + 6 * near))
    return torch.where(lower, 1 - endpoint, endpoint)


def isolation_strength(addresses):
    underflow_distance = -2 * math.log(torch.finfo(addresses.dtype).tiny)
    difference = (addresses.unsqueeze(2) - addresses.unsqueeze(1)).clamp(-underflow_distance, underflow_distance)
    scale = difference.detach().abs().amax(dim=-1).clamp_min(1)
    reduced = difference / scale.unsqueeze(-1)
    distance = scale * (scale.reciprocal().square() + reduced.square().sum(-1)).sqrt()
    diagonal = torch.eye(addresses.shape[1], dtype=torch.bool, device=addresses.device)
    crowd = (-distance).exp().masked_fill(diagonal, 0).sum(-1)
    return descending_gate(crowd, CROWD_LOW, CROWD_HIGH)


def pair_energy_guard(left, right, reach):
    left_scale = left.detach().abs().amax(-1).clamp_min(reach)
    right_scale = right.detach().abs().amax(-1).clamp_min(reach)
    left_energy = (left / left_scale.unsqueeze(-1)).square().sum(-1)
    right_energy = (right / right_scale.unsqueeze(-1)).square().sum(-1)
    common = torch.maximum(left_scale.unsqueeze(-1), right_scale.unsqueeze(-2))
    energy = left_energy.unsqueeze(-1) * (left_scale.unsqueeze(-1) / common).square()
    energy = energy + right_energy.unsqueeze(-2) * (right_scale.unsqueeze(-2) / common).square()
    unit = (reach / common).square()
    core = unit.square()
    tail = (energy - unit).clamp_min(0).square()
    return core / torch.hypot(core, tail)


def pair_fractions(query, key, left, right, reach):
    difference = (query.unsqueeze(2) - key.unsqueeze(1)).clamp(-1, 1)
    near = descending_gate(difference.square().sum(-1), NEAR_SQUARED, FAR_SQUARED)
    available = isolation_strength(query).unsqueeze(-1) * isolation_strength(key).unsqueeze(-2)
    return available * near * pair_energy_guard(left, right, reach)


def isolated_pair_transport(query, key, left, right, reach=3.0, inverse=False):
    if not math.isfinite(reach) or reach <= 0:
        raise ValueError("The pair radius must be positive and finite.")
    if any(t.ndim != 3 for t in (query, key, left, right)):
        raise ValueError("Use batched address and payload matrices.")
    if (query.shape[:2] != left.shape[:2] or key.shape[:2] != right.shape[:2] or query.size(0) != key.size(0)
            or query.size(2) != key.size(2) or left.size(2) != right.size(2) or min(query.shape + key.shape + left.shape) < 1):
        raise ValueError("Match each bank to its payload and the two address and payload widths.")
    fraction = pair_fractions(query, key, left, right, reach)
    angle = math.pi / 2 * fraction
    sine = torch.where(fraction == 1, 1., angle.sin())
    decrement = torch.where(fraction == 1, -1., -2 * (.5 * angle).sin().square())
    if inverse:
        sine = -sine
    moved_left = (1 + decrement.sum(-1, keepdim=True)) * left + sine @ right
    moved_right = (1 + decrement.sum(-2).unsqueeze(-1)) * right - sine.mT @ left
    return moved_left, moved_right, left.new_zeros(left.size(0))


class IsolatedPairFlow(nn.Module):
    def __init__(self, address_width, payload_width, key_width=1, reach=3.0):
        super().__init__()
        self.address_width = address_width
        self.reach = reach
        self.chart = nn.Linear(2 * payload_width, 2 * address_width)
        self.query = nn.Linear(address_width, key_width, bias=False)
        self.key = nn.Linear(address_width, key_width, bias=False)
        self.base_gain = nn.Parameter(torch.full((2 * address_width,), 0.1))
        self.volume = nn.Linear(2 * address_width, 2 * payload_width)

    def forward(self, x, inverse=False, bypass_rotation=False):
        boundary = 2 * self.address_width
        values = x[..., boundary:]
        statistic = x[..., :boundary] + self.chart(values).tanh()
        gain = self.base_gain.tanh()
        if inverse:
            source, address_ld = hyperbolic_stretch(statistic, -gain)
            target = source
        else:
            source = statistic
            target, address_ld = hyperbolic_stretch(source, gain)
        volume_gain = 0.5 * self.volume(source).tanh()
        if inverse:
            values, volume_ld = hyperbolic_stretch(values, -volume_gain)
        if not bypass_rotation:
            left_address, right_address = source.chunk(2,dim=-1)
            left, right = values.chunk(2,dim=-1)
            left, right, _ = isolated_pair_transport(
                self.query(left_address), self.key(right_address), left, right, self.reach, inverse
            )
            values = torch.cat((left,right),dim=-1)
        if not inverse:
            values, volume_ld = hyperbolic_stretch(values, volume_gain)
        raw = target - self.chart(values).tanh()
        return torch.cat((raw,values),dim=-1), (address_ld.sum((1,2)) + volume_ld.sum((1,2)))
