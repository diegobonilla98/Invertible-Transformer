import copy

import torch
from torch import nn

from src.candidates.ball_companion_transport import BallCompanionTransport
from src.candidates.companion_character_transport import companion_character_displacement
from src.candidates.companion_kernel_character import fused_character_displacement


def companion_context(signature, local_only):
    local = signature[..., :4]
    if local_only:
        second, third = local.square(), local.pow(3)
    else:
        pairs = local.shape[-2]
        second = local.roll(pairs // 2, dims=-2)
        third = (local.sum(dim=-2, keepdim=True) - local) / max(pairs - 1, 1)
    return torch.cat((torch.ones_like(local[..., :1]), local, second, third), dim=-1)


def compact_relative_radius(values):
    eligible = (values.detach().abs() <= 1).all(dim=-1, keepdim=True)
    safe = torch.where(eligible, values, 0)
    radial = safe.square().sum(dim=-1)
    shoulder = ((1 - radial) / (1 - 0.82**2)).clamp(0, 1)
    return safe, shoulder.square() * (3 - 2 * shoulder) * eligible.squeeze(-1)


def skew_frame(raw):
    a, b, c, d, e, f = (0.6 * raw.tanh()).unbind(dim=-1)
    zero = torch.zeros_like(a)
    entries = (zero, a, b, c, -a, zero, d, e, -b, -d, zero, f, -c, -e, -f, zero)
    return torch.stack(entries, dim=-1).unflatten(-1, (4, 4))


class CalibratedCompanionReadout(nn.Module):
    def __init__(self, frames, local_only=False, adaptive=False, order=2, kernel="fused"):
        super().__init__()
        self.register_buffer("initial_frame", frames.detach().clone())
        self.register_buffer("identity", torch.eye(4, dtype=frames.dtype, device=frames.device))
        self.weights = nn.Parameter(frames.new_zeros((len(frames), 13, 4)))
        self.offset = nn.Parameter(frames.new_zeros((len(frames), 6))) if adaptive else None
        self.local_only, self.order, self.kernel = local_only, order, kernel

    def parameters_at(self, signature):
        state = companion_context(signature, self.local_only)
        return state @ self.weights.to(state)

    def frame(self, values):
        initial = self.initial_frame.to(values)
        if self.offset is None:
            return initial
        identity = self.identity.to(values)
        skew = skew_frame(self.offset.to(values))
        return initial @ torch.linalg.solve_ex(identity - skew, identity + skew).result

    def apply_parameters(self, values, gate, parameters, direction):
        safe, radial_gate = compact_relative_radius(values)
        frame = self.frame(safe).unsqueeze(-3)
        rotated = (safe.unsqueeze(-2) @ frame).squeeze(-2)
        operation = fused_character_displacement if self.kernel == "fused" else companion_character_displacement
        displacement, logdet = operation(rotated, parameters, gate * radial_gate, direction, "mixed", self.order)
        return (displacement.unsqueeze(-2) @ frame.mT).squeeze(-2), logdet

    def forward(self, values, gate, signature):
        return self.apply_parameters(values, gate, self.parameters_at(signature), 1)


class CalibratedTerminalCharacterTransport(BallCompanionTransport):
    def __init__(self, original, character_readout):
        super().__init__(original.features, bands=original.bands, heads=original.heads, width=original.width,
                         bins=original.bins, radial=original.radial, companion=original.companion,
                         max_deviation=original.max_deviation, positional=original.positional, shift=original.shift,
                         spline_builder=original.spline_builder)
        self.projection = copy.deepcopy(original.projection)
        self.readout = copy.deepcopy(original.readout)
        self.base_table = nn.Parameter(original.base_table.detach().clone())
        self.character_readout = character_readout

    def _parameters_at(self, signature):
        return self._tables(signature), self.character_readout.parameters_at(signature)

    def _companion_action(self, values, parameters, gate, direction):
        return self.character_readout.apply_parameters(values, gate, parameters, direction)
