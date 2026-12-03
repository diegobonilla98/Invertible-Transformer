import math

import torch
from torch import nn
from torch.nn.functional import scaled_dot_product_attention

from src.candidates.attention_kernel import two_harmonics
from src.candidates.learned_companion_frame import (
    LearnableCompanionBasis,
    LearnedFrameCharacterTransport,
    LearnedFrameMixedHarmonicTransport,
)


class _ContextualCompanionFrame:
    def _initialize_contextual_frame(self, frame_cap):
        if not math.isfinite(frame_cap) or frame_cap <= 0:
            raise ValueError("the contextual quaternion scale must be finite and positive")
        self.frame_cap = frame_cap
        self.angular_channels = self.scalar_channels + self.band_width
        self.frame_channels = 6
        self.readout_channels = self.angular_channels + self.frame_channels
        self.readout = nn.Linear(self.heads * self.width, self.bands * self.readout_channels, bias=False)
        nn.init.zeros_(self.readout.weight)

    def load_static_readout(self, weight):
        expected = (self.bands * self.angular_channels, self.readout.in_features)
        if tuple(weight.shape) != expected:
            raise ValueError("the static companion readout must match the bands, tables, and attention width")
        with torch.no_grad():
            target = self.readout.weight.unflatten(0, (self.bands, self.readout_channels))
            target[..., :self.angular_channels, :].copy_(weight.unflatten(0, (self.bands, self.angular_channels)))
            target[..., self.angular_channels:, :].zero_()

    def _parameters_at(self, signature):
        signature = signature.transpose(-3, -2).flatten(-2)
        if self.positional:
            signature = torch.cat((signature, two_harmonics(signature)), dim=-1)
        projected = self._bounded_linear(signature, self.projection).tanh().unflatten(-1, (3, self.heads, self.width))
        query, key, value = (part.transpose(-3, -2) for part in projected.unbind(-3))
        context = scaled_dot_product_attention(query, key, value).transpose(-3, -2).flatten(-2)
        logits = self._bounded_linear(context, self.readout)
        logits = logits.unflatten(-1, (self.bands, self.readout_channels)).transpose(-3, -2)
        scalar, angular = logits.split((self.scalar_channels, self.band_width + self.frame_channels), dim=-1)
        tables = scalar.unflatten(-1, (self.table_width, self.table_channels))
        return tables + self.base_table.to(tables).unsqueeze(-3), angular

    def _contextual_basis(self, logits):
        local_spins = self.frame_cap * logits.tanh().unflatten(-1, (2, 3))
        left, right = LearnableCompanionBasis._normalize(local_spins).unbind(dim=-2)
        products = (left[..., :, None] * right[..., None, :]).flatten(-2)
        rotation = (products @ self.companion_basis.products.to(logits)).unflatten(-1, (4, 4))
        return self.companion_basis(logits) @ rotation

    def _companion_action(self, values, parameters, gate, direction):
        angular, frame = parameters.split((self.band_width, self.frame_channels), dim=-1)
        eligible = (values.detach().abs() <= 1).all(dim=-1, keepdim=True)
        safe = torch.where(eligible, values, 0)
        basis = self._contextual_basis(frame)
        coordinates = (safe[..., None, :] @ basis).squeeze(-2)
        profile = self._angle_profile(coordinates, basis, safe.square().sum(dim=-1))
        local_gate = gate * profile * eligible.squeeze(-1)
        delta, logdet = self._action(coordinates, angular, local_gate, direction)
        return (delta[..., None, :] @ basis.mT).squeeze(-2), logdet


class ContextualCompanionFrameTransport(_ContextualCompanionFrame, LearnedFrameCharacterTransport):
    def __init__(
        self, features, *, frame_cap=0.75, learn_core=False, frame_init_scale=0.0,
        initial_basis=None, guard_inner=0.85, **settings,
    ):
        super().__init__(
            features, placement="angular", angular_guard="torus", frame_init_scale=frame_init_scale,
            freeze_frame=not learn_core, initial_basis=initial_basis, guard_inner=guard_inner, **settings,
        )
        self._initialize_contextual_frame(frame_cap)


class ContextualMixedCompanionFrameTransport(_ContextualCompanionFrame, LearnedFrameMixedHarmonicTransport):
    def __init__(
        self, features, *, frame_cap=0.75, learn_core=False, frame_init_scale=0.0,
        initial_basis=None, guard_inner=0.85, **settings,
    ):
        super().__init__(
            features, placement="angular", angular_guard="torus", frame_init_scale=frame_init_scale,
            freeze_frame=not learn_core, initial_basis=initial_basis, guard_inner=guard_inner, **settings,
        )
        self._initialize_contextual_frame(frame_cap)
