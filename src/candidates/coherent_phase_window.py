import math

import torch
from torch import nn

from src.candidates.coherent_mean_detail import (
    ROOT_HALF,
    CoherentMeanDetailTransport,
    _detail_geometry,
    _detail_update,
)
from src.candidates.large_motion import large_motion_transport
from src.candidates.monomial_fibre import _step


def _perpendicular(vector):
    x, y = vector.unbind(dim=-1)
    return torch.stack((-y, x), dim=-1)


class CoherentPhaseWindowTransport(nn.Module):
    _project = staticmethod(CoherentMeanDetailTransport._project)
    _parameters_at = CoherentMeanDetailTransport._parameters_at
    _transform = CoherentMeanDetailTransport._transform

    def __init__(self, *, heads=2, width=7, mean_limit=.75, radial_limit=.8, angular_limit=.8, shift=0,
                 energy_bounds=(.005, .02, 4., 6.), phase_strength=1.2, detail_scale=1.,
                 detail_angle=True, value_kind="signed"):
        super().__init__()
        low, left, right, high = energy_bounds
        if not (0 < low < left < right < high < math.inf and 0 < detail_scale < math.inf
                and math.isfinite(phase_strength)):
            raise ValueError("use finite ordered positive mean energy bounds, finite phase strength, and positive detail scale")
        if not (0 < mean_limit < 1 and 0 < radial_limit < 1 and 0 < angular_limit < math.sqrt(2)):
            raise ValueError("use bounded positive strengths for the mean, detail radius and detail angle")
        if not (heads >= 1 and width >= 1 and isinstance(shift, int) and isinstance(detail_angle, bool)):
            raise ValueError("use positive attention dimensions, integer shift and Boolean detail angle choice")
        if value_kind not in ("signed", "axis", "local"):
            raise ValueError("use signed, axis or local remote values")
        self.heads, self.width, self.shift = heads, width, shift
        self.mean_limit, self.radial_limit, self.angular_limit = mean_limit, radial_limit, angular_limit
        self.energy_bounds, self.phase_strength, self.detail_scale = energy_bounds, phase_strength, detail_scale
        self.detail_angle, self.value_kind = detail_angle, value_kind
        self.query_key = nn.Linear(5, 2 * heads * width)
        self.value = nn.Linear(7, heads * width)
        self.local = nn.Linear(7, 4)
        self.remote = nn.Linear(heads * width, 4, bias=False)
        nn.init.zeros_(self.local.weight)
        nn.init.zeros_(self.local.bias)
        nn.init.zeros_(self.remote.weight)

    def _mean_fields(self, mean, detail_compact):
        low, left, right, high = self.energy_bounds
        eligible = mean.detach().abs().amax(dim=-1) < math.sqrt(2 * high)
        active_mean = torch.where(eligible[..., None], mean, 0)
        energy = .5 * active_mean.square().sum(dim=-1)
        window = _step((energy - low) / (left - low)) * _step((high - energy) / (high - right))
        phase = -self.phase_strength * window * detail_compact
        normalization = (2 * torch.where(window > 0, energy, 1)).rsqrt()
        unit = active_mean * normalization[..., None]
        signature = window[..., None] * (phase.cos()[..., None] * unit + phase.sin()[..., None] * _perpendicular(unit))
        return energy, window, signature

    def _pair_updates(self, z, w, direction):
        mean = ROOT_HALF * z + ROOT_HALF * w
        detail = ROOT_HALF * z - ROOT_HALF * w
        detail_unit = math.sqrt(self.detail_scale)
        detail = detail / detail_unit
        compact, inverse, softened = _detail_geometry(detail)
        energy, window, signature = self._mean_fields(mean, compact)
        parameters = self._parameters_at(signature).tanh()
        _, low, high, _ = self.energy_bounds
        half = .5 * (high - low)
        mean_shift, mean_logdet = large_motion_transport((energy - low) / half - 1, self.mean_limit * parameters[..., 0],
                                                        direction)
        mean_scale_change = (.5 * (half * mean_shift / energy.clamp_min(low)).log1p()).expm1()
        center = self.angular_limit * parameters[..., 2:] if self.detail_angle else torch.zeros_like(parameters[..., 2:])
        detail_change, detail_logdet, _, _, _, compact_change = _detail_update(
            detail, compact, inverse, softened, self.radial_limit * parameters[..., 1], center, direction)
        phase = direction * self.phase_strength * window * compact_change
        angle_change = (-2 * (.5 * phase).sin().square())[..., None] * mean + phase.sin()[..., None] * _perpendicular(mean)
        mean_change = mean_scale_change[..., None] * mean + (1 + mean_scale_change)[..., None] * angle_change
        detail_change = detail_unit * detail_change
        return (z + ROOT_HALF * (mean_change + detail_change), w + ROOT_HALF * (mean_change - detail_change),
                mean_logdet + detail_logdet)

    def forward(self, inputs):
        return self._transform(inputs, 1)

    def inverse(self, outputs):
        return self._transform(outputs, -1)
