import math

import torch
from torch import nn

from src.candidates.harmonic_phase_edges import HarmonicPhaseEdges, harmonic_edge, matching_order
from src.candidates.periodic_mobius import radius_statistics


class RadialTopologySwitch(HarmonicPhaseEdges):
    def __init__(self, *, levels, threshold=0.46, collar=0.055, **options):
        if len(levels) != 2 or levels[0] == levels[1] or any(not isinstance(level, int) or level < 0 for level in levels):
            raise ValueError("two distinct nonnegative topology levels are required")
        if not 0 < threshold < 1 or not 0 < collar < math.inf:
            raise ValueError("use a threshold in (0, 1) and a positive finite collar")
        super().__init__(level=levels[0], topology="butterfly", **options)
        self.levels, self.collar = tuple(levels), collar
        self.threshold_logit = nn.Parameter(torch.tensor(math.log(threshold / (1 - threshold))))

    def _routing(self, state):
        energy, _ = radius_statistics(*state.unbind(-1))
        difference = energy.mean(dim=-1) - self.threshold_logit.to(energy).sigmoid()
        squared = difference.square()
        return difference > 0, squared / (self.collar**2 + squared)

    def route(self, state):
        dtype = state.dtype
        state = state.float() if dtype in (torch.float16, torch.bfloat16) else state
        return self._routing(state)[0]

    def _transform(self, inputs, direction, radius_guard):
        if inputs.ndim < 2 or inputs.shape[-1] != 2 or inputs.shape[-2] < 1:
            raise ValueError("expected nonempty complex token planes in (..., N, 2) layout")
        dtype = inputs.dtype
        state = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        positions = torch.arange(state.shape[-2], device=state.device)
        lower, lower_count = matching_order(positions, self.topology, self.levels[0])
        upper, upper_count = matching_order(positions, self.topology, self.levels[1])
        count = min(lower_count, upper_count)
        if count == 0:
            return inputs, state.new_zeros(state.shape[:-2])
        upper_route, guard = self._routing(state)
        gather = torch.where(upper_route[..., None], upper, lower)[..., None].expand_as(state)
        selected = state.gather(-2, gather)
        left, right = selected[..., :2 * count, :].unflatten(-2, (count, 2)).unbind(-2)
        amplitude = self._amplitudes(left, right, guard[..., None] * radius_guard)
        left, right, logdet = harmonic_edge(left, right, direction * amplitude, self.order, self.coupling)
        mapped = torch.stack((left, right), dim=-2).flatten(-3, -2)
        completed = torch.cat((mapped, selected[..., 2 * count:, :]), dim=-2)
        return torch.empty_like(state).scatter(-2, gather, completed).to(dtype), logdet.sum(dim=-1)
