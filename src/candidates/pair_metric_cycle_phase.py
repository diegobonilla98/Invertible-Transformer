import math

import torch

from src.candidates.overlap_cycle_phase import OverlapCyclePhase, _bounded_coordinates, _complex_conjugate, _complex_product


class PairMetricCyclePhase(OverlapCyclePhase):
    def __init__(self, width=8, limit=0.9, floor=0.15, damping=0.1, positional=False, context="factored",
                 readout_scale=2.0):
        super().__init__(width=width, limit=limit, floor=floor, damping=damping, positional=positional,
                         context=context, geometry="adjacent", readout_scale=readout_scale)

    def _weight_state(self, edges):
        scale = edges.detach().abs().amax(dim=(-2, -1), keepdim=True).clamp_min(self.floor)
        scaled = edges / scale
        denominator = 0.5 * scaled.square().sum(dim=(-2, -1), keepdim=True) + (self.floor / scale).square()
        soft = scaled * denominator.rsqrt()
        log_weight = (-2 * scale.log() - denominator.log()).squeeze(-1).squeeze(-1)
        mass = torch.logaddexp(log_weight, log_weight.roll(1, dims=-1))
        return soft, log_weight, mass

    def _phase_lift(self, delta, log_weight, log_mass):
        current = (log_weight - log_mass).exp() * delta
        following = (log_weight - log_mass.roll(-1, dims=-1)).exp() * delta.roll(-1, dims=-1)
        return 0.5 * torch.stack((current + following, current - following), dim=-1)

    def _allocation_weights(self, energies, log_weight, log_mass):
        return log_weight, log_mass

    def _transform(self, inputs, direction):
        dtype = inputs.dtype
        state = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        if state.ndim < 2 or not state.is_floating_point() or state.shape[-2] == 0 or state.shape[-1] < 2 or state.shape[-1] % 2:
            raise ValueError("expected a real nonempty sequence with positive even feature dimension")
        count = state.shape[-2] * (state.shape[-1] // 2)
        vertices = count // 2
        if vertices < 2:
            return inputs, state.new_zeros(state.shape[:-2])
        planes = state.reshape(*state.shape[:-2], count, 2)
        edges = planes[..., :2 * vertices, :].unflatten(-2, (vertices, 2))
        soft, log_weight, log_mass = self._weight_state(edges)
        plus, minus = soft.unbind(dim=-2)
        incoming = _complex_product(plus, _complex_conjugate(minus)).roll(1, dims=-2)
        character = _complex_product(_complex_product(plus, minus), incoming)
        energies = _bounded_coordinates(edges, 1.0).square().sum(dim=-1)
        desc = torch.cat((energies, energies.roll(1, dims=-2)), dim=-1)
        guard = (log_mass - math.log(self.damping)).sigmoid() / math.sqrt(2)
        center = (direction * guard).unsqueeze(-1) * self._center(desc)
        offset_x, offset_y = _complex_product(character, _complex_conjugate(center)).unbind(dim=-1)
        delta = -2 * torch.atan2(offset_y, 1 + offset_x)
        log_weight, log_mass = self._allocation_weights(energies, log_weight, log_mass)
        rotation = self._phase_lift(delta, log_weight, log_mass)
        sine = rotation.sin()
        cosine_delta = -2 * (0.5 * rotation).sin().square()
        real, imag = edges.unbind(dim=-1)
        moved = torch.stack((real + cosine_delta * real - sine * imag,
                             imag + sine * real + cosine_delta * imag), dim=-1).flatten(-3, -2)
        output = torch.cat((moved, planes[..., 2 * vertices:, :]), dim=-2)
        power = offset_x.square() + offset_y.square()
        logdet = (torch.log1p(-power) - torch.log1p(2 * offset_x + power)).sum(dim=-1)
        return output.reshape_as(state).to(dtype), logdet


class FixedPairMetricCyclePhase(PairMetricCyclePhase):
    def _phase_lift(self, delta, log_weight, log_mass):
        following = delta.roll(-1, dims=-1)
        return 0.25 * torch.stack((delta + following, delta - following), dim=-1)
