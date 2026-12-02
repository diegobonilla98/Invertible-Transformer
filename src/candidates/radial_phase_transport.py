import math

import torch
from torch import nn

from src.candidates.compact_pair_radial import CompactPairRadialTransport
from src.candidates.grouped_quadratic_fibre import quadratic_spline_displacement


class RadialPhaseTransport(CompactPairRadialTransport):
    def __init__(self, features, heads=2, width=8, bins=4, inner=(0.25, 3.0), outer=(0.125, 4.0),
                 max_deviation=0.8, positional=False, mean_query=False, shift=0, attention_kind="signed",
                 readout_scale=1.0, spline_builder=quadratic_spline_displacement, phase_mode="mobius",
                 phase_limit=None, initial_phase=0.35):
        super().__init__(features, heads, width, bins, inner, outer, max_deviation, positional, mean_query, shift,
                         attention_kind, readout_scale, spline_builder)
        if phase_mode not in ("mobius", "rotation"):
            raise ValueError("phase mode must be mobius or rotation")
        if phase_limit is None:
            phase_limit = 0.65 if phase_mode == "mobius" else 2.0
        upper = 1.0 if phase_mode == "mobius" else math.inf
        if not abs(initial_phase) < phase_limit < upper:
            raise ValueError("initial phase must be strictly within the admissible phase bounds")
        self.phase_mode, self.phase_limit = phase_mode, phase_limit
        self.phase = nn.Parameter(torch.full((features,), math.atanh(initial_phase / phase_limit)))

    @staticmethod
    def _mobius_delta(left, right, amount):
        denominator = (1 + amount * left).square() + (amount * right).square()
        common = 2 * amount * right / denominator
        delta_left = common * right
        delta_right = -common * (amount + left)
        return delta_left, delta_right, denominator

    @staticmethod
    def _rotation_delta(left, right, amount):
        common = 2 * amount / (1 + amount.square())
        return -common * (amount * left + right), common * (left - amount * right)

    def _phase_coordinates(self, pairs):
        radius, guard, active, signature = self._polar(pairs)
        left, right = pairs.unbind(-2)
        supported = guard > 0
        unit_left = torch.where(supported, left, radius) / radius
        unit_right = torch.where(supported, right, 0) / radius
        strength = self.phase_limit * self.phase.to(radius).tanh()
        if self.phase_mode == "mobius":
            coordinate = strength * (radius / (1 + radius))
            offset_left, offset_right, _ = self._mobius_delta(unit_left, unit_right, coordinate)
        else:
            coordinate = strength * radius
            offset_left, offset_right = self._rotation_delta(unit_left, unit_right, -coordinate)
        signature = signature + torch.cat((guard * offset_left, guard * offset_right), dim=-1)
        return radius, guard, active, signature, unit_left, unit_right, strength, coordinate

    def _transform(self, inputs, direction):
        dtype = inputs.dtype
        x = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        shifted, pairs = self._layout(x)
        if pairs.shape[-3] == 0:
            return inputs, x.new_zeros(x.shape[:-2])
        radius, _, active, signature, left, right, strength, phase_coordinate = self._phase_coordinates(pairs)
        coordinate = torch.where(active, (radius - self.inner[0]) / self.half_span - 1, 1)
        delta, logdet = self.spline_builder(coordinate, self._tables(signature), coordinate.new_ones((1,)), 1.0,
                                           self.max_deviation, direction)
        delta_radius = self.half_span * delta[..., 0]
        mapped_radius = radius + delta_radius
        relative_change = delta_radius / radius
        logdet = logdet[..., 0] + relative_change.log1p()
        if self.phase_mode == "mobius":
            mapped_phase = strength * (mapped_radius / (1 + mapped_radius))
            difference = -strength * ((delta_radius / (1 + radius)) / (1 + mapped_radius))
            phase_change = difference / (1 - phase_coordinate * mapped_phase)
            delta_left, delta_right, denominator = self._mobius_delta(left, right, phase_change)
            logdet = logdet + torch.log1p(-phase_change.square()) - denominator.log()
        else:
            phase_change = (strength * delta_radius) / (1 + phase_coordinate * (strength * mapped_radius))
            delta_left, delta_right = self._rotation_delta(left, right, phase_change)
        phase_offset = torch.stack((delta_left, delta_right), dim=-2)
        displacement = relative_change[..., None, :] * pairs + mapped_radius[..., None, :] * phase_offset
        mapped = (pairs + displacement).flatten(-3, -2)
        if mapped.shape[-2] != shifted.shape[-2]:
            mapped = torch.cat((mapped, shifted[..., -1:, :]), dim=-2)
        if self.shift:
            mapped = mapped.roll(self.shift, dims=-2)
        return mapped.to(dtype), logdet.sum(dim=(-2, -1))
