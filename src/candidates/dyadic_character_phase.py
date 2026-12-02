import math

import torch
from torch import nn
from torch.nn.functional import linear

from src.candidates.attention_kernel import signed_factor_attention, two_harmonics
from src.candidates.overlap_cycle_phase import _bounded_coordinates, _complex_product


class DyadicCharacterPhase(nn.Module):
    def __init__(self, width=8, limit=0.9, positional=True, context="factored",
                 geometry="dyadic", readout_scale=2.0, include_global=True, max_interval=None, guard_exponent=None):
        super().__init__()
        if width < 1 or not 0 < limit < 1 or not 0 < readout_scale < math.inf:
            raise ValueError("use positive finite widths and scales and a limit in (0, 1)")
        if context not in ("factored", "mean", "local") or geometry not in ("dyadic", "banked"):
            raise ValueError("choose a supported context and dyadic layout")
        if max_interval is not None and (type(max_interval) is not int or max_interval < 1):
            raise ValueError("use a positive integer interval cap")
        if guard_exponent is not None and not 0.5 < guard_exponent < math.inf:
            raise ValueError("use a finite guard exponent above one half")
        self.width = width
        self.limit = limit
        self.positional = positional
        self.context = context
        self.geometry = geometry
        self.readout_scale = readout_scale
        self.include_global = include_global
        self.max_interval = max_interval
        self.guard_exponent = guard_exponent
        self.project = nn.Linear(6 + 6 * int(positional), 4 * width)
        self.readout = nn.Linear(2 * width, 2)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def _center(self, descriptor, tags):
        if self.positional:
            positions = tags.expand(*descriptor.shape[:-1], 2)
            descriptor = torch.cat((descriptor, two_harmonics(descriptor), positions), dim=-1)
        weights = self.project.weight.to(descriptor).tanh() / math.sqrt(self.project.in_features)
        projected = linear(descriptor, weights, self.project.bias.to(descriptor).tanh()).tanh()
        local, query, key, value = projected.split(self.width, dim=-1)
        if self.context == "factored":
            context = signed_factor_attention(query, key, value)
        elif self.context == "mean":
            context = ((query + key + value).mean(dim=-2, keepdim=True) / 3).expand_as(value)
        else:
            context = (query + key + value) / 3
        weights = self.readout.weight.to(descriptor).tanh() * (self.readout_scale / math.sqrt(2 * self.width))
        raw = linear(torch.cat((local, context), dim=-1), weights, self.readout.bias.to(descriptor).tanh())
        return self.limit * _bounded_coordinates(raw, 1.0)

    def _descriptor(self, left, right):
        difference = left - right
        return torch.stack((left, right, left * right, difference, difference.square(), 0.5 * (left + right)), dim=-1)

    def _guard(self, positive, negative, live, span):
        log_span = math.log(span)
        log_average_positive = positive - log_span
        log_average_negative = negative - log_span
        normalizer = torch.logaddexp(torch.zeros_like(log_average_positive), log_average_positive)
        if self.guard_exponent is None:
            log_guard = math.log(4) - 2 * normalizer - log_average_negative
        else:
            reciprocal_normalizer = torch.logaddexp(torch.zeros_like(log_average_negative), log_average_negative)
            log_guard = self.guard_exponent * (math.log(4) - normalizer - reciprocal_normalizer)
        return torch.where(live, log_guard.clamp_max(0).exp(), 0)

    def _has_global(self, planes):
        return self.include_global and (self.max_interval is None or planes <= self.max_interval)

    def _head_state(self, planes, include_global):
        count = planes.shape[-2]
        peak = planes.detach().abs().amax(dim=-1, keepdim=True)
        live = peak.squeeze(-1) > 0
        scale = torch.where(live.unsqueeze(-1), peak, 1)
        scaled = planes / scale
        norm = torch.where(live, scaled.square().sum(dim=-1), 1).sqrt()
        sign = planes.new_tensor((1.0, -1.0))
        unit = torch.where(live.unsqueeze(-1), scaled / norm.unsqueeze(-1), planes.new_tensor((1.0, 0.0)))
        log_radius_squared = 2 * (scale.squeeze(-1).log() + norm.log())
        energy = torch.where(live, log_radius_squared.sigmoid(), 0)
        leaf_live, leaf_energy = live, energy
        positive, negative = log_radius_squared, -log_radius_squared
        characters, guards, descriptors, tags, spans = [], [], [], [], []
        global_parts = []
        log_count = max(math.log(count), math.log(2))
        span = 1
        while unit.shape[-2] > 1 and (self.max_interval is None or 2 * span <= self.max_interval):
            active = unit.shape[-2]
            paired = active - active % 2
            if include_global and paired != active:
                global_parts.append(unit[..., -1:, :])
            left, right = unit[..., :paired, :].unflatten(-2, (paired // 2, 2)).unbind(-2)
            half_energies = energy[..., :paired].unflatten(-1, (paired // 2, 2))
            descriptors.append(self._descriptor(*half_energies.unbind(-1)))
            energy = half_energies.mean(dim=-1)
            span *= 2
            characters.append(_complex_product(left, right * sign))
            unit = _complex_product(left, right)
            positive = torch.logaddexp(*positive[..., :paired].unflatten(-1, (paired // 2, 2)).unbind(-1))
            negative = torch.logaddexp(*negative[..., :paired].unflatten(-1, (paired // 2, 2)).unbind(-1))
            live = live[..., :paired].unflatten(-1, (paired // 2, 2)).all(dim=-1)
            guards.append(self._guard(positive, negative, live, span))
            spans.append(span)
            tags.append(planes.new_tensor((math.log(span) / log_count, 0.0)).expand(paired // 2, 2))
        if include_global:
            for part in global_parts:
                unit = _complex_product(unit, part)
            characters.append(unit)
            positive = log_radius_squared.logsumexp(dim=-1, keepdim=True)
            negative = (-log_radius_squared).logsumexp(dim=-1, keepdim=True)
            guards.append(self._guard(positive, negative, leaf_live.all(dim=-1, keepdim=True), count))
            left, right = leaf_energy.split(((count + 1) // 2, count // 2), dim=-1)
            first = left.mean(dim=-1, keepdim=True)
            second = right.mean(dim=-1, keepdim=True) if count > 1 else first
            descriptors.append(self._descriptor(first, second))
            tags.append(planes.new_tensor(((math.log(count) / log_count), 1.0)).expand(1, 2))
        return torch.cat(characters, dim=-2), torch.cat(guards, dim=-1), torch.cat(descriptors, dim=-2), torch.cat(tags), spans

    def _layout(self, planes):
        half = planes.shape[-2] // 2
        first, second = planes[..., :half, :], planes[..., half:2 * half, :]
        pairs = torch.stack((first, second), dim=-2).flatten(-3, -2)
        return torch.cat((pairs, planes[..., 2 * half:, :]), dim=-2)

    def _undo_layout(self, planes):
        half = planes.shape[-2] // 2
        pairs = planes[..., :2 * half, :].unflatten(-2, (half, 2))
        return torch.cat((*pairs.unbind(-2), planes[..., 2 * half:, :]), dim=-2)

    def _plane_shifts(self, angles, spans, planes, include_global):
        top_count = planes // spans[-1] if spans else 1
        movement = angles.new_zeros((*angles.shape[:-1], top_count))
        stop = angles.shape[-1] - int(include_global)
        for span in reversed(spans):
            count = planes // span
            delta = angles[..., stop - count:stop] / span
            if movement.shape[-1] != count:
                movement = torch.cat((movement, torch.zeros_like(delta[..., -1:])), dim=-1)
            movement = torch.stack((movement + delta, movement - delta), dim=-1).flatten(-2)
            stop -= count
        if movement.shape[-1] != planes:
            movement = torch.cat((movement, torch.zeros_like(movement[..., -1:])), dim=-1)
        if include_global:
            movement = movement + angles[..., -1:] / planes
        return movement

    def _prepare(self, inputs):
        dtype = inputs.dtype
        x = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        if x.ndim < 2 or not x.is_floating_point() or x.shape[-2] == 0 or x.shape[-1] < 2 or x.shape[-1] % 2:
            raise ValueError("expected a real nonempty sequence with positive even feature dimension")
        count = x.shape[-2] * (x.shape[-1] // 2)
        planes = x.reshape(*x.shape[:-2], count, 2)
        if self.geometry == "banked":
            planes = self._layout(planes)
        return x, planes, count

    def head_spans(self, planes):
        if type(planes) is not int or planes < 1:
            raise ValueError("use a positive integer plane count")
        maximum = planes if self.max_interval is None else min(planes, self.max_interval)
        spans = []
        for level in range(1, maximum.bit_length()):
            span = 2**level
            spans.extend([span] * (planes // span))
        if self._has_global(planes):
            spans.append(planes)
        return tuple(spans)

    def radius_guards(self, inputs):
        x, planes, count = self._prepare(inputs)
        global_enabled = self._has_global(count)
        if (count == 1 or self.max_interval == 1) and not global_enabled:
            return x.new_zeros((*x.shape[:-2], 0))
        return self._head_state(planes, global_enabled)[1]

    def _transform(self, inputs, direction):
        x, planes, count = self._prepare(inputs)
        global_enabled = self._has_global(count)
        if (count == 1 or self.max_interval == 1) and not global_enabled:
            return inputs, x.new_zeros(x.shape[:-2])
        characters, guards, descriptors, tags, spans = self._head_state(planes, global_enabled)
        center = direction * guards.unsqueeze(-1) * self._center(descriptors, tags)
        offset_x, offset_y = _complex_product(characters, center * center.new_tensor((1.0, -1.0))).unbind(dim=-1)
        angles = -2 * torch.atan2(offset_y, 1 + offset_x)
        rotation = self._plane_shifts(angles, spans, count, global_enabled)
        sine = rotation.sin()
        cosine_delta = -2 * (0.5 * rotation).sin().square()
        left, right = planes.unbind(dim=-1)
        mapped = torch.stack((left + (cosine_delta * left - sine * right),
                              right + (sine * left + cosine_delta * right)), dim=-1)
        if self.geometry == "banked":
            mapped = self._undo_layout(mapped)
        power = center.square().sum(dim=-1)
        logdet = (torch.log1p(-power) - torch.log1p(2 * offset_x + power)).sum(dim=-1)
        return mapped.reshape_as(x).to(inputs.dtype), logdet

    def forward(self, x):
        return self._transform(x, 1)

    def inverse(self, y):
        return self._transform(y, -1)
