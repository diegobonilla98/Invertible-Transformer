import math

import torch
from torch import nn
from torch.nn.functional import linear

from src.candidates.attention_kernel import signed_factor_attention, two_harmonics


def cycle_stride(vertices):
    stride = max(1, vertices // 3)
    while math.gcd(stride, vertices) != 1:
        stride += 1
    return stride


def _complex_product(a, b):
    ar, ai = a.unbind(dim=-1)
    br, bi = b.unbind(dim=-1)
    return torch.stack((ar * br - ai * bi, ar * bi + ai * br), dim=-1)


def _complex_conjugate(z):
    real, imaginary = z.unbind(dim=-1)
    return torch.stack((real, -imaginary), dim=-1)


def _bounded_coordinates(planes, floor):
    peak = planes.detach().abs().amax(dim=-1, keepdim=True).clamp_min(floor)
    scaled = planes / peak
    power = scaled.square().sum(dim=-1, keepdim=True)
    normalizer = (power + (floor / peak).square()).rsqrt()
    return scaled * normalizer


class OverlapCyclePhase(nn.Module):
    def __init__(self, width=8, limit=0.9, floor=0.15, damping=0.1, positional=True,
                 context="factored", geometry="far", readout_scale=2.0):
        super().__init__()
        if width < 1 or not 0 < limit < 1 or not 0 < floor < math.inf or not 0 < damping < math.inf:
            raise ValueError("use positive finite widths and guards and a limit in (0, 1)")
        if context not in ("factored", "mean", "local") or geometry not in ("far", "adjacent", "banked"):
            raise ValueError("choose a supported context and cycle layout")
        if not 0 < readout_scale < math.inf:
            raise ValueError("use a positive finite readout scale")
        self.width, self.limit, self.floor, self.damping = width, limit, floor, damping
        self.positional, self.context, self.geometry = positional, context, geometry
        self.readout_scale = readout_scale
        self.project = nn.Linear(4 + 5 * int(positional), 4 * width)
        self.readout = nn.Linear(2 * width, 2)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def _center(self, descriptor):
        if self.positional:
            positions = torch.arange(descriptor.shape[-2], device=descriptor.device)
            parity = (1 - 2 * (positions % 2)).to(descriptor.dtype).expand_as(descriptor[..., 0])
            descriptor = torch.cat((descriptor, two_harmonics(descriptor), parity.unsqueeze(-1)), dim=-1)
        weights = self.project.weight.to(descriptor).tanh() / math.sqrt(self.project.in_features)
        local, query, key, value = linear(descriptor, weights, self.project.bias.to(descriptor).tanh()).tanh().split(
            self.width, dim=-1)
        if self.context == "factored":
            context = signed_factor_attention(query, key, value)
        elif self.context == "mean":
            pooled = (query + key + value).mean(dim=-2, keepdim=True) / 3
            context = pooled.expand_as(value)
        else:
            context = (query + key + value) / 3
        weights = self.readout.weight.to(descriptor).tanh() * (self.readout_scale / math.sqrt(2 * self.width))
        raw = linear(torch.cat((local, context), dim=-1), weights, self.readout.bias.to(descriptor).tanh())
        return self.limit * _bounded_coordinates(raw, 1.0)

    def _head_state(self, edges, stride):
        normalized = _bounded_coordinates(edges, self.floor)
        outgoing_plus, outgoing_minus = normalized.unbind(dim=-2)
        incoming_plus = outgoing_plus.roll(stride, dims=-2)
        incoming_minus = _complex_conjugate(outgoing_minus.roll(stride, dims=-2))
        character = _complex_product(_complex_product(outgoing_plus, outgoing_minus),
                                     _complex_product(incoming_plus, incoming_minus))
        energies = _bounded_coordinates(edges, 1.0).square().sum(dim=-1)
        descriptor = torch.cat((energies, energies.roll(stride, dims=-2)), dim=-1)
        edge_peak = edges.detach().abs().amax(dim=(-2, -1))
        head_peak = torch.maximum(edge_peak, edge_peak.roll(stride, dims=-1)).clamp_min(1.0)
        scale = head_peak.unsqueeze(-1).unsqueeze(-1)
        outgoing_power = (edges / scale).square().sum(dim=(-2, -1))
        incoming_power = (edges.roll(stride, dims=-3) / scale).square().sum(dim=(-2, -1))
        envelope_power = head_peak.reciprocal().square() + self.damping * (outgoing_power + incoming_power)
        envelope = head_peak.reciprocal() * envelope_power.rsqrt()
        return character, descriptor, envelope

    def _transform(self, inputs, direction):
        dtype = inputs.dtype
        x = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        if x.ndim < 2 or not x.is_floating_point() or x.shape[-2] == 0 or x.shape[-1] < 2 or x.shape[-1] % 2:
            raise ValueError("expected a real nonempty sequence with positive even feature dimension")
        planes = x.reshape(*x.shape[:-2], -1, 2)
        vertices = planes.shape[-2] // 2
        if vertices < 2:
            return inputs, x.new_zeros(x.shape[:-2])
        stride = cycle_stride(vertices) if self.geometry == "far" else 1
        if self.geometry == "banked":
            signs = 1 - 2 * (torch.arange(vertices, device=x.device) % 2).to(x.dtype)
            reflection = torch.stack((torch.ones_like(signs), signs), dim=-1)
            edges = torch.stack((planes[..., vertices:2 * vertices, :] * reflection,
                                 planes[..., :vertices, :]), dim=-2)
        else:
            edges = planes[..., :2 * vertices, :].unflatten(-2, (vertices, 2))
        character, descriptor, envelope = self._head_state(edges, stride)
        center = direction * envelope.unsqueeze(-1) * self._center(descriptor)
        offset_x, offset_y = _complex_product(character, _complex_conjugate(center)).unbind(dim=-1)
        delta = -2 * torch.atan2(offset_y, 1 + offset_x)
        neighbor = delta.roll(-stride, dims=-1)
        rotation = 0.25 * torch.stack((delta + neighbor, delta - neighbor), dim=-1)
        sine = rotation.sin()
        cosine_delta = -2 * (0.5 * rotation).sin().square()
        left, right = edges.unbind(dim=-1)
        moved = torch.stack((left + (cosine_delta * left - sine * right),
                             right + (sine * left + cosine_delta * right)), dim=-1)
        if self.geometry == "banked":
            moved_plus, moved_minus = moved.unbind(dim=-2)
            moved = torch.cat((moved_minus, moved_plus * reflection), dim=-2)
        else:
            moved = moved.flatten(-3, -2)
        output = torch.cat((moved, planes[..., 2 * vertices:, :]), dim=-2)
        power = offset_x.square() + offset_y.square()
        logdet = (torch.log1p(-power) - torch.log1p(2 * offset_x + power)).sum(dim=-1)
        return output.reshape_as(x).to(dtype), logdet

    def forward(self, x):
        return self._transform(x, 1)

    def inverse(self, y):
        return self._transform(y, -1)
