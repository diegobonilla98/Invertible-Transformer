import math

import torch
from torch import nn
from torch.nn.functional import linear

from src.candidates.attention_kernel import two_harmonics
from src.candidates.grouped_quadratic_fibre import quadratic_spline_displacement


def _complex_product(a, b):
    ar, ai = a.unbind(-1)
    br, bi = b.unbind(-1)
    return torch.stack((ar * br - ai * bi, ar * bi + ai * br), dim=-1)


def _conjugate(a):
    real, imag = a.unbind(-1)
    return torch.stack((real, -imag), dim=-1)


def _step(x):
    amount = x.clamp(0, 1)
    return amount.square() * (3 - 2 * amount)


def _angular(z, energy, raw, gate, order, direction):
    coordinate = z * (1 + 2 * energy).rsqrt()[..., None]
    if order == 2:
        coordinate = _complex_product(coordinate, coordinate)
    if order == 3:
        coordinate = _complex_product(coordinate, _complex_product(coordinate, coordinate))
    center = (direction * 0.45 * gate)[..., None] * raw.tanh()
    offset = _complex_product(center, _conjugate(coordinate))
    real, imag = offset.unbind(-1)
    denominator = 1 + real
    slope = (2 * real + real.square() + imag.square()).log1p()
    logdet = (-real.square() - imag.square()).log1p() - slope
    if order == 1:
        inverse_square = (denominator.square() + imag.square()).reciprocal()
        cosine = 1 - 2 * imag.square() * inverse_square
        sine = 2 * denominator * imag * inverse_square
    else:
        angle = (2 / order) * torch.atan2(imag, denominator)
        cosine, sine = angle.cos(), angle.sin()
    return torch.stack((cosine, sine), dim=-1), logdet


def _remote_attention(query, key, value):
    count = query.shape[-2]
    if count == 1:
        return torch.zeros_like(value)
    query = query * (0.25 + query.square().sum(dim=-1, keepdim=True)).rsqrt()
    key = key * (0.25 + key.square().sum(dim=-1, keepdim=True)).rsqrt()
    divisor = count - 1
    local = 1 + 0.8 * (query * key).sum(dim=-1, keepdim=True)
    weighted = value / divisor
    numerator = weighted.sum(dim=-2, keepdim=True) + 0.8 * (query @ (key.mT @ weighted)) - local * weighted
    normalization = (count - local) / divisor + 0.8 * (query @ (key.sum(dim=-2, keepdim=True).mT / divisor))
    return numerator / normalization


class MonomialFibreTransport(nn.Module):
    def __init__(self, *, heads=2, width=7, mode="joint", value_kind="signed", shift=0,
                 reverse_roles=False, energy_bounds=(0.008, 0.04, 8.0, 12.0),
                 product_bounds=(12.0, 28.0), spline_builder=quadratic_spline_displacement):
        super().__init__()
        if mode not in ("joint", "radial", "angle") or value_kind not in ("signed", "axis", "local"):
            raise ValueError("invalid fibre action or remote value representation")
        if not (heads >= 1 and width >= 1 and isinstance(shift, int)):
            raise ValueError("positive attention dimensions and an integer shift are required")
        low, left, right, high = energy_bounds
        inner_product, outer_product = product_bounds
        if not (0 < low < left < right < high < math.inf and 0 < inner_product < outer_product < math.inf):
            raise ValueError("expected strictly ordered positive finite guard radii")
        self.heads, self.width = heads, width
        self.mode, self.value_kind = mode, value_kind
        self.shift, self.reverse_roles = shift, reverse_roles
        self.energy_bounds, self.product_bounds = energy_bounds, product_bounds
        self.spline_builder = spline_builder
        self.query_key = nn.Linear(5, 2 * heads * width)
        self.value = nn.Linear(7, heads * width)
        self.local = nn.Linear(7, 6)
        self.remote = nn.Linear(heads * width, 6, bias=False)
        nn.init.zeros_(self.local.weight)
        nn.init.zeros_(self.local.bias)
        nn.init.zeros_(self.remote.weight)

    @staticmethod
    def _project(x, layer):
        weight = layer.weight.to(x).tanh() / math.sqrt(layer.in_features)
        bias = layer.bias.to(x).tanh() if layer.bias is not None else None
        return linear(x, weight, bias)

    def _guard(self, z, w):
        low, left, right, high = self.energy_bounds
        inner_product, outer_product = self.product_bounds
        eligible = ((z.detach().abs().amax(dim=-1) < math.sqrt(2 * high))
                    & (w.detach().abs().amax(dim=-1) < outer_product / low))
        safe_z = torch.where(eligible[..., None], z, 0)
        safe_w = torch.where(eligible[..., None], w, 0)
        energy = 0.5 * safe_z.square().sum(dim=-1)
        product = _complex_product(_complex_product(safe_z, safe_z), _conjugate(safe_w))
        modulus_sq = product.square().sum(dim=-1)
        product_gate = _step((outer_product**2 - modulus_sq) / (outer_product**2 - inner_product**2))
        window = _step((energy - low) / (left - low)) * _step((high - energy) / (high - right))
        gate = window * product_gate
        signature = product * (gate * (1 + modulus_sq).rsqrt())[..., None]
        return safe_z, energy, product_gate, gate, signature

    def _parameters_at(self, signature):
        energy = signature.square().sum(dim=-1, keepdim=True)
        routing = torch.cat((energy, two_harmonics(signature)), dim=-1)
        signed = torch.cat((signature, routing), dim=-1)
        values = (signature if self.value_kind != "axis" else
                  _complex_product(signature, signature) * (energy + 0.04).rsqrt())
        query_key = self._project(routing, self.query_key).tanh().unflatten(-1, (2, self.heads, self.width))
        query, key = (part.transpose(-3, -2) for part in query_key.unbind(-3))
        value = self._project(torch.cat((values, routing), dim=-1), self.value).tanh()
        value = value.unflatten(-1, (self.heads, self.width)).transpose(-3, -2)
        context = _remote_attention(query, key, value).transpose(-3, -2).flatten(-2)
        if self.value_kind == "local":
            context = context * 0
        return self._project(signed, self.local) + 2 * self._project(context, self.remote)

    def _radial(self, energy, gain, logits, direction):
        _, low, high, _ = self.energy_bounds
        half = 0.5 * (high - low)
        neutral = torch.where((energy > low) & (energy < high), (energy - low) / half - 1, 1)
        displacement, logdet = self.spline_builder(neutral[..., None], logits[..., None, :],
                                                   gain[..., None, None], 1.0, 0.85, direction)
        displacement = half * displacement[..., 0, 0]
        updated = energy + displacement
        log_ratio = (displacement / energy.clamp_min(low)).log1p()
        return updated, log_ratio, logdet[..., 0, 0] - 2 * log_ratio

    def _apply_pair(self, z, w, direction):
        safe_z, energy, product_gate, gate, signature = self._guard(z, w)
        params = self._parameters_at(signature)
        log_ratio = torch.zeros_like(energy)
        logdet = torch.zeros_like(energy)
        rotation = torch.stack((torch.ones_like(energy), torch.zeros_like(energy)), dim=-1)
        if direction == 1 and self.mode != "angle":
            energy, log_ratio, logdet = self._radial(energy, product_gate, params[..., :4] if self.mode == "joint" else params, 1)
            safe_z = safe_z * (0.5 * log_ratio).exp()[..., None]
        if self.mode == "joint":
            rotation, change = _angular(safe_z, energy, params[..., 4:], gate, 1, direction)
            logdet = logdet + change
        if self.mode == "angle":
            orders = (1, 2, 3) if direction == 1 else (3, 2, 1)
            for order in orders:
                start = 2 * (order - 1)
                step, change = _angular(safe_z, energy, params[..., start:start + 2], gate, order, direction)
                rotation = _complex_product(rotation, step)
                safe_z = _complex_product(safe_z, step)
                logdet = logdet + change
        if direction == -1 and self.mode != "angle":
            _, log_ratio, change = self._radial(energy, product_gate, params[..., :4] if self.mode == "joint" else params, -1)
            logdet = logdet + change
        source = _complex_product(z, rotation * (0.5 * log_ratio).exp()[..., None])
        target = _complex_product(w, _complex_product(rotation, rotation) * (-log_ratio).exp()[..., None])
        return source, target, logdet

    def _transform(self, inputs, direction):
        if inputs.ndim < 2 or inputs.shape[-1] != 2 or inputs.shape[-2] < 1:
            raise ValueError("expected a nonempty sequence of Cartesian vector pairs")
        dtype = inputs.dtype
        x = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        count = x.shape[-2]
        if count == 1:
            return inputs, x.new_zeros(x.shape[:-2])
        shifted = x.roll(-self.shift, dims=-2) if self.shift else x
        paired = count - count % 2
        a, b = shifted[..., :paired, :].unflatten(-2, (paired // 2, 2)).unbind(-2)
        z, w = (b, a) if self.reverse_roles else (a, b)
        z, w, logdet = self._apply_pair(z, w, direction)
        ordered = (w, z) if self.reverse_roles else (z, w)
        mapped = torch.stack(ordered, dim=-2).flatten(-3, -2)
        if paired != count:
            mapped = torch.cat((mapped, shifted[..., -1:, :]), dim=-2)
        if self.shift:
            mapped = mapped.roll(self.shift, dims=-2)
        return mapped.to(dtype), logdet.sum(dim=-1)

    def forward(self, x):
        return self._transform(x, 1)

    def inverse(self, y):
        return self._transform(y, -1)
