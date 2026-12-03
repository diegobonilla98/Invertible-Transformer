import math

import torch
from torch import nn

from src.candidates.attention_kernel import signed_factor_attention
from src.candidates.overlap_cycle_phase import _bounded_coordinates, _complex_conjugate, _complex_product
from src.candidates.pair_metric_cycle_phase import PairMetricCyclePhase


class RadialTaggedFactorReadout(nn.Module):
    def __init__(self, width, correlation=0.8, payload_scale=3.0):
        super().__init__()
        if width < 1 or not 0 < correlation < 1 or not 0 < payload_scale < math.inf:
            raise ValueError("use positive width and payload scale with correlation strictly between zero and one")
        self.width = width
        self.correlation = correlation
        self.payload_scale = payload_scale
        count = width**2
        centers = torch.linspace(0.45, 0.85, 2 * count, dtype=torch.float64)
        self.tag_radius = 0.16 / (2 * count - 1)
        self.register_buffer("donor_tags", centers[:count])
        self.register_buffer("receiver_tags", centers[count:])
        basis = torch.eye(width, dtype=torch.float64)
        self.register_buffer("key_code", basis.repeat_interleave(width, dim=0))
        self.register_buffer("value_code", basis.repeat(width, 1))

    def factors(self, energies):
        code = energies[..., :1]
        donor = (1 - ((code - self.donor_tags.to(code)) / self.tag_radius).square()).clamp_min(0).pow(3)
        receiver = (1 - ((code - self.receiver_tags.to(code)) / self.tag_radius).square()).clamp_min(0).pow(3)
        keys = donor @ self.key_code.to(code)
        selectors = receiver @ self.value_code.to(code)
        queries = receiver @ self.key_code.to(code)
        values = (donor @ self.value_code.to(code)) * (self.payload_scale * (energies[..., 1:] - 0.5)).tanh()
        return queries, keys, values, selectors

    def forward(self, energies):
        query, key, value, receiver = self.factors(energies)
        context = signed_factor_attention(query, key, value, correlation=self.correlation)
        return (context * receiver).sum(dim=-1)


class RecoverableMetricShear(nn.Module):
    def __init__(self, controller, center=0.65, floor=0.15, damping=0.1, metric_gain=1.5,
                 envelope_damping=0.1):
        super().__init__()
        if not 0 < center < 1 or not 0 < floor < math.inf or not 0 < damping < math.inf or not 0 < metric_gain < math.inf:
            raise ValueError("use positive finite guards and a center strictly between zero and one")
        if not 0 <= envelope_damping < math.inf:
            raise ValueError("use a nonnegative finite envelope damping")
        self.controller = controller
        self.center = center
        self.floor = floor
        self.damping = damping
        self.metric_gain = metric_gain
        self.envelope_damping = envelope_damping

    def _weight_and_shift(self, edges):
        soft, log_base, mass = PairMetricCyclePhase._weight_state(self, edges)
        plus, minus = soft.unbind(dim=-2)
        total = _complex_product(plus, minus)
        difference = _complex_product(_complex_conjugate(plus), minus).roll(1, dims=-2)
        character = _complex_product(total, difference)
        guard = (mass - math.log(self.damping)).sigmoid() * (self.center / math.sqrt(2))
        if self.envelope_damping:
            peak = edges.detach().abs().amax(dim=(-2, -1))
            scaled_peak = torch.maximum(peak, peak.roll(1, dims=-1)).clamp_min(1)
            scale = scaled_peak.unsqueeze(-1).unsqueeze(-1)
            first = (edges / scale).square().sum(dim=(-2, -1))
            second = (edges.roll(1, dims=-3) / scale).square().sum(dim=(-2, -1))
            reciprocal = scaled_peak.reciprocal()
            guard = guard * reciprocal * (reciprocal.square() + self.envelope_damping * (first + second)).rsqrt()
        real, imaginary = (character * guard.unsqueeze(-1)).unbind(dim=-1)
        delta = -2 * torch.atan2(imaginary, 1 + real)
        energies = _bounded_coordinates(edges, 1.0).square().sum(dim=-1)
        log_weight = log_base + 2 * self.metric_gain * self.controller(energies)
        return delta, log_base, log_weight

    def _transport(self, inputs, direction):
        x = inputs.float() if inputs.dtype in (torch.float16, torch.bfloat16) else inputs
        if x.ndim < 2 or x.shape[-1] != 2 or x.shape[-2] < 4 or x.shape[-2] % 2 or not x.is_floating_point():
            raise ValueError("use an even number of at least four real two-coordinate complex planes")
        edges = x.unflatten(-2, (-1, 2))
        delta, _, log_weight = self._weight_and_shift(edges)
        kappa = (0.5 * (log_weight - log_weight.roll(1, dims=-1))).tanh()
        move = direction * kappa * delta
        following = move.roll(-1, dims=-1)
        rotation = 0.25 * torch.stack((move + following, move - following), dim=-1)
        sine = rotation.sin()
        cosine_delta = -2 * (0.5 * rotation).sin().square()
        real, imag = edges.unbind(dim=-1)
        output = torch.stack((real + cosine_delta * real - sine * imag,
                              imag + sine * real + cosine_delta * imag), dim=-1)
        return output.flatten(-3, -2).to(inputs.dtype), x.new_zeros(x.shape[:-2])

    def forward(self, inputs):
        return self._transport(inputs, 1)

    def inverse(self, outputs):
        return self._transport(outputs, -1)
