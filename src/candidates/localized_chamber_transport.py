import math

import torch
from torch import nn
from torch.nn.functional import linear, logsigmoid

from src.candidates.attention_kernel import bounded_attention, two_harmonics


def smooth_step(values, low, high):
    profile = ((values - low) / (high - low)).clamp(0, 1)
    return profile.square() * (3 - 2 * profile)


class LocalizedChamberTransport(nn.Module):
    def __init__(
        self, features, inner=1.5, outer=4.0, deviation=0.25, phase=0, chart="shifted_asinh", plateau=2.0,
        log_energy=False, context_heads=0, context_width=8, context_positional=False, stride=1,
    ):
        super().__init__()
        if features < 1 or not 0 < inner < outer < math.inf or not 0 <= deviation < math.pi / 2:
            raise ValueError("use positive features, a finite positive energy collar and a correction below the base angle")
        if phase not in (0, 1):
            raise ValueError("the path priority phase must be zero or one")
        if not isinstance(stride, int) or stride < 1:
            raise ValueError("the candidate stride must be a positive integer")
        if chart not in ("softplus", "shifted_asinh", "shifted_linear") or not 0 < plateau < math.inf:
            raise ValueError("choose a supported chart and a positive finite label plateau")
        if not isinstance(context_heads, int) or context_heads < 0 or context_heads and context_width < 2:
            raise ValueError("global context uses a nonnegative head count and width of at least two when enabled")
        self.features = features
        self.inner = inner
        self.outer = outer
        self.deviation = deviation
        self.phase = phase
        self.stride = stride
        self.chart = chart
        self.log_energy = log_energy
        self.context_heads = context_heads
        self.context_width = context_width
        self.context_positional = context_positional
        self.latent_radius = math.sqrt(outer)
        if chart != "softplus":
            extent = math.asinh(self.latent_radius) if chart == "shifted_asinh" else self.latent_radius
            self.chart_floor = plateau
            self.chart_center = plateau + extent + 1
            self.chart_lower = plateau + 1
            self.chart_upper = self.chart_center + extent
        else:
            self.chart_floor = math.log1p(math.exp(-self.latent_radius))
            self.chart_center = math.log(2)
            self.chart_lower = self.chart_floor
            self.chart_upper = self.latent_radius + self.chart_floor
        self.raw = nn.Parameter(torch.zeros(features))
        if context_heads:
            pipes = context_heads * context_width
            self.project = nn.Linear(features + 1 + (4 if context_positional else 0), 3 * pipes)
            self.readout = nn.Linear(pipes, 1)
            nn.init.normal_(self.readout.weight, std=0.05)
            nn.init.zeros_(self.readout.bias)

    def gate(self, inputs):
        first = inputs[..., 0]
        stride = self.stride
        labels = first.sign() * smooth_step(first.abs(), self.chart_floor / 2, self.chart_floor)
        compatibility = 0.5 * (1 + labels[..., :-stride] * labels[..., stride:])
        positions = torch.arange(compatibility.shape[-1], device=inputs.device)
        priority = ((positions // stride + self.phase) % 2).to(inputs)
        scores = compatibility + priority / 8
        differences = scores[..., stride:] - scores[..., :-stride]
        unit = torch.ones_like(scores[..., :stride])
        left_margin = torch.cat((unit, smooth_step(differences, 1 / 32, 1 / 16)), dim=-1)
        right_margin = torch.cat((smooth_step(-differences, 1 / 32, 1 / 16), unit), dim=-1)
        return smooth_step(compatibility, 3 / 4, 7 / 8) * left_margin * right_margin

    def _chart(self, inputs, gates):
        pairs = torch.stack((inputs[..., :-self.stride, :], inputs[..., self.stride:, :]), dim=-2)
        first = pairs[..., 0]
        signs = first.sign()
        magnitude = first.abs()
        regular = (gates > 0) & ((magnitude > self.chart_lower) & (magnitude < self.chart_upper)).all(dim=-1)
        safe = torch.where(regular[..., None], magnitude, self.chart_center)
        if self.chart == "shifted_asinh":
            latent_first = (safe - self.chart_center).sinh()
        elif self.chart == "shifted_linear":
            latent_first = safe - self.chart_center
        else:
            latent_first = safe + (-torch.expm1(-safe)).log()
        latent = torch.cat((latent_first[..., None], pairs[..., 1:]), dim=-1)
        clipped = latent.clamp(-self.latent_radius, self.latent_radius)
        energy = clipped.square().sum(dim=(-2, -1))
        inside = regular & (energy < self.outer) & (latent.abs() < self.latent_radius).all(dim=(-2, -1))
        return torch.where(inside[..., None, None], latent, 0), signs, torch.where(inside, energy, self.outer)

    @staticmethod
    def _bounded_linear(values, layer):
        weights = layer.weight.to(values).tanh() / math.sqrt(layer.in_features)
        return linear(values, weights, layer.bias.to(values))

    def _context(self, gram_diagonal, support):
        descriptor = torch.cat((support[..., None], support[..., None] * (gram_diagonal / self.outer)), dim=-1)
        if self.context_positional:
            descriptor = torch.cat((descriptor, two_harmonics(descriptor)), dim=-1)
        projected = self._bounded_linear(descriptor, self.project).tanh()
        projected = projected.unflatten(-1, (3, self.context_heads, self.context_width))
        query, key, value = (part.transpose(-3, -2) for part in projected.unbind(dim=-3))
        attended = bounded_attention(query, key, value, "linear").transpose(-3, -2).flatten(-2)
        return self._bounded_linear(attended, self.readout).squeeze(-1)

    def _transform(self, inputs, direction):
        if inputs.ndim < 2 or inputs.shape[-1] != self.features or inputs.shape[-2] == 0:
            raise ValueError("expected a nonempty sequence with the configured feature count")
        dtype = inputs.dtype
        x = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        if x.shape[-2] <= self.stride:
            return inputs, x.new_zeros(x.shape[:-2])
        gates = self.gate(x)
        latent, signs, energy = self._chart(x, gates)
        weights = self.raw.to(x).tanh() / math.sqrt(self.features)
        gram_diagonal = latent.square().sum(dim=-2)
        score = (gram_diagonal * weights).sum(dim=-1)
        if self.log_energy:
            collar = 1 - smooth_step(energy.clamp_min(self.inner).log(), math.log(self.inner), math.log(self.outer))
        else:
            collar = 1 - smooth_step(energy, self.inner, self.outer)
        support = gates * collar
        if self.context_heads:
            score = score + self._context(gram_diagonal, support)
        angles = direction * support * (math.pi / 2 + self.deviation * score.tanh())
        cosine, sine = angles.cos()[..., None], angles.sin()[..., None]
        left, right = latent.unbind(dim=-2)
        mapped = torch.stack((cosine * left + sine * right, -sine * left + cosine * right), dim=-2)
        if self.chart == "shifted_asinh":
            first_delta = mapped[..., 0].asinh() - latent[..., 0].asinh()
            logdet = -0.5 * (mapped[..., 0].square().log1p() - latent[..., 0].square().log1p()).sum(dim=(-2, -1))
        elif self.chart == "shifted_linear":
            first_delta = mapped[..., 0] - latent[..., 0]
            logdet = x.new_zeros(x.shape[:-2])
        else:
            first_delta = torch.logaddexp(mapped[..., 0], mapped.new_zeros(())) - torch.logaddexp(
                latent[..., 0], latent.new_zeros(())
            )
            logdet = (logsigmoid(mapped[..., 0]) - logsigmoid(latent[..., 0])).sum(dim=(-2, -1))
        corrections = torch.cat(((first_delta * signs)[..., None], mapped[..., 1:] - latent[..., 1:]), dim=-1)
        delta_left, delta_right = corrections.unbind(dim=-2)
        empty = torch.zeros_like(x[..., :self.stride, :])
        y = x + torch.cat((delta_left, empty), dim=-2) + torch.cat((empty, delta_right), dim=-2)
        return y.to(dtype), logdet

    def forward(self, x):
        return self._transform(x, 1)

    def inverse(self, y):
        return self._transform(y, -1)
