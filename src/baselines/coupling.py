import math

import torch
from torch import nn
from torch.nn import functional as functional

from src.architectures.spline_transport import rational_quadratic_spline, spline_derivatives, spline_knots
from src.candidates.attention_kernel import bounded_attention


class AttentionCoupling(nn.Module):
    def __init__(self, features, width, heads=2, positional=False, kernel="softmax"):
        super().__init__()
        if kernel not in ("softmax", "linear"):
            raise ValueError("attention kernel must be softmax or linear")
        self.split = features // 2
        self.heads = heads
        self.positional = positional
        self.kernel = kernel
        self.project = nn.Linear(self.split + (4 if positional else 0), 3 * width)
        self.output = nn.Linear(width + self.split, 2 * (features - self.split))
        nn.init.normal_(self.output.weight, std=0.035)
        nn.init.zeros_(self.output.bias)

    def _conditioning(self, fixed):
        context = fixed
        if self.positional:
            tokens = fixed.shape[-2]
            grid = (torch.arange(tokens, device=fixed.device, dtype=fixed.dtype) + 0.5) * (2 * math.pi / tokens)
            position = torch.stack((grid.sin(), grid.cos(), (2 * grid).sin(), (2 * grid).cos()), dim=-1)
            position = position.expand(*fixed.shape[:-1], 4)
            context = torch.cat((fixed, position), dim=-1)
        projected = functional.linear(context, self.project.weight.to(context), self.project.bias.to(context))
        keys = projected.reshape(*fixed.shape[:-1], 3, self.heads, -1)
        query, key, value = (part.transpose(-2, -3) for part in keys.unbind(dim=-3))
        if self.kernel == "linear":
            query, key = query.tanh(), key.tanh()
        messages = bounded_attention(query, key, value, self.kernel)
        messages = messages.transpose(-2, -3).reshape(*fixed.shape[:-1], -1)
        return torch.cat((fixed, functional.silu(messages)), dim=-1)

    def _transform(self, x, direction):
        fixed, active = x[..., :self.split], x[..., self.split:]
        shift, scale = self.output(self._conditioning(fixed)).chunk(2, dim=-1)
        scale = 0.75 * torch.tanh(scale)
        if direction == 1:
            result = active * torch.exp(scale) + shift
        else:
            result = (active - shift) * torch.exp(-scale)
        return torch.cat((fixed, result), dim=-1), direction * scale.sum(dim=(-2, -1))

    def forward(self, x):
        return self._transform(x, 1)

    def inverse(self, y):
        return self._transform(y, -1)


class IdentityMixer(nn.Module):
    def forward(self, x):
        return x, x.new_zeros(x.shape[:-2])

    def inverse(self, y):
        return self.forward(y)


class AttentionSplineCoupling(AttentionCoupling):
    def __init__(self, features, width, heads=2, positional=False, kernel="softmax", bins=8, bound=3.0):
        if features < 2 or bins < 2 or not 0 < bound < math.inf:
            raise ValueError("a feature pair, at least two bins and a finite positive bound are required")
        super().__init__(features, width, heads, positional, kernel)
        self.bins = bins
        self.bound = bound
        self.active_features = features - self.split
        self.output = nn.Linear(width + self.split, self.active_features * (3 * bins - 1))
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def _transform(self, inputs, direction):
        state = inputs.float() if inputs.dtype in (torch.float16, torch.bfloat16) else inputs
        fixed, active = state[..., :self.split], state[..., self.split:]
        parameters = functional.linear(self._conditioning(fixed), self.output.weight.to(state), self.output.bias.to(state))
        parameters = parameters.unflatten(-1, (self.active_features, 3 * self.bins - 1))
        width, height, derivatives = parameters.split((self.bins, self.bins, self.bins - 1), dim=-1)
        values, logdet = rational_quadratic_spline(active.unsqueeze(-1), spline_knots(width, self.bound),
                                                   spline_knots(height, self.bound), spline_derivatives(derivatives),
                                                   self.bound, direction)
        output = torch.cat((fixed, values.squeeze(-1)), dim=-1)
        return output.to(inputs.dtype), logdet.sum(dim=(-3, -2, -1))
