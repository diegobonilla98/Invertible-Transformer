import torch
from torch import nn

from src.candidates.seed import GramCayley


class FeatureTransport(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.raw = nn.Parameter(torch.zeros(features, features))
        self.bias = nn.Parameter(torch.zeros(features))
        self.log_scale = nn.Parameter(torch.zeros(features))
        self.shape = nn.Parameter(torch.zeros(features))
        self.register_buffer("identity", torch.eye(features))

    def _rotation(self, direction, like):
        raw = self.raw.to(like)
        identity = self.identity.to(like)
        skew = direction * (raw - raw.mT)
        return torch.linalg.solve_ex(identity - skew, identity + skew).result

    def _warp(self, x, direction):
        a = torch.exp(0.9 * torch.tanh(self.shape.to(x)))
        if direction == 1:
            u = x.square()
            fraction = 1 - (1 + u).reciprocal()
            y = x * torch.sqrt(1 + (a - 1) * fraction)
        else:
            v = x.square()
            limited = v.clamp_max(1)
            bias = 1 - limited
            small = 2 / (torch.sqrt(bias.square() + 4 * a * limited) + bias)
            reciprocal = v.clamp_min(1).reciprocal()
            bias = reciprocal - 1
            large = (torch.sqrt(bias.square() + 4 * a * reciprocal) - bias) / (2 * a)
            y = x * torch.sqrt(torch.where(v <= 1, small, large))
            u = y.square()
            fraction = 1 - (1 + u).reciprocal()
        jacobian = 0.5 * torch.log1p((a - 1) * fraction)
        jacobian = jacobian + torch.log1p((a - 1) * fraction / (1 + a * u))
        return y, direction * jacobian.sum(dim=(-2, -1))

    def forward(self, x):
        dtype = x.dtype
        x = x.float() if dtype in (torch.float16, torch.bfloat16) else x
        scale = torch.tanh(self.log_scale.to(x))
        y = (x @ self._rotation(1, x)) * torch.exp(scale) + self.bias.to(x)
        y, logdet = self._warp(y, 1)
        return y.to(dtype), logdet + x.shape[-2] * scale.sum()

    def inverse(self, y):
        dtype = y.dtype
        y = y.float() if dtype in (torch.float16, torch.bfloat16) else y
        scale = torch.tanh(self.log_scale.to(y))
        x, logdet = self._warp(y, -1)
        x = ((x - self.bias.to(x)) * torch.exp(-scale)) @ self._rotation(-1, x)
        return x.to(dtype), logdet - y.shape[-2] * scale.sum()


class FlowBlock(nn.Module):
    def __init__(self, features, mixer):
        super().__init__()
        self.features = FeatureTransport(features)
        self.mixer = mixer

    def forward(self, x):
        x, first = self.features(x)
        x, second = self.mixer(x)
        return x, first + second

    def inverse(self, y):
        y, first = self.mixer.inverse(y)
        y, second = self.features.inverse(y)
        return y, first + second


class SequenceFlow(nn.Module):
    def __init__(self, features, mixer_factory, depth):
        super().__init__()
        self.layers = nn.ModuleList(FlowBlock(features, mixer_factory()) for _ in range(depth))

    def forward(self, x):
        logdet = x.new_zeros(x.shape[:-2])
        for layer in self.layers:
            x, increment = layer(x)
            logdet = logdet + increment
        return x, logdet

    def inverse(self, y):
        logdet = y.new_zeros(y.shape[:-2])
        for layer in reversed(self.layers):
            y, increment = layer.inverse(y)
            logdet = logdet + increment
        return y, logdet


def gram_flow(features, heads, depth):
    return SequenceFlow(features, lambda: GramCayley(features, heads), depth)
