import torch
from torch import nn

from src.architectures.scalar_warp import rational_warp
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
        return rational_warp(x, a, direction)

    def _feature_scale(self, x):
        return torch.tanh(self.log_scale.to(x))

    def _feature_bias(self, x):
        return self.bias.to(x)

    def _feature_affine(self, x):
        return self._feature_scale(x), self._feature_bias(x)

    @staticmethod
    def _affine_logdet(scale, tokens):
        return tokens * scale.sum() if scale.ndim == 1 else scale.sum(dim=(-2, -1))

    def forward(self, x):
        dtype = x.dtype
        x = x.float() if dtype in (torch.float16, torch.bfloat16) else x
        scale, bias = self._feature_affine(x)
        y = (x @ self._rotation(1, x)) * torch.exp(scale) + bias
        y, logdet = self._warp(y, 1)
        return y.to(dtype), logdet + self._affine_logdet(scale, x.shape[-2])

    def inverse(self, y):
        dtype = y.dtype
        y = y.float() if dtype in (torch.float16, torch.bfloat16) else y
        scale, bias = self._feature_affine(y)
        x, logdet = self._warp(y, -1)
        x = ((x - bias) * torch.exp(-scale)) @ self._rotation(-1, x)
        return x.to(dtype), logdet - self._affine_logdet(scale, y.shape[-2])


class FlowBlock(nn.Module):
    def __init__(self, features, mixer, feature_factory=FeatureTransport):
        super().__init__()
        self.features = feature_factory(features)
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
    def __init__(self, features, mixer_factory, depth, feature_factory=FeatureTransport):
        super().__init__()
        self.layers = nn.ModuleList(FlowBlock(features, mixer_factory(), feature_factory) for _ in range(depth))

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
