import torch
from torch import nn

from src.candidates.torus import TorusAttention


class Composition(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.layers = nn.ModuleList(layers)

    @staticmethod
    def _apply_layers(x, transforms):
        logdet = x.new_zeros(x.shape[:-2])
        for transform in transforms:
            x, increment = transform(x)
            logdet = logdet + increment
        return x, logdet

    def forward(self, x):
        return self._apply_layers(x, self.layers)

    def inverse(self, y):
        return self._apply_layers(y, (layer.inverse for layer in reversed(self.layers)))


class MixedTorus(nn.Module):
    def __init__(self, features, width=8, kernel="linear", positional=True):
        super().__init__()
        self.mixer = TorusAttention(features, width=width, kernel=kernel, elliptic=True, positional=positional)
        self.mean_log_scale = nn.Parameter(torch.full((features,), 0.4))

    def _mix(self, x, direction):
        multiplier = torch.expm1(direction * self.mean_log_scale.tanh())
        return x + multiplier * x.mean(dim=-2, keepdim=True)

    def forward(self, x):
        y, logdet = self.mixer(self._mix(x, 1))
        return self._mix(y, -1), logdet

    def inverse(self, y):
        x, logdet = self.mixer.inverse(self._mix(y, 1))
        return self._mix(x, -1), logdet
