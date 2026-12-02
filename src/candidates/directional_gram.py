import math

import torch
from torch import nn
from torch.nn import functional as F

from src.candidates.attention_kernel import bounded_attention, two_harmonics
from src.candidates.gram_adaptive import GramAdaptive


class DirectionalGramAttention(GramAdaptive):
    def __init__(self, features, width=8, heads=2, kernel="linear", positional=True,
                 trainable_direction=True, strength=0.0, residual_weight=1.0):
        super().__init__(features, strength=strength, trainable_direction=trainable_direction,
                         residual_weight=residual_weight)
        if width < 1 or heads < 1 or kernel not in ("softmax", "linear", "pool"):
            raise ValueError("use positive width and heads and a supported attention or pooling kernel")
        self.width = width
        self.heads = heads
        self.kernel = kernel
        self.positional = positional
        self.project = nn.Linear(5 if positional else 1, 3 * heads * width)
        self.readout = nn.Linear(heads * width, 1, bias=False)
        nn.init.normal_(self.readout.weight, std=0.10)

    def _strength(self, projected, projected_energy):
        tokens = projected.shape[-1]
        norm = torch.where(projected_energy > 0, projected_energy, 1).sqrt()
        unit = (projected / norm[..., None])[..., None] * math.sqrt(tokens)
        input_features = torch.cat((unit, two_harmonics(unit)), dim=-1) if self.positional else unit
        project = F.linear(input_features, self.project.weight.to(unit), self.project.bias.to(unit))
        project = project.reshape(*unit.shape[:-1], 3, self.heads, self.width)
        query, key, value = (part.transpose(-2, -3).tanh() for part in project.unbind(dim=-3))
        if self.kernel == "pool":
            attended = ((query + key + value) / 3).tanh()
        else:
            attended = bounded_attention(query, key, value, self.kernel)
        pooled = attended.mean(dim=-2).flatten(-2)
        delta = F.linear(pooled, self.readout.weight.to(unit)).squeeze(-1)
        return self.strength_bound * (self.raw_strength.to(unit) + delta).tanh()
