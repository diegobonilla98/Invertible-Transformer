import math

import torch
from torch import nn
from torch.nn import functional as F

from src.candidates.attention_kernel import bounded_attention, two_harmonics
from src.candidates.edge import butterfly_order


class PairedTokenRotation(nn.Module):
    def __init__(self, features, heads=2, width=8, level=0, kernel="linear", positional=True,
                 initial_angle=0.0, context_limit=1.0):
        super().__init__()
        if features < 1 or heads < 1 or features % heads or width < 1:
            raise ValueError("features must be divisible by the positive head count and width must be positive")
        if not isinstance(level, int) or level < 0 or kernel not in ("linear", "softmax"):
            raise ValueError("level must be nonnegative and kernel must be linear or softmax")
        if not -math.pi < initial_angle < math.pi or not 0 < context_limit <= math.pi:
            raise ValueError("initial angle must lie inside (-pi, pi) and context limit inside (0, pi]")
        self.features = features
        self.heads = heads
        self.width = width
        self.level = level
        self.kernel = kernel
        self.positional = positional
        self.context_limit = context_limit
        self.base_angle = nn.Parameter(torch.full((heads,), math.atanh(initial_angle / math.pi)))
        self.project = nn.Linear(features + (4 if positional else 0), 3 * heads * width)
        self.output = nn.Linear(heads * width, heads)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def _context(self, query, key, value):
        return bounded_attention(query, key, value, self.kernel)

    def _context_with_statistics(self, query, key, value, descriptions):
        return self._context(query, key, value)

    def _pairing(self, positions):
        return butterfly_order(positions, self.level), positions.numel() // 2

    def _context_scale(self, like):
        return self.context_limit

    def _recipient_scale(self, inverse_radius):
        return inverse_radius

    def _angles(self, pair):
        split = pair.reshape(*pair.shape[:-1], self.heads, self.features // self.heads)
        scale = split.detach().abs().amax(dim=(-3, -1), keepdim=True).clamp_min(1)
        by_head = (split / scale).square().sum(dim=-3)
        reciprocal = scale.squeeze(-3).reciprocal()
        inverse_norm = (by_head.sum(dim=-1, keepdim=True) + reciprocal.square()).rsqrt()
        descriptions = (by_head * inverse_norm.square()).flatten(-2)
        if self.positional:
            descriptions = torch.cat((descriptions, two_harmonics(descriptions)), dim=-1)
        projection = F.linear(descriptions, self.project.weight.to(pair), self.project.bias.to(pair))
        projection = projection.reshape(*projection.shape[:-1], 3, self.heads, self.width)
        query, key, value = (part.transpose(-2, -3).tanh() for part in projection.unbind(dim=-3))
        context = self._context_with_statistics(query, key, value, descriptions).transpose(-2, -3).flatten(-2)
        offset = F.linear(context, self.output.weight.to(pair), self.output.bias.to(pair)).tanh()
        inverse_radius = (reciprocal * inverse_norm).squeeze(-1)
        return math.pi * self.base_angle.to(pair).tanh() + self._context_scale(pair) * offset * self._recipient_scale(
            inverse_radius
        )

    def _transform(self, inputs, sign):
        if inputs.ndim < 2 or inputs.shape[-1] != self.features or inputs.shape[-2] < 1:
            raise ValueError("expected a nonempty token matrix with the configured feature count")
        dtype = inputs.dtype
        x = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        tokens = x.shape[-2]
        positions = torch.arange(tokens, device=x.device)
        order, count = self._pairing(positions)
        logdet = x.new_zeros(x.shape[:-2])
        if count == 0:
            return inputs, logdet
        ordered = x.index_select(-2, order)
        pairs = ordered[..., :2 * count, :].reshape(*x.shape[:-2], count, 2, self.features)
        angle = sign * self._angles(pairs)
        cosine = angle.cos().repeat_interleave(self.features // self.heads, dim=-1)
        sine = angle.sin().repeat_interleave(self.features // self.heads, dim=-1)
        left, right = pairs.unbind(-2)
        updated = torch.stack((cosine * left - sine * right, sine * left + cosine * right), dim=-2).flatten(-3, -2)
        if 2 * count != tokens:
            updated = torch.cat((updated, ordered[..., 2 * count:, :]), dim=-2)
        inverse_order = torch.empty_like(order).scatter(0, order, positions)
        return updated.index_select(-2, inverse_order).to(dtype), logdet

    def forward(self, x):
        return self._transform(x, 1)

    def inverse(self, y):
        return self._transform(y, -1)
