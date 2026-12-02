import torch
from torch import nn


class ExponentialSeed(nn.Module):
    def __init__(self, features, dense=False):
        super().__init__()
        self.raw = nn.Parameter(torch.randn(features, features) * 0.2)
        self.dense = dense

    def _transform(self, x, direction):
        skew = direction * (self.raw - self.raw.mT)
        if self.dense:
            y = torch.matrix_exp(x @ skew @ x.mT) @ x
        else:
            y = x @ torch.matrix_exp(skew @ (x.mT @ x))
        return y, x.new_zeros(x.shape[:-2])

    def forward(self, x):
        return self._transform(x, 1)

    def inverse(self, y):
        return self._transform(y, -1)


class GramCayley(nn.Module):
    def __init__(self, features, heads, contextual=True, bounded=True):
        super().__init__()
        rank = 2 * heads
        self.proj = nn.Parameter(torch.randn(features, rank) / features**0.5)
        self.bias = nn.Parameter(torch.full((heads,), 0.18))
        self.context = nn.Parameter(torch.randn(heads, rank, rank) * 0.12) if contextual else None
        self.bounded = bounded
        self.heads = heads
        self.register_buffer("identity", torch.eye(rank))
        self.register_buffer("pair_skew", torch.tensor([[0.0, -1.0], [1.0, 0.0]]))

    def _transform(self, x, direction):
        if self.bounded:
            energy = x.square().sum(dim=(-2, -1), keepdim=True)
            normalized = x * torch.rsqrt(1 + energy / x.shape[-2])
        else:
            normalized = x
        z = normalized @ self.proj / x.shape[-2]**0.5
        gram = z.mT @ z
        gate = self.bias
        if self.context is not None:
            gate = gate + torch.einsum("...ij,hij->...h", gram, self.context)
        strength = direction * torch.tanh(gate)
        rank = 2 * self.heads
        gram_pairs = gram.reshape(*gram.shape[:-2], self.heads, 2, rank)
        value_pairs = (z.mT @ x).reshape(*gram.shape[:-2], self.heads, 2, x.shape[-1])
        strength = strength[..., :, None, None]
        system = (strength * (self.pair_skew @ gram_pairs)).reshape(*gram.shape)
        residual = (strength * (self.pair_skew @ value_pairs)).reshape(
            *gram.shape[:-2], rank, x.shape[-1]
        )
        correction = torch.linalg.solve_ex(self.identity - 0.5 * system, residual).result
        return x + z @ correction, x.new_zeros(x.shape[:-2])

    def forward(self, x):
        return self._transform(x, 1)

    def inverse(self, y):
        return self._transform(y, -1)
