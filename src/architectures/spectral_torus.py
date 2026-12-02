import math

import torch
from torch import nn

from src.candidates.torus import TorusAttention


class SpectralTransport(nn.Module):
    def __init__(self, features, rank=4, limit=1.0, learned_modes=False, reference_tokens=None):
        super().__init__()
        if features < 1 or rank < 1:
            raise ValueError("features and rank must be positive")
        if not math.isfinite(limit) or limit <= 0:
            raise ValueError("limit must be finite and positive")
        self.features = features
        self.rank = rank
        self.limit = limit
        initial = torch.full((rank, features), 0.25)
        initial[0].fill_(0.4)
        self.log_scale = nn.Parameter(initial)
        self.mode_rotation = nn.Parameter(torch.zeros(rank, rank)) if learned_modes else None
        if reference_tokens is not None and (not isinstance(reference_tokens, int) or reference_tokens < 1):
            raise ValueError("reference length must be a positive integer")
        reference = None if reference_tokens is None else self._raw_basis(reference_tokens, None, torch.float64)
        self.register_buffer("reference_basis", reference, persistent=False)

    def _raw_basis(self, tokens, device, dtype):
        modes = torch.arange(min(self.rank, tokens), device=device)
        positions = torch.arange(tokens, device=device)
        frequencies = (modes + 1) // 2
        phases = ((positions[:, None] * frequencies) % tokens).to(dtype) * (2 * math.pi / tokens)
        basis = torch.where(modes % 2 == 1, phases.cos(), phases.sin()) * math.sqrt(2 / tokens)
        dc = modes == 0
        nyquist = (tokens % 2 == 0) & (modes == tokens - 1)
        alternating = (1 - 2 * (positions % 2)).to(dtype)
        basis = torch.where(dc, 1 / math.sqrt(tokens), basis)
        return torch.where(nyquist, alternating[:, None] / math.sqrt(tokens), basis)

    def _basis(self, x):
        if x.ndim < 2 or x.shape[-2] < 1 or x.shape[-1] != self.features:
            raise ValueError("expected a nonempty sequence with the configured feature count")
        tokens = x.shape[-2]
        if self.reference_basis is not None and self.reference_basis.shape[0] == tokens:
            basis = self.reference_basis.to(x)
        else:
            basis = self._raw_basis(tokens, x.device, x.dtype)
        if self.mode_rotation is not None:
            mode_count = basis.shape[-1]
            raw = self.mode_rotation[:mode_count, :mode_count].to(x)
            skew = (raw - raw.mT) / math.sqrt(mode_count)
            identity = torch.eye(mode_count, device=x.device, dtype=x.dtype)
            basis = basis @ torch.linalg.solve_ex(identity - skew, identity + skew).result
        return basis

    def _bounded_log_scale(self, basis):
        return self.limit * self.log_scale[:basis.shape[-1]].to(basis).tanh()

    @staticmethod
    def _apply_basis(x, basis, log_scale):
        coefficients = basis.mT @ x
        return x + basis @ (coefficients * log_scale.expm1())

    def _transform(self, inputs, sign):
        dtype = inputs.dtype
        x = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        basis = self._basis(x)
        log_scale = sign * self._bounded_log_scale(basis)
        y = self._apply_basis(x, basis, log_scale)
        return y.to(dtype), log_scale.sum().expand(x.shape[:-2])

    def forward(self, x):
        return self._transform(x, 1)

    def inverse(self, y):
        return self._transform(y, -1)


class SpectralTorus(nn.Module):
    def __init__(self, features, rank=4, width=8, kernel="linear", positional=True, heads=2,
                 conjugate=True, learned_modes=False, reference_tokens=None):
        super().__init__()
        self.chart = SpectralTransport(features, rank, learned_modes=learned_modes, reference_tokens=reference_tokens)
        self.mixer = TorusAttention(features, heads=heads, width=width, kernel=kernel,
                                    positional=positional, elliptic=True)
        self.conjugate = conjugate

    def _transform(self, inputs, sign):
        dtype = inputs.dtype
        x = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        basis = self.chart._basis(x)
        log_scale = self.chart._bounded_log_scale(basis)
        if self.conjugate:
            x = self.chart._apply_basis(x, basis, log_scale)
            operation = self.mixer if sign == 1 else self.mixer.inverse
            x, logdet = operation(x)
            y = self.chart._apply_basis(x, basis, -log_scale)
        elif sign == 1:
            x = self.chart._apply_basis(x, basis, log_scale)
            y, logdet = self.mixer(x)
            logdet = logdet + log_scale.sum()
        else:
            x, logdet = self.mixer.inverse(x)
            y = self.chart._apply_basis(x, basis, -log_scale)
            logdet = logdet - log_scale.sum()
        return y.to(dtype), logdet

    def forward(self, x):
        return self._transform(x, 1)

    def inverse(self, y):
        return self._transform(y, -1)
