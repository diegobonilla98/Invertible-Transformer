import math

import torch
from torch import nn


class IsotropicScaleMixture(nn.Module):
    def __init__(self, weights, variances):
        super().__init__()
        if (weights.ndim != 1 or len(weights) < 1 or weights.shape != variances.shape
                or not weights.is_floating_point() or not variances.is_floating_point()
                or not torch.all(weights.isfinite() & (weights > 0))
                or not torch.all(variances.isfinite() & (variances > 0))):
            raise ValueError("equal-length positive finite mixture weights and variances are required")
        self.register_buffer("log_weights", weights.detach().log().log_softmax(dim=0))
        self.register_buffer("variances", variances.detach().clone())

    def log_density(self, state):
        state = state.float() if state.dtype in (torch.float16, torch.bfloat16) else state
        dimension = state.shape[-2] * state.shape[-1]
        energy = state.square().sum(dim=(-2, -1))
        variance = self.variances.to(state)
        score = -0.5 * (dimension * (math.log(2 * math.pi) + variance.log()) + energy[..., None] / variance)
        return torch.logsumexp(score + self.log_weights.to(state), dim=-1)

    def sample(self, count, tokens, features, generator=None):
        component = torch.multinomial(self.log_weights.exp(), count, replacement=True, generator=generator)
        state = torch.randn(count, tokens, features, dtype=self.variances.dtype, device=self.variances.device,
                            generator=generator)
        return state * self.variances[component].sqrt()[:, None, None]

    @classmethod
    @torch.no_grad()
    def fit(cls, windows, components=8, updates=100, floor=1e-5):
        if (windows.ndim != 3 or min(windows.shape) < 1 or not windows.is_floating_point()
                or not 1 <= components <= len(windows) or updates < 1 or not 0 < floor < math.inf):
            raise ValueError("use real sample windows and positive finite EM settings")
        dimension = windows.shape[-2] * windows.shape[-1]
        power = windows.detach().double().square().sum(dim=(-2, -1)) / dimension
        if not power.isfinite().all():
            raise ValueError("the training sample energies must be finite")
        probabilities = (torch.arange(components, dtype=power.dtype, device=power.device) + 0.5) / components
        variance = torch.quantile(power, probabilities).clamp_min(floor)
        weights = torch.full_like(variance, 1 / components)
        for _ in range(updates):
            scores = -0.5 * dimension * (variance.log() + power[:, None] / variance) + weights.log()
            responsibility = scores.softmax(dim=-1)
            mass = responsibility.sum(dim=0).clamp_min(1e-10)
            weights = mass / mass.sum()
            variance = ((power[:, None] * responsibility).sum(dim=0) / mass).clamp_min(floor)
        return cls(weights.to(windows), variance.to(windows))
