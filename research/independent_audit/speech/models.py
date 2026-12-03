import math

import torch
from torch import nn

from src.candidates.isolated_pair import IsolatedPairFlow, pair_fractions


ARMS = ("isolated", "bypass", "coupling")
WIDTH = 12
TOKENS = 8
MIXER_SEED = 53783


def fixed_mixers():
    rows = torch.tensor([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], dtype=torch.float32) / 2
    core = torch.block_diag(rows, rows, rows)
    rng = torch.Generator().manual_seed(MIXER_SEED)
    matrices = []
    for _ in range(3):
        order_in = torch.randperm(WIDTH, generator=rng)
        order_out = torch.randperm(WIDTH, generator=rng)
        matrices.append(core[order_in][:, order_out])
    return torch.stack(matrices)


class AttentionCoupling(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(6, 1, bias=False)
        self.key = nn.Linear(6, 1, bias=False)
        self.combine = nn.Linear(12, 3, bias=False)
        self.readout = nn.Linear(3, 12, bias=False)

    def forward(self, x, inverse=False):
        fixed, active = x.chunk(2, dim=-1)
        weights = (self.query(fixed) @ self.key(fixed).mT).softmax(-1)
        received = weights @ fixed
        controls = self.readout(self.combine(torch.cat((fixed, received), dim=-1)).tanh())
        shift, raw_scale = controls.chunk(2, dim=-1)
        log_scale = .75 * raw_scale.tanh()
        if inverse:
            updated = (active - shift) * (-log_scale).exp()
            return torch.cat((fixed, updated), dim=-1), -log_scale.sum((1, 2))
        return torch.cat((fixed, active * log_scale.exp() + shift), dim=-1), log_scale.sum((1, 2))


class SpeechFlow(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"Unknown acoustic flow {arm}")
        self.arm = arm
        self.register_buffer("mixers", fixed_mixers())
        self.blocks = nn.ModuleList(AttentionCoupling() if arm == "coupling" else
                                    IsolatedPairFlow(2, 4, key_width=1, reach=3.) for _ in range(3))
        self.shift = nn.Parameter(torch.zeros(WIDTH))
        self.log_scale = nn.Parameter(torch.zeros(WIDTH))

    def block(self, stage, x, inverse=False, bypass_rotation=False):
        layer = self.blocks[stage]
        if self.arm == "coupling":
            return layer(x, inverse=inverse)
        return layer(x, inverse=inverse, bypass_rotation=bypass_rotation or self.arm == "bypass")

    def forward(self, x, inverse=False, bypass_rotation=False):
        shell_ld = x.size(1) * self.log_scale.sum()
        if inverse:
            x = (x - self.shift) * (-self.log_scale).exp()
            total = -shell_ld
            for stage in range(len(self.blocks) - 1, -1, -1):
                x, ld = self.block(stage, x, True, bypass_rotation)
                total = total + ld
                x = x @ self.mixers[stage]
            return x, total
        total = shell_ld
        for stage in range(len(self.blocks)):
            x, ld = self.block(stage, x @ self.mixers[stage].mT, False, bypass_rotation)
            total = total + ld
        return x * self.log_scale.exp() + self.shift, total

    def route_counts(self, x):
        if self.arm != "isolated":
            raise ValueError("Route occupancy uses fitted full models.")
        rows = []
        for stage, layer in enumerate(self.blocks):
            x = x @ self.mixers[stage].mT
            raw, value = x[..., :4], x[..., 4:]
            statistic = raw + layer.chart(value).tanh()
            a, b = statistic.chunk(2, dim=-1)
            u, v = value.chunk(2, dim=-1)
            fraction = pair_fractions(layer.query(a), layer.key(b), u, v, layer.reach)
            rows.append(torch.stack(((fraction > 0).sum(), (fraction == 1).sum(), fraction.sum(),
                                     (fraction > 0).any(-1).sum(), (fraction > 0).any(-1).any(-1).sum())))
            x = self.block(stage, x)[0]
        return torch.stack(rows)


def standardized_nll(model, x, bypass_rotation=False):
    latent, determinant = model(x, bypass_rotation=bypass_rotation)
    dimension = x.size(1) * x.size(2)
    return .5 * (math.log(2 * math.pi) + latent.square().mean((1, 2))) - determinant / dimension
