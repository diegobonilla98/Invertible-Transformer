import math

import torch
from torch import nn

from src.candidates.attention_kernel import signed_factor_attention
from src.candidates.pair_metric_cycle_phase import PairMetricCyclePhase


class PairMetricController(nn.Module):
    descriptor_count = 9
    context_count = 1
    with_clock = True

    def __init__(self, width=8, limit=3.5, context="joint"):
        super().__init__()
        if width < 1 or not 0 < limit < math.inf or context not in ("joint", "pooled", "exchange", "local"):
            raise ValueError("use a positive width and limit and a supported metric controller")
        self.width, self.limit, self.context = width, limit, context
        self.project = nn.Linear(self.descriptor_count, 4 * width)
        self.combine = nn.Linear((1 + self.context_count) * width, width)
        self.output = nn.Linear(width, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def _descriptors(self, energies):
        count = energies.shape[-2]
        index = torch.arange(count, device=energies.device)
        quarter = (4 * index) // count
        inside = (4 * index).remainder(count)
        parity_index = torch.where(quarter < 2, inside // 4, index)
        parity = (1 - 2 * parity_index.remainder(2)).to(energies)
        if self.context == "exchange":
            quarter = torch.where(quarter == 1, 0, quarter)
        block = quarter.unsqueeze(-1) == torch.arange(4, device=energies.device)
        if self.with_clock:
            phase = 2 * math.pi * (inside.to(energies) / count)
            temporal = torch.stack((phase.sin(), phase.cos(), parity), dim=-1)
        else:
            temporal = parity.unsqueeze(-1)
        positional = torch.cat((block.to(energies), temporal), dim=-1)
        positional = positional.expand(*energies.shape[:-1], self.descriptor_count - 2)
        return torch.cat((energies, positional), dim=-1)

    def _context(self, query, key, value):
        if self.context == "local":
            return (query + key + value) / 3
        if self.context != "joint":
            query = query.mean(dim=-2, keepdim=True).expand_as(query)
        return signed_factor_attention(query, key, value)

    def forward(self, energies):
        desc = self._descriptors(energies)
        local, query, key, value = self.project(desc).tanh().split(self.width, dim=-1)
        context = self._context(query, key, value)
        signal = self.combine(torch.cat((local, context), dim=-1)).tanh()
        return self.limit * self.output(signal).squeeze(-1).tanh()


class RolePairMetricController(PairMetricController):
    descriptor_count = 7
    context_count = 2
    with_clock = False

    def _context(self, query, key, value):
        if self.context == "local":
            return 0.5 * torch.cat((query + key, query + value), dim=-1)
        if self.context != "joint":
            query = query.mean(dim=-2, keepdim=True).expand_as(query)
        bank = max(1, key.shape[-2] // 4)
        first = signed_factor_attention(query, key[..., :bank, :], value[..., :bank, :])
        second = signed_factor_attention(query, key[..., bank:2 * bank, :], value[..., bank:2 * bank, :])
        if self.context == "exchange":
            first = second = (first + second) / 2
        return torch.cat((first, second), dim=-1)


class ContextualPairMetricCycle(PairMetricCyclePhase):
    controller_type = PairMetricController

    def __init__(self, width=8, limit=0.9, floor=0.15, damping=0.1, positional=False, context="factored",
                 readout_scale=2.0, metric_width=8, metric_limit=3.5, metric_context="joint"):
        super().__init__(width=width, limit=limit, floor=floor, damping=damping, positional=positional,
                         context=context, readout_scale=readout_scale)
        self.metric = self.controller_type(metric_width, metric_limit, metric_context)

    def _allocation_weights(self, energies, log_weight, log_mass):
        log_weight = log_weight + self.metric(energies)
        return log_weight, torch.logaddexp(log_weight, log_weight.roll(1, dims=-1))


class RoleContextualPairMetricCycle(ContextualPairMetricCycle):
    controller_type = RolePairMetricController
