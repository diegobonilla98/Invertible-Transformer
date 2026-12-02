import math

import torch
from torch import nn
from torch.nn.functional import linear

from src.candidates.attention_kernel import signed_factor_attention, two_harmonics
from src.candidates.grouped_quadratic_fibre import quadratic_spline_displacement


def _smooth_step(fraction):
    inside = (fraction > 0) & (fraction < 1)
    safe = torch.where(inside, fraction, 0.5).clamp(1 / 2048, 1 - 1 / 2048)
    step = (1 / (1 - safe) - 1 / safe).sigmoid()
    return torch.where(inside, step, (fraction >= 1).to(fraction.dtype))


class EnergyTreeTransport(nn.Module):
    def __init__(self, features, group_size=4, heads=2, width=8, bins=6, share_cutoff=0.025, share_guard=0.00625,
                 root_inner=(0.12, 3.8), root_outer=(0.04, 5.0), max_deviation=0.8, move_root=False,
                 readout_scale=1.0, positional=False, layout="adjacent", shift=0, active_depths=None,
                 descriptor_groups=None):
        super().__init__()
        if min(features, heads, width) < 1 or bins < 3 or not 0 < max_deviation < 1:
            raise ValueError("positive dimensions, at least three bins and a slope budget in (0, 1) are required")
        if type(group_size) is not int or group_size < 2 or group_size & (group_size - 1):
            raise ValueError("the group size must be a power of two greater than one")
        if not 0 < share_guard < share_cutoff < 0.5:
            raise ValueError("the share guard must lie strictly below the moving share interval")
        if len(root_inner) != 2 or len(root_outer) != 2 or not (0 < root_outer[0] < root_inner[0] < root_inner[1]
                                                               < root_outer[1] < math.inf):
            raise ValueError("the moving root interval must be strictly inside the positive guard interval")
        if not 0 <= readout_scale < math.inf or layout not in ("adjacent", "interleaved") or type(shift) is not int:
            raise ValueError("choose a finite readout scale and a valid group layout")
        self.features, self.group_size, self.heads, self.width, self.bins = features, group_size, heads, width, bins
        self.depth = group_size.bit_length() - 1
        active_depths = tuple(range(self.depth)) if active_depths is None else tuple(active_depths)
        if (any(type(level) is not int or not 0 <= level < self.depth for level in active_depths)
                or len(active_depths) != len(set(active_depths)) or not (active_depths or move_root)):
            raise ValueError("choose distinct valid share depths, or enable root motion for an empty depth schedule")
        descriptor_groups = group_size if descriptor_groups is None else descriptor_groups
        if type(descriptor_groups) is not int or descriptor_groups < 1 or group_size % descriptor_groups:
            raise ValueError("descriptor groups must divide the token group size")
        self.active_depths = tuple(sorted(active_depths))
        self.last_active = self.active_depths[-1] if self.active_depths else -1
        self.descriptor_groups = descriptor_groups
        self.share_cutoff, self.share_guard = share_cutoff, share_guard
        self.root_inner, self.root_outer = tuple(root_inner), tuple(root_outer)
        self.max_deviation, self.move_root, self.readout_scale = max_deviation, move_root, readout_scale
        self.positional, self.layout, self.shift = positional, layout, shift
        self.rows = sum(2**level for level in self.active_depths) + int(move_root)
        self.base_table = nn.Parameter(torch.zeros(self.rows, bins - 1))
        if readout_scale > 0:
            self.project = nn.Linear(descriptor_groups * (features + 1) + 2 - int(move_root) + 4 * int(positional),
                                     3 * heads * width)
            self.readout = nn.Linear(heads * width, self.rows * (bins - 1), bias=False)
            nn.init.zeros_(self.readout.weight)

    def _layout(self, state, groups):
        body = state[..., :groups * self.group_size, :]
        if self.layout == "adjacent":
            return body.unflatten(-2, (groups, self.group_size))
        return body.unflatten(-2, (self.group_size, groups)).transpose(-3, -2)

    def _statistics(self, groups):
        peak = groups.detach().abs().amax(dim=(-2, -1), keepdim=True).clamp_min(self.root_outer[0])
        scaled = groups / peak
        powers = [scaled.square().sum(dim=-1)]
        for _ in range(self.depth):
            powers.append(powers[-1].unflatten(-1, (-1, 2)).sum(dim=-1))
        root_power = powers[-1]
        positive = root_power > torch.finfo(groups.dtype).tiny
        average = root_power / (self.group_size * self.features)
        root_norm = torch.where(positive, average, 1).sqrt()
        root_rms = torch.where(positive, peak[..., 0] * root_norm, 0)
        low = _smooth_step((root_rms - self.root_outer[0]) / (self.root_inner[0] - self.root_outer[0]))
        high = _smooth_step((self.root_outer[1] - root_rms) / (self.root_outer[1] - self.root_inner[1]))
        path_gate = low * high
        root_gate = path_gate
        fractions = []
        gates = []
        observed_depths = self.depth if self.readout_scale > 0 else self.last_active + 1
        for level in range(self.depth - 1, self.depth - observed_depths - 1, -1):
            parent = powers[level + 1]
            enabled = (path_gate > 0) & (parent > torch.finfo(groups.dtype).tiny)
            children = powers[level].unflatten(-1, (-1, 2))
            safe_children = torch.where(enabled[..., None], children, 0.5)
            safe_total = torch.where(enabled, parent, 1)
            shares = safe_children / safe_total[..., None]
            fractions.append(shares)
            gates.append(torch.where(enabled, path_gate, 0))
            branch_guard = _smooth_step((shares - self.share_guard) / (self.share_cutoff - self.share_guard))
            path_gate = (torch.where(enabled, path_gate, 0)[..., None] * branch_guard).flatten(-2)
        if self.readout_scale > 0:
            radius = torch.where(path_gate > 0, powers[0], 1).sqrt()
            unit = torch.where((path_gate > 0)[..., None], scaled, 0) / radius[..., None]
            descriptor = torch.cat((path_gate[..., None] * unit, path_gate[..., None]), dim=-1)
            if self.descriptor_groups < self.group_size:
                descriptor = descriptor.unflatten(-2, (self.descriptor_groups, self.group_size // self.descriptor_groups))
                descriptor = descriptor.mean(dim=-2)
            descriptor = descriptor.flatten(-2)
            descriptor = torch.cat((descriptor, root_gate), dim=-1)
            if not self.move_root:
                divisor = root_rms.detach().clamp_min(1)
                energy = (root_rms / divisor).square()
                descriptor = torch.cat((descriptor, energy / (energy + divisor.reciprocal().square())), dim=-1)
        else:
            descriptor = None
        return root_rms, root_gate, fractions, gates, descriptor

    def _table(self, coordinates, descriptor):
        if descriptor is None:
            return self.base_table.to(coordinates).expand(*coordinates.shape[:-1], -1, -1)
        if self.positional:
            descriptor = torch.cat((descriptor, two_harmonics(descriptor)), dim=-1)
        weights = self.project.weight.to(descriptor).tanh() / math.sqrt(self.project.in_features)
        projected = linear(descriptor, weights, self.project.bias.to(descriptor).tanh()).tanh()
        query, key, value = (part.transpose(-3, -2) for part in projected.unflatten(-1, (3, self.heads, self.width)).unbind(-3))
        context = (query + signed_factor_attention(query, key, value)).transpose(-3, -2).flatten(-2)
        gain = self.readout_scale / math.sqrt(self.readout.in_features)
        offsets = linear(context, self.readout.weight.to(context).tanh() * gain).unflatten(-1, (self.rows, self.bins - 1))
        return self.base_table.to(coordinates) + offsets

    def _transform(self, inputs, direction):
        if inputs.ndim < 2 or inputs.shape[-2] < 1 or inputs.shape[-1] != self.features or not inputs.is_floating_point():
            raise ValueError("expected a floating tensor with a nonempty token axis and the configured number of features")
        state = inputs.float() if inputs.dtype in (torch.float16, torch.bfloat16) else inputs
        count = state.shape[-2] // self.group_size
        if count == 0:
            return inputs, state.new_zeros(state.shape[:-2])
        shifted = state.roll(-self.shift, dims=-2) if self.shift else state
        groups = self._layout(shifted, count)
        root, root_gate, shares, path_gates, descriptor = self._statistics(groups)
        half_share = 0.5 - self.share_cutoff
        coordinates = [(shares[level][..., 0] - 0.5) / half_share for level in self.active_depths]
        gates = [path_gates[level] for level in self.active_depths]
        if self.move_root:
            half_root = 0.5 * (self.root_inner[1] - self.root_inner[0])
            inside = (root > self.root_inner[0]) & (root < self.root_inner[1])
            safe_root = torch.where(inside, root, self.root_inner[0])
            coordinate = torch.where(inside, (safe_root - self.root_inner[0]) / half_root - 1, 1)
            coordinates.append(coordinate)
            gates.append(root_gate)
        coordinate = torch.cat(coordinates, dim=-1)
        gate = torch.cat(gates, dim=-1)
        table = self._table(coordinate, descriptor)
        delta, log_slope = quadratic_spline_displacement(coordinate, table, gate[..., None], 1.0,
                                                        self.max_deviation, direction)
        delta = delta[..., 0]
        logdet = log_slope[..., 0].sum(dim=(-2, -1))
        if self.move_root:
            movement = (half_root * delta[..., -1:]) / safe_root
            leaf_log_scale = movement.log1p()
            logdet = logdet + (self.features * self.group_size - 1) * leaf_log_scale[..., 0].sum(dim=-1)
        else:
            leaf_log_scale = torch.zeros_like(root)
        offset = 0
        for level, ratio in enumerate(shares[:self.last_active + 1]):
            if level not in self.active_depths:
                leaf_log_scale = leaf_log_scale.repeat_interleave(2, dim=-1)
                continue
            count_at_level = 2**level
            split_moves = delta[..., offset:offset + count_at_level] * half_share
            offset += count_at_level
            interior = (ratio[..., 0] > self.share_cutoff) & (ratio[..., 1] > self.share_cutoff)
            safe_ratio = torch.where(interior[..., None], ratio, 1)
            branch_change = torch.stack((split_moves, -split_moves), dim=-1)
            log_ratio = (branch_change / safe_ratio).log1p()
            beta_exponent = self.features * self.group_size / (4 * count_at_level) - 1
            logdet = logdet + beta_exponent * log_ratio.sum(dim=(-3, -2, -1))
            leaf_log_scale = (leaf_log_scale[..., None] + 0.5 * log_ratio).flatten(-2)
        unresolved = 2**(self.depth - (self.last_active + 1))
        if unresolved > 1:
            leaf_log_scale = leaf_log_scale.repeat_interleave(unresolved, dim=-1)
        moved = groups + leaf_log_scale.expm1()[..., None] * groups
        if self.layout == "interleaved":
            moved = moved.transpose(-3, -2)
        moved = moved.flatten(-3, -2)
        if moved.shape[-2] != shifted.shape[-2]:
            moved = torch.cat((moved, shifted[..., moved.shape[-2]:, :]), dim=-2)
        if self.shift:
            moved = moved.roll(self.shift, dims=-2)
        return moved.to(inputs.dtype), logdet

    def forward(self, state):
        return self._transform(state, 1)

    def inverse(self, state):
        return self._transform(state, -1)
