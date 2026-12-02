import math

import torch
from torch import nn

from src.candidates.energy_tree import EnergyTreeTransport


def _centered_dilation_values(coordinate, time):
    inside = coordinate.abs() < 1
    safe = torch.where(inside, coordinate, 0)
    chart = safe / ((1 - safe) * (1 + safe))
    central = chart.abs() <= 8
    small = torch.where(central, chart, 0)
    exponential = time.exp()
    sinh = small.sinh()
    original_small = sinh.asinh()
    moved_small = (exponential * sinh).asinh()
    central_change = moved_small - original_small

    tail = torch.where(central, 9.0, chart)
    absolute = tail.abs()
    scaled_one = (-absolute).exp()
    scaled_sinh = -0.5 * (-2 * absolute).expm1()
    scaled_moved = exponential * scaled_sinh
    scaled_cosh = torch.hypot(scaled_one, scaled_moved)
    change_factor = time.expm1() * scaled_sinh * (1 + (scaled_moved + scaled_sinh) / (scaled_cosh + 1 - scaled_sinh))
    compressing = time < -1
    local_log = torch.where(compressing, 0, change_factor).log1p()
    tail_change = torch.where(compressing, (scaled_cosh + scaled_moved).log(), local_log)
    direct_tail = absolute + time <= 8
    direct_exponent = torch.where(direct_tail, absolute + time, 0)
    moved_tail_small = (direct_exponent.exp() * scaled_sinh).asinh()
    tail_change = torch.where(direct_tail, moved_tail_small - absolute, tail_change)
    moved_tail = torch.where(direct_tail, moved_tail_small, absolute + tail_change)

    change = torch.where(central, central_change, tail.sign() * tail_change)
    moved = torch.where(central, moved_small, tail.sign() * moved_tail)
    chart_norm = torch.hypot(chart, torch.full_like(chart, 0.5))
    moved_norm = torch.hypot(moved, torch.full_like(moved, 0.5))
    moved_coordinate = moved / (0.5 + moved_norm)
    displacement = change / ((0.5 + chart_norm) * (0.5 + moved_norm) * (1 + safe * moved_coordinate))
    direct = compressing & (moved.abs() < 1)
    displacement = torch.where(direct, moved_coordinate - safe, displacement)
    output = torch.where(direct, moved_coordinate, safe + displacement)
    norm_change = change * ((chart + moved) / (chart_norm + moved_norm))

    central_cosh_change = torch.logaddexp(moved_small, -moved_small) - torch.logaddexp(original_small, -original_small)
    tail_cosh_change = tail_change + (-2 * moved_tail).exp().log1p() - (-2 * absolute).exp().log1p()
    cosh_change = torch.where(central, central_cosh_change, tail_cosh_change)
    log_slope = time - cosh_change - (norm_change / chart_norm).log1p() - (norm_change / (0.5 + chart_norm)).log1p()
    return (torch.where(inside, output, coordinate), torch.where(inside, displacement, 0),
            torch.where(inside, log_slope, 0))


def centered_dilation(coordinate, time):
    output, _, log_slope = _centered_dilation_values(coordinate, time)
    return output, log_slope


def centered_dilation_displacement(coordinate, time):
    _, displacement, log_slope = _centered_dilation_values(coordinate, time)
    return displacement, log_slope


class DilationEnergyTreeTransport(EnergyTreeTransport):
    def __init__(self, features, group_size=4, heads=2, width=8, share_cutoff=0.025, share_guard=0.00625,
                 root_inner=(0.12, 3.8), root_outer=(0.04, 5.0), time_limit=4.0, move_root=False,
                 readout_scale=1.0, positional=False, layout="adjacent", shift=0, active_depths=None,
                 descriptor_groups=None):
        if not 0 < time_limit <= 16 or not math.isfinite(time_limit):
            raise ValueError("the dilation time limit must be positive, finite and at most 16")
        super().__init__(features, group_size=group_size, heads=heads, width=width, bins=3, share_cutoff=share_cutoff,
                         share_guard=share_guard, root_inner=root_inner, root_outer=root_outer, move_root=move_root,
                         readout_scale=readout_scale, positional=positional, layout=layout, shift=shift,
                         active_depths=active_depths, descriptor_groups=descriptor_groups)
        self.bins = 2
        self.time_limit = time_limit
        self.base_table = nn.Parameter(torch.zeros(self.rows, 1))
        if readout_scale > 0:
            self.readout = nn.Linear(heads * width, self.rows, bias=False)
            nn.init.zeros_(self.readout.weight)

    def _transform(self, inputs, direction):
        if inputs.ndim < 2 or inputs.shape[-2] < 1 or inputs.shape[-1] != self.features or not inputs.is_floating_point():
            raise ValueError("expected a floating tensor with a nonempty token axis and the configured number of features")
        if self.time_limit > 8:
            state = inputs.double()
        else:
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
            radial_coordinate = torch.where(inside, (safe_root - self.root_inner[0]) / half_root - 1, 1)
            coordinates.append(radial_coordinate)
            gates.append(root_gate)
        coordinate = torch.cat(coordinates, dim=-1)
        gate = torch.cat(gates, dim=-1)
        time = direction * self.time_limit * gate * self._table(coordinate, descriptor)[..., 0].tanh()
        delta, log_slope = centered_dilation_displacement(coordinate, time)
        logdet = log_slope.sum(dim=(-2, -1))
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
            nodes = 2**level
            split_moves = delta[..., offset:offset + nodes] * half_share
            inside = coordinate[..., offset:offset + nodes].abs() < 1
            offset += nodes
            safe_ratio = torch.where(inside[..., None], ratio, 1)
            branch_change = torch.stack((split_moves, -split_moves), dim=-1)
            log_ratio = (branch_change / safe_ratio).log1p()
            beta_exponent = self.features * self.group_size / (4 * nodes) - 1
            logdet = logdet + beta_exponent * log_ratio.sum(dim=(-3, -2, -1))
            leaf_log_scale = (leaf_log_scale[..., None] + 0.5 * log_ratio).flatten(-2)
        unresolved = 2**(self.depth - self.last_active - 1)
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
