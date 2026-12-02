import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SortedRouting:
    order: torch.Tensor
    undo: torch.Tensor
    gate: torch.Tensor


def gather_tokens(values, indices):
    return values.gather(-2, indices[..., None].expand_as(values))


def _isolated_endpoints(sorted_keys, cutoff):
    tokens = sorted_keys.shape[-1]
    separated = sorted_keys[..., 1:] - sorted_keys[..., :-1] > cutoff
    boundary = torch.ones_like(sorted_keys[..., :1], dtype=torch.bool)
    eligible = torch.cat((boundary, separated), dim=-1) & torch.cat((separated, boundary), dim=-1)
    masked_keys = torch.where(eligible, sorted_keys, float("inf"))
    centres, locations = masked_keys.sort(dim=-1)
    first = torch.searchsorted(centres, sorted_keys - 2 * cutoff)
    targets = first[..., None] + torch.arange(5, device=sorted_keys.device)
    safe_targets = targets.clamp_max(tokens - 1)
    centre_keys = centres.gather(-1, safe_targets.flatten(-2)).unflatten(-1, (tokens, 5))
    distance = (centre_keys - sorted_keys[..., None]).abs()
    transition = (targets < tokens) & (distance > cutoff) & (distance < 2 * cutoff)
    distance = torch.where(transition, distance, 1.5 * cutoff)
    reciprocal_difference = cutoff / (distance - cutoff) - cutoff / (2 * cutoff - distance)
    increments = -torch.logaddexp(torch.zeros_like(distance), reciprocal_difference)
    increments = torch.where(transition, increments, 0)
    total = torch.zeros_like(centres).scatter_add(-1, safe_targets.flatten(-2), increments.flatten(-2))
    centre_gate = torch.where(torch.isfinite(centres), total.exp(), 0)
    return torch.zeros_like(sorted_keys).scatter(-1, locations, centre_gate)


def sorted_routing(keys, cutoff=0.1):
    if keys.ndim < 1 or keys.shape[-1] < 1 or not keys.is_floating_point():
        raise ValueError("keys must be floating point with a nonempty last dimension")
    if not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("routing cutoff must be finite and positive")
    if keys.dtype in (torch.float16, torch.bfloat16):
        keys = keys.float()
    tokens = keys.shape[-1]
    sorted_keys, order = keys.sort(dim=-1, stable=True)
    ranks = torch.arange(tokens, device=keys.device).expand_as(order)
    undo = torch.zeros_like(order).scatter(-1, order, ranks)
    if tokens == 1:
        return SortedRouting(order, undo, keys[..., :0])
    endpoints = _isolated_endpoints(sorted_keys, cutoff)
    paired = 2 * (tokens // 2)
    gate = endpoints[..., :paired:2] * endpoints[..., 1:paired:2]
    return SortedRouting(order, undo, gate)
