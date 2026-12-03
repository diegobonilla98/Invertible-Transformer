import torch
from torch.nn.functional import pad

from src.candidates.coherent_phase_ordered import _earlier_neighbor, _reverse_later_head


def _validate_inputs(query, key, value, block_size):
    if (query.ndim < 2 or query.shape != key.shape or query.shape[:-1] != value.shape[:-1]
            or not query.shape[-2] or not query.shape[-1] or not value.shape[-1]):
        raise ValueError("queries, keys and values must share nonempty paired positions and leading dimensions")
    if (not query.is_floating_point() or query.dtype != key.dtype or query.dtype != value.dtype
            or query.device != key.device or query.device != value.device):
        raise ValueError("queries, keys and values must share a floating dtype and device")
    if block_size is not None and (type(block_size) is not int or block_size < 1):
        raise ValueError("block size must be a positive integer")


def _blocked_prefix(query, key, value, block_size):
    dtype = query.dtype
    if dtype in (torch.float16, torch.bfloat16):
        query, key, value = query.float(), key.float(), value.float()
    pair_count, key_width = key.shape[-2:]
    value_width = value.shape[-1]
    block_size = min(pair_count, min(key_width, value_width) if block_size is None else block_size)
    block_count = (pair_count + block_size - 1) // block_size
    padded_count = block_count * block_size
    groups = (block_count, block_size)
    key = key * (.25 + key.square().sum(dim=-1, keepdim=True)).rsqrt()
    query = query * (.25 + query.square().sum(dim=-1, keepdim=True)).rsqrt()
    if padded_count != pair_count:
        padding = (0, 0, 0, padded_count - pair_count)
        key, query, value = pad(key, padding), pad(query, padding), pad(value, padding)
    key = key.unflatten(-2, groups)
    query = query.unflatten(-2, groups)
    value = value.unflatten(-2, groups)
    local_weights = (1 + .8 * (query @ key.transpose(-2, -1))).tril(diagonal=-1)
    numerator = local_weights @ value
    denominator = local_weights.sum(dim=-1, keepdim=True)
    if block_count > 1:
        moments = (key.transpose(-2, -1) @ value).flatten(-2)
        payload = torch.cat((moments, key.sum(dim=-2), value.sum(dim=-2)), dim=-1)
        prefix = torch.cat((torch.zeros_like(payload[..., :1, :]), payload[..., :-1, :].cumsum(dim=-2)), dim=-2)
        cross, key_total, value_total = prefix.split((key_width * value_width, key_width, value_width), dim=-1)
        numerator = numerator + value_total.unsqueeze(-2) + .8 * (query @ cross.unflatten(-1, (key_width, value_width)))
        counts = torch.arange(block_count, dtype=key.dtype, device=key.device) * block_size
        denominator = denominator + counts[:, None, None] + .8 * (query @ key_total.unsqueeze(-1))
    has_donor = torch.arange(padded_count, device=key.device).view(*groups, 1) > 0
    safe_denominator = torch.where(has_donor, denominator, 1)
    return (numerator / safe_denominator).flatten(-3, -2)[..., :pair_count, :].to(dtype)


def blocked_exclusive_prefix_attention(query, key, value, *, block_size=None):
    _validate_inputs(query, key, value, block_size)
    return _blocked_prefix(query, key, value, block_size)


def blocked_ordered_remote_attention(query, key, value, *, order="prefix", neighbor_weight=.5, block_size=None):
    if order not in ("prefix", "neighbor", "prefix_neighbor") or not 0 <= neighbor_weight <= 1:
        raise ValueError("use a supported order and a neighbor blend weight in [0,1]")
    _validate_inputs(query, key, value, block_size)
    if query.ndim < 3 or query.shape[-3] != 2:
        raise ValueError("expected one earlier and one later head")
    oriented_values = _reverse_later_head(value)
    if order == "neighbor" or (order == "prefix_neighbor" and neighbor_weight == 1):
        context = _earlier_neighbor(oriented_values)
    else:
        context = _blocked_prefix(_reverse_later_head(query), _reverse_later_head(key), oriented_values, block_size)
        if order == "prefix_neighbor" and neighbor_weight:
            context = torch.lerp(context, _earlier_neighbor(oriented_values), neighbor_weight)
    return _reverse_later_head(context)
