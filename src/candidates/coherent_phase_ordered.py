import torch

from src.candidates.attention_kernel import two_harmonics
from src.candidates.coherent_phase_hybrid import CoherentHybridPhaseWindowTransport
from src.candidates.monomial_fibre import _complex_product


def _reverse_later_head(values):
    earlier, later = values.unbind(dim=-3)
    return torch.stack((earlier, later.flip(-2)), dim=-3)


def _earlier_neighbor(values):
    return torch.cat((torch.zeros_like(values[..., :1, :]), values[..., :-1, :]), dim=-2)


def _exclusive_prefix_attention(queries, keys, values):
    keys = keys * (.25 + keys.square().sum(dim=-1, keepdim=True)).rsqrt()
    queries = queries * (.25 + queries.square().sum(dim=-1, keepdim=True)).rsqrt()
    pair_count, key_width = keys.shape[-2:]
    value_width = values.shape[-1]
    key_value = (keys.unsqueeze(-1) * values.unsqueeze(-2)).flatten(-2)
    payload = torch.cat((key_value, keys, values), dim=-1)
    prefix = torch.cat((torch.zeros_like(payload[..., :1, :]), payload[..., :-1, :].cumsum(dim=-2)), dim=-2)
    cross, key_total, value_total = prefix.split((key_width * value_width, key_width, value_width), dim=-1)
    moment = cross.unflatten(-1, (key_width, value_width))
    count = torch.arange(pair_count, device=keys.device, dtype=keys.dtype)
    normalization = count[..., None] + .8 * (queries * key_total).sum(dim=-1, keepdim=True)
    safe_normalization = torch.where(count[..., None] > 0, normalization, 1)
    numerator = value_total + .8 * (queries.unsqueeze(-2) @ moment).squeeze(-2)
    return numerator / safe_normalization


def ordered_remote_attention(query, key, value, *, order="prefix", neighbor_weight=.5):
    if order not in ("prefix", "neighbor", "prefix_neighbor") or not 0 <= neighbor_weight <= 1:
        raise ValueError("use a supported order and a neighbor blend weight in [0,1]")
    if (query.ndim < 3 or query.shape[-3] != 2 or not query.shape[-2] or not query.shape[-1]
            or query.shape != key.shape or query.shape[:-1] != value.shape[:-1] or not value.shape[-1]):
        raise ValueError("expected two heads with matching batches and paired positions")
    oriented_values = _reverse_later_head(value)
    if order == "neighbor" or (order == "prefix_neighbor" and neighbor_weight == 1):
        context = _earlier_neighbor(oriented_values)
    else:
        context = _exclusive_prefix_attention(_reverse_later_head(query), _reverse_later_head(key), oriented_values)
        if order == "prefix_neighbor" and neighbor_weight:
            context = torch.lerp(context, _earlier_neighbor(oriented_values), neighbor_weight)
    return _reverse_later_head(context)


class CoherentOrderedPhaseWindowTransport(CoherentHybridPhaseWindowTransport):
    def __init__(self, *, order="prefix", neighbor_weight=.5, **kwargs):
        super().__init__(**kwargs)
        if self.heads != 2:
            raise ValueError("ordered phase transport requires one earlier and one later head")
        if order not in ("prefix", "neighbor", "prefix_neighbor") or not 0 <= neighbor_weight <= 1:
            raise ValueError("use a supported order and a neighbor blend weight in [0,1]")
        self.order, self.neighbor_weight = order, neighbor_weight

    def _parameters_at(self, signature):
        magnitude_sq = signature.square().sum(dim=-1, keepdim=True)
        routing = torch.cat((magnitude_sq, two_harmonics(signature)), dim=-1)
        local = torch.cat((signature, routing), dim=-1)
        values = signature if self.value_kind != "axis" else _complex_product(signature, signature)
        query_key = self._project(routing, self.query_key).tanh().unflatten(-1, (2, self.heads, self.width))
        query, key = (part.transpose(-3, -2) for part in query_key.unbind(-3))
        value = self._project(torch.cat((values, routing), dim=-1), self.value).tanh()
        value = value.unflatten(-1, (self.heads, self.width)).transpose(-3, -2)
        context = ordered_remote_attention(query, key, value, order=self.order, neighbor_weight=self.neighbor_weight)
        context = context.transpose(-3, -2).flatten(-2)
        if self.value_kind == "local":
            context = context * 0
        return self._project(local, self.local) + 2 * self._project(context, self.remote)
