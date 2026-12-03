import math

import torch

from src.candidates.attention_kernel import bounded_attention, two_harmonics
from src.candidates.triangular_banded_pair import TriangularBandedPairTransport


def remove_pair_mean(values):
    return values - values.mean(dim=-2, keepdim=True)


def walsh_signs(length):
    indices = torch.arange(length)
    parity = indices[:, None].bitwise_and(indices[None, :])
    folded = torch.zeros_like(parity)
    for bit in range((length - 1).bit_length()):
        folded = folded.bitwise_xor(parity.bitwise_right_shift(bit).bitwise_and(1))
    return 1 - 2 * folded


def walsh_matrix(length):
    width = 1 << (length - 1).bit_length()
    return walsh_signs(length).double() / math.sqrt(width)


def padded_walsh(values):
    length = values.shape[-2]
    width = 1 << (length - 1).bit_length()
    tail = values.new_zeros((*values.shape[:-2], width - length, values.shape[-1]))
    result = torch.cat((values, tail), dim=-2) if width != length else values
    half_length = 1
    while half_length < width:
        blocks = result.unflatten(-2, (width // (2 * half_length), 2, half_length))
        low, high = blocks.unbind(dim=-3)
        result = torch.stack((low + high, low - high), dim=-3).flatten(-4, -2)
        half_length *= 2
    return result[..., :length, :] / math.sqrt(width)


def factored_contrast(query, key, centered_value):
    count, width = query.shape[-2:]
    return (query @ (key.mT @ (centered_value / count))) / width


def carrier_contrast(query, key, centered_value, coupling, carrier=None):
    if coupling:
        schedule = torch.cat((centered_value, key * centered_value), dim=-1)
    else:
        schedule = centered_value
    mixed = padded_walsh(schedule) if carrier is None else carrier.to(schedule) @ schedule
    guarded = 2 * (mixed / 2).tanh()
    if not coupling:
        return guarded
    uniform, directed = guarded.chunk(2, dim=-1)
    return uniform + coupling * query * directed


def carry_context(query, key, value, mode, carrier=None, modulation=0.5):
    common = value.mean(dim=-2, keepdim=True)
    contrast_input = value - common
    if mode == "factor_balanced":
        contrast = factored_contrast(query, key, contrast_input)
        return common + 2 * remove_pair_mean(contrast)
    if mode == "carrier_hybrid":
        common = bounded_attention(query, key, value, "linear")
    contrast = carrier_contrast(query, key, contrast_input, 0.0 if mode == "carrier_static" else modulation, carrier)
    return common + remove_pair_mean(contrast)


class CarrierTriangularBandedTransport(TriangularBandedPairTransport):
    def __init__(self, features, mode, dense_limit=64, modulation=0.5, **kwargs):
        super().__init__(features, **kwargs)
        if mode not in {"factor_balanced", "carrier_static", "carrier_adaptive", "carrier_hybrid"}:
            raise ValueError(f"unknown contextual mode {mode}")
        if not isinstance(dense_limit, int) or dense_limit < 0:
            raise ValueError("the dense carrier limit must be a nonnegative integer")
        if not 0 <= modulation < 1:
            raise ValueError("the carrier modulation must be in [0, 1)")
        self.mode = mode
        self.dense_limit = dense_limit
        self.modulation = modulation
        matrix = walsh_signs(dense_limit).double() if dense_limit else torch.empty(0)
        self.register_buffer("carrier_signs", matrix, persistent=False)

    def _carrier_matrix(self, count):
        if count <= self.dense_limit:
            width = 1 << (count - 1).bit_length()
            return self.carrier_signs[:count, :count] / math.sqrt(width)
        return None

    def _context(self, query, key, value):
        carrier = None if self.mode == "factor_balanced" else self._carrier_matrix(query.shape[-2])
        return carry_context(query, key, value, self.mode, carrier, self.modulation)

    def _tables(self, frame, guard):
        layer = self.flow
        shaped = torch.cat((guard[..., None] * frame.flatten(-2), guard[..., None]), dim=-1)
        signature = shaped.transpose(-3, -2).flatten(-2)
        if layer.positional:
            signature = torch.cat((signature, two_harmonics(signature)), dim=-1)
        projected = layer._bounded_linear(signature, layer.projection).tanh().unflatten(-1, (3, layer.heads, layer.width))
        query, key, value = (part.transpose(-3, -2) for part in projected.unbind(-3))
        if layer.mean_query:
            query = query.mean(dim=-2, keepdim=True).expand_as(query)
        context = self._context(query, key, value).transpose(-3, -2).flatten(-2)
        offsets = layer._bounded_linear(context, layer.readout).unflatten(-1, (layer.bands, 3, layer.bins - 1))
        return offsets.transpose(-4, -3) + layer.base_table.to(offsets).unsqueeze(-3)
