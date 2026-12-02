import math

import torch
from torch.nn import functional as F


def two_harmonics(like):
    tokens = like.shape[-2]
    position = (2 * math.pi / tokens) * (torch.arange(tokens, dtype=like.dtype, device=like.device) + 0.5)
    modes = torch.stack((position.sin(), position.cos(), (2 * position).sin(), (2 * position).cos()), dim=-1)
    return modes.expand(*like.shape[:-2], tokens, 4)


def bounded_attention(query, key, value, kernel):
    if kernel == "softmax":
        return F.scaled_dot_product_attention(query, key, value)
    query = 1 + 0.5 * query
    key = 1 + 0.5 * key
    context = key.mT @ (value / query.shape[-2])
    normalization = query @ key.mean(dim=-2, keepdim=True).mT
    return (query @ context) / normalization


def signed_factor_attention(query, key, value, correlation=0.8, smoothing=0.5):
    if not 0 <= correlation < 1 or not 0 < smoothing < math.inf:
        raise ValueError("use correlation in [0, 1) and finite positive smoothing")
    query = query * (smoothing**2 + query.square().sum(dim=-1, keepdim=True)).rsqrt()
    key = key * (smoothing**2 + key.square().sum(dim=-1, keepdim=True)).rsqrt()
    moment = key.mT @ (value / key.shape[-2])
    numerator = value.mean(dim=-2, keepdim=True) + correlation * (query @ moment)
    denominator = 1 + correlation * (query @ key.mean(dim=-2, keepdim=True).mT)
    return numerator / denominator
