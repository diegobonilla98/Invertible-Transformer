from functools import lru_cache

import torch


@lru_cache(maxsize=256)
def tile_schedule(length, radix, device):
    stride = 1
    schedules = []
    while stride < length:
        width = min(radix, (length + stride - 1) // stride)
        starts = torch.arange(0, length, stride * radix, device=device)
        offsets = torch.arange(stride, device=device)
        first = (starts[:, None] + offsets).flatten()
        first = first[first < length]
        indices = first[:, None] + stride * torch.arange(width, device=device)
        valid = indices < length
        indices = indices.clamp_max(length - 1)
        sorted_tiles = torch.where(valid, indices, length).flatten().argsort()[:length]
        schedules.append((indices, valid, sorted_tiles))
        stride *= radix
    return schedules


def hyperbolic_stretch(x, gain):
    magnitude = x.abs().clamp_min(4)
    exponential = (-2 * magnitude).exp()
    leading = gain.exp() * (1 - exponential)
    correction = ((leading + (leading.square() + 4 * exponential).sqrt()) / 2).log()
    tail = x + x.sign() * correction
    middle = torch.asinh(gain.exp() * torch.sinh(x.clamp(-4, 4)))
    result = torch.where(x.abs() <= 4, middle, tail)
    log_slope = gain - 0.5 * torch.log1p(torch.expm1(2 * gain) * x.tanh().square())
    return result, log_slope
