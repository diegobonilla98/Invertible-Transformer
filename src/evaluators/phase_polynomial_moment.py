import math

import torch


def cubic_phase_features(phase, planes):
    indices = torch.combinations(torch.arange(phase.shape[-1], device=phase.device),
                                 r=3, with_replacement=True)
    first, middle, last = indices.unbind(dim=-1)
    multiplicity = torch.where(first == last, 1, torch.where((first == middle) | (middle == last), 3, 6))
    scale = multiplicity.to(phase).sqrt() / (planes ** 1.5)
    return scale * phase[..., first] * phase[..., middle] * phase[..., last]


def compressed_cubic_moment(features, radii):
    row_sums = (features * features.sum(dim=-2, keepdim=True)).sum(dim=-1)
    mixed = features.mT @ radii
    states = radii.mT @ (radii * row_sums[..., None]) - mixed.mT @ mixed
    result = states.mean(dim=0)
    return 0.5 * (result + result.mT)


def periodic_gaussian_coefficients(like, radius, width, modes):
    period = 2 * radius
    frequencies = torch.arange(modes + 1, device=like.device, dtype=like.dtype) * (2 * math.pi / period)
    dc = math.sqrt(2 * math.pi) * width / period
    amplitudes = dc * (-0.5 * (width * frequencies).square()).exp()
    amplitudes[1:] *= 2
    return frequencies, amplitudes


def factored_contrast(features, radii, direction, frequencies, amplitudes):
    tokens = radii.shape[-2]
    if tokens < 2:
        raise ValueError("the pair contrast needs at least two tokens")
    projection = (radii @ direction)[..., None] * frequencies
    cosine = features.mT @ projection.cos()
    sine = features.mT @ projection.sin()
    total = ((cosine.square() + sine.square()) * amplitudes).sum(dim=(-2, -1))
    diagonal = features.square().sum(dim=(-2, -1)) * amplitudes.sum()
    return ((total - diagonal) / (tokens * (tokens - 1))).mean()
