import math

import torch

from src.evaluators.phase_teacher import _stable_coordinates


def _bump(distance, cutoff):
    offset = distance / cutoff - 1
    interior = (offset > 0) & (offset < 1)
    safe = torch.where(interior, offset, 0.5)
    rising = (-1 / safe).exp()
    falling = (-1 / (1 - safe)).exp()
    return torch.where(interior, rising / (rising + falling), (offset >= 1).to(offset))


def _select(values, order):
    return torch.take_along_dim(values, order[..., None], dim=-2)


def sorted_teacher_routing(x, cutoff_fraction=0.25):
    if x.ndim < 2 or x.shape[-2] < 1 or x.shape[-1] < 2 or x.shape[-1] % 2:
        raise ValueError("the sorted teacher requires a nonempty sequence and positive even feature dimension")
    if not math.isfinite(cutoff_fraction) or cutoff_fraction <= 0:
        raise ValueError("cutoff_fraction must be finite and positive")
    _, _, key, _ = _stable_coordinates(x[..., :2])
    cutoff = cutoff_fraction / x.shape[-2]
    distance = (key[..., :, None] - key[..., None, :]).abs()
    diagonal = torch.eye(x.shape[-2], dtype=torch.bool, device=x.device)
    isolated = torch.where(diagonal, 1, _bump(distance, cutoff)).prod(dim=-1)
    order = key.argsort(dim=-1, stable=True)
    isolation = torch.take_along_dim(isolated, order, dim=-1)
    paired = 2 * (x.shape[-2] // 2)
    gate = isolation[..., :paired:2] * isolation[..., 1:paired:2]
    return order, gate


def _transform(inputs, sign, strength, cutoff_fraction, partner_feature_shift):
    if not 0 < strength < 2:
        raise ValueError("strength must be strictly between zero and two")
    dtype = inputs.dtype
    x = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
    order, gate = sorted_teacher_routing(x, cutoff_fraction)
    tokens = x.shape[-2]
    pairs = tokens // 2
    if pairs == 0:
        return inputs, x.new_zeros(x.shape[:-2])
    sorted_x = _select(x, order)
    active = sorted_x[..., :2 * pairs:2, :].unflatten(-1, (-1, 2))
    source = sorted_x[..., 1:2 * pairs:2, :].unflatten(-1, (-1, 2))
    conditioning = source.roll(shifts=partner_feature_shift, dims=-2) if partner_feature_shift else source
    normalized_source, _, _, _ = _stable_coordinates(conditioning)
    _, rational_active, radial_fraction, unit_fraction = _stable_coordinates(active)
    coefficient = torch.view_as_complex(normalized_source.contiguous()) * (sign * strength * gate[..., None])
    rational = torch.view_as_complex(rational_active.contiguous())
    z = torch.view_as_complex(active.contiguous())
    denominator = 1 + coefficient.conj() * rational
    output = (z + coefficient * radial_fraction) / denominator
    logdet = torch.log1p(-coefficient.abs().square() * radial_fraction * unit_fraction)
    logdet = logdet - 2 * denominator.abs().log()
    grouped = torch.stack((torch.view_as_real(output).flatten(-2), source.flatten(-2)), dim=-2)
    sorted_y = torch.cat((grouped.flatten(-3, -2), sorted_x[..., 2 * pairs:, :]), dim=-2)
    y = _select(sorted_y, order.argsort(dim=-1))
    return y.to(dtype), logdet.sum(dim=(-2, -1))


def sorted_teacher_forward(x, strength=1.65, cutoff_fraction=0.25, partner_feature_shift=0):
    return _transform(x, 1, strength, cutoff_fraction, partner_feature_shift)


def sorted_teacher_inverse(y, strength=1.65, cutoff_fraction=0.25, partner_feature_shift=0):
    return _transform(y, -1, strength, cutoff_fraction, partner_feature_shift)
