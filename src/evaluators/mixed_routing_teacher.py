import math

import torch

from src.evaluators.phase_teacher import _stable_coordinates


def mixed_teacher_routing(x, weights, cutoff_fraction=0.25):
    if x.ndim < 2 or x.shape[-2] < 1 or x.shape[-1] < 2 or x.shape[-1] % 2:
        raise ValueError("the mixed routing teacher requires nonempty tokens and positive even features")
    if not math.isfinite(cutoff_fraction) or cutoff_fraction <= 0:
        raise ValueError("cutoff_fraction must be finite and positive")
    states = x.unflatten(-1, (-1, 2))
    _, _, powers, _ = _stable_coordinates(states)
    weights = torch.as_tensor(weights, dtype=x.dtype, device=x.device)
    if weights.shape != powers.shape[-1:] or not bool(torch.isfinite(weights).all()) or weights.norm() == 0:
        raise ValueError("the teacher key requires one finite coefficient per complex plane and positive norm")
    keys = powers @ (weights / weights.norm())
    cutoff = cutoff_fraction / x.shape[-2]
    distance = (keys[..., :, None] - keys[..., None, :]).abs()
    u = distance / cutoff - 1
    inside = (u > 0) & (u < 1)
    safe_u = torch.where(inside, u, 0.5)
    isolation = torch.where(inside, (1 / (1 - safe_u) - 1 / safe_u).sigmoid(), (u >= 1).to(x))
    diagonal = torch.eye(x.shape[-2], dtype=torch.bool, device=x.device)
    isolation = isolation.masked_fill(diagonal, 1)
    order = keys.argsort(dim=-1, stable=True)
    isolation = isolation.prod(dim=-1).gather(-1, order)
    paired = 2 * (x.shape[-2] // 2)
    gate = isolation[..., :paired:2] * isolation[..., 1:paired:2]
    return order, gate


def _complex(x):
    return torch.view_as_complex(x.contiguous())


def _transform(inputs, weights, sign, strength, cutoff_fraction):
    if not 0 < strength < 2:
        raise ValueError("strength must be strictly between zero and two")
    dtype = inputs.dtype
    x = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
    order, gate = mixed_teacher_routing(x, weights, cutoff_fraction)
    if x.shape[-2] == 1:
        return inputs, x.new_zeros(x.shape[:-2])
    encoded = _complex(x.unflatten(-1, (-1, 2)))
    ordered = torch.take_along_dim(encoded, order[..., None], dim=-2)
    paired = 2 * gate.shape[-1]
    z, w = ordered[..., :paired:2, :], ordered[..., 1:paired:2, :]
    v, _, _, _ = _stable_coordinates(torch.view_as_real(w))
    _, h, energy, unit = _stable_coordinates(torch.view_as_real(z))
    c = (sign * strength) * gate[..., None] * _complex(v)
    denominator = 1 + c.conj() * _complex(h)
    mapped = (z + c * energy) / denominator
    pair_output = torch.stack((mapped, w), dim=-2).flatten(-3, -2)
    combined = torch.cat((pair_output, ordered[..., paired:, :]), dim=-2)
    y = torch.take_along_dim(combined, order.argsort(dim=-1)[..., None], dim=-2)
    slope = torch.log1p(-c.abs().square() * energy * unit) - 2 * denominator.abs().log()
    return torch.view_as_real(y).flatten(-2).to(dtype), slope.sum(dim=(-2, -1))


def mixed_teacher_forward(x, weights, strength=1.65, cutoff_fraction=0.25):
    return _transform(x, weights, 1, strength, cutoff_fraction)


def mixed_teacher_inverse(y, weights, strength=1.65, cutoff_fraction=0.25):
    return _transform(y, weights, -1, strength, cutoff_fraction)
