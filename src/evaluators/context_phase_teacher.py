import math

import torch

from src.evaluators.phase_teacher import _stable_coordinates


def _validate(x, strength, temperature):
    if x.ndim < 2 or x.shape[-2] < 2 or x.shape[-1] < 2 or x.shape[-1] % 2:
        raise ValueError("the context phase teacher requires at least two tokens and positive even features")
    if not 0 < strength < 2:
        raise ValueError("strength must be strictly between zero and two")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")


def _gains(active_radius, source_radius, strength, temperature):
    edges = active_radius.shape[-2]
    if edges == 1:
        return torch.zeros_like(active_radius)
    query = torch.tanh(4.2 * (active_radius[..., 0] - 0.53))
    key = torch.tanh(4.2 * (source_radius[..., 0] - 0.53))
    values = torch.tanh(4.0 * (active_radius.roll(shifts=1, dims=-1) - 0.55))
    logits = temperature * query.unsqueeze(-1) * key.unsqueeze(-2)
    self_edge = torch.eye(edges, dtype=torch.bool, device=active_radius.device)
    weights = logits.masked_fill(self_edge, -torch.inf).softmax(dim=-1)
    attended = weights @ values
    return strength * torch.tanh(2.6 * attended)


def _inputs(x):
    split = (x.shape[-2] + 1) // 2
    active = x[..., split:, :].unflatten(-1, (-1, 2))
    frozen = x[..., :split, :]
    source = frozen[..., :active.shape[-3], :].unflatten(-1, (-1, 2)).roll(shifts=1, dims=-2)
    return frozen, source, active


def context_phase_gains(x, strength=1.85, temperature=2.4):
    _validate(x, strength, temperature)
    values = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
    _, source, active = _inputs(values)
    _, _, active_radius, _ = _stable_coordinates(active)
    _, _, source_radius, _ = _stable_coordinates(source)
    return _gains(active_radius, source_radius, strength, temperature)


def _transform(inputs, sign, strength, temperature):
    _validate(inputs, strength, temperature)
    dtype = inputs.dtype
    x = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
    frozen, source, active = _inputs(x)
    normalized_source, _, source_radius, _ = _stable_coordinates(source)
    _, rational_active, active_radius, active_unit = _stable_coordinates(active)
    coefficients = sign * _gains(active_radius, source_radius, strength, temperature)
    parameter = coefficients * torch.view_as_complex(normalized_source.contiguous())
    rational = torch.view_as_complex(rational_active.contiguous())
    z = torch.view_as_complex(active.contiguous())
    offset = parameter.conj() * rational
    mapped = (z + parameter * active_radius) / (1 + offset)
    logdet = torch.log1p(-parameter.abs().square() * active_radius * active_unit)
    logdet = logdet - torch.log1p(2 * offset.real + offset.abs().square())
    output = torch.cat((frozen, torch.view_as_real(mapped).flatten(-2)), dim=-2)
    return output.to(dtype), logdet.sum(dim=(-2, -1))


def context_phase_forward(x, strength=1.85, temperature=2.4):
    return _transform(x, 1, strength, temperature)


def context_phase_inverse(y, strength=1.85, temperature=2.4):
    return _transform(y, -1, strength, temperature)
