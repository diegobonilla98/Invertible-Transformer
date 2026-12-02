import torch


def _stable_coordinates(pair):
    scale = pair.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1)
    reduced = pair / scale
    squared = reduced.square().sum(dim=-1, keepdim=True)
    reciprocal = scale.reciprocal()
    denominator = squared + reciprocal.square()
    unit_norm = reduced * denominator.rsqrt()
    rational = reduced * (reciprocal / denominator)
    radius_fraction = squared / denominator
    unit_fraction = reciprocal.square() / denominator
    return unit_norm, rational, radius_fraction.squeeze(-1), unit_fraction.squeeze(-1)


def _phase_transform(inputs, sign, strength):
    if inputs.ndim < 2 or inputs.shape[-2] < 2 or inputs.shape[-1] < 2 or inputs.shape[-1] % 2:
        raise ValueError("the phase teacher requires at least two tokens and a positive even feature dimension")
    if not 0 < strength < 2:
        raise ValueError("strength must be strictly between zero and two")
    dtype = inputs.dtype
    if dtype in (torch.float16, torch.bfloat16):
        inputs = inputs.float()
    condition_count = (inputs.shape[-2] + 1) // 2
    active_count = inputs.shape[-2] - condition_count
    fixed = inputs[..., :condition_count, :]
    source = fixed[..., :active_count, :].unflatten(-1, (-1, 2)).roll(shifts=1, dims=-2)
    active = inputs[..., condition_count:, :].unflatten(-1, (-1, 2))
    normalized_source, _, _, _ = _stable_coordinates(source)
    _, rational_active, radial_fraction, unit_fraction = _stable_coordinates(active)
    c = sign * strength * torch.view_as_complex(normalized_source.contiguous())
    rational = torch.view_as_complex(rational_active.contiguous())
    z = torch.view_as_complex(active.contiguous())
    denominator = 1 + c.conj() * rational
    mapped = (z + c * radial_fraction) / denominator
    logdet = torch.log1p(-c.abs().square() * radial_fraction * unit_fraction) - 2 * denominator.abs().log()
    output = torch.cat((fixed, torch.view_as_real(mapped).flatten(-2)), dim=-2)
    return output.to(dtype), logdet.sum(dim=(-2, -1))


def phase_forward(x, strength=1.65):
    return _phase_transform(x, 1, strength)


def phase_inverse(y, strength=1.65):
    return _phase_transform(y, -1, strength)
