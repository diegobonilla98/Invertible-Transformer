import math

import torch


ORDER = 6
TAU = 0.27
INNER_RADIUS = 1.75
OUTER_RADIUS = 2.4
COMPANION_BOUND = 2.5
TRUE_CENTER = (0.62 * math.cos(0.36), 0.62 * math.sin(0.36))


def donor_phase(donor):
    return math.pi * (1 + torch.erf(donor / math.sqrt(2)))


def radial_taper(power):
    t = ((power - INNER_RADIUS**2) / (OUTER_RADIUS**2 - INNER_RADIUS**2)).clamp(0, 1)
    return (1 - t).pow(3) * (1 + 3 * t + 6 * t.square())


def polar_factor(state):
    donor, real, imaginary = state.unbind(dim=-1)
    z = torch.complex(real, imaginary)
    power = real.square() + imaginary.square()
    softened = z * (TAU**2 + power).rsqrt()
    context = donor_phase(donor)
    phase = torch.complex(context.cos(), -context.sin())
    return z, softened.pow(ORDER) * radial_taper(power) * phase


def apply_teacher(state, center=TRUE_CENTER, direction=1):
    z, basis = polar_factor(state)
    c = torch.as_tensor(center, dtype=state.dtype, device=state.device)
    offset = direction * torch.complex(c[0], -c[1]) * basis
    phase = (-2 / ORDER) * torch.atan2(offset.imag, 1 + offset.real)
    mapped = z * torch.complex(phase.cos(), phase.sin())
    power = offset.real.square() + offset.imag.square()
    determinant = torch.log1p(-power) - torch.log1p(2 * offset.real + power)
    return torch.stack((state[..., 0], mapped.real, mapped.imag), dim=-1), determinant


def conditional_log_ratio(state, center=TRUE_CENTER):
    _, basis = polar_factor(state)
    c = torch.as_tensor(center, dtype=state.dtype, device=state.device)
    offset = torch.complex(c[0], -c[1]) * basis
    power = offset.real.square() + offset.imag.square()
    return torch.log1p(-power) - torch.log1p(-2 * offset.real + power)
