import math

import torch


TAU = 0.20
INNER_RADIUS = 2.60
OUTER_RADIUS = 3.40
MAGNITUDE = 0.70
AXIS = 0.43


def radial_taper(total_power):
    t = ((total_power - INNER_RADIUS**2) / (OUTER_RADIUS**2 - INNER_RADIUS**2)).clamp(0, 1)
    return (1 - t).pow(3) * (1 + 3 * t + 6 * t.square())


def teacher_center(donor):
    phase = AXIS + math.pi * (1 + torch.erf(donor / math.sqrt(2)))
    return MAGNITUDE * torch.complex(phase.cos(), phase.sin())


def receiver_planes(state):
    pair = state[..., 1:].unflatten(-1, (2, 2))
    plane = torch.complex(pair[..., 0], pair[..., 1])
    power = pair.square().sum(dim=-1)
    return plane, power


def angular_features(state, family):
    return angular_basis(*receiver_planes(state), family)


def angular_basis(plane, power, family):
    softened = plane * (TAU**2 + power).rsqrt()
    phasors = softened.square()
    taper = radial_taper(power.sum(dim=-1, keepdim=True))
    if family == "separate":
        return taper * phasors
    if family == "mixed":
        return taper * phasors[..., :1] * phasors[..., 1:]
    if family == "opposing":
        return taper * phasors[..., :1] * phasors[..., 1:].conj()
    raise ValueError(f"unknown angular family {family}")


def apply_angular_map(state, center, family, inverse=False):
    plane, power = receiver_planes(state)
    if inverse:
        center = -center
    feature = angular_basis(plane, power, family)
    offset = center.conj() * feature
    step = -torch.atan2(offset.imag, 1 + offset.real)
    if family != "separate":
        step = 0.5 * step
    if family == "opposing":
        step = torch.cat((step, -step), dim=-1)
    rotation = torch.complex(step.cos(), step.sin())
    mapped = plane * rotation
    target = torch.cat((state[..., :1], torch.stack((mapped.real, mapped.imag), dim=-1).flatten(-2)), dim=-1)
    norm = offset.real.square() + offset.imag.square()
    logdet = torch.log1p(-norm) - torch.log1p(2 * offset.real + norm)
    return target, logdet.sum(dim=-1)


def apply_teacher(state, inverse=False):
    return apply_angular_map(state, teacher_center(state[..., :1]), "mixed", inverse)


def teacher_log_ratio(state):
    _, power = receiver_planes(state)
    taper = radial_taper(power.sum(dim=-1))
    magnitude = MAGNITUDE * taper * (power / (TAU**2 + power)).prod(dim=-1)
    phase = 2 * torch.atan2(state[..., 2], state[..., 1]) + 2 * torch.atan2(state[..., 4], state[..., 3])
    donor = state[..., 0]
    axis = AXIS + 2 * math.pi * torch.special.ndtr(donor)
    norm = magnitude.square()
    return torch.log1p(-norm) - torch.log1p(norm - 2 * magnitude * (phase - axis).cos())
