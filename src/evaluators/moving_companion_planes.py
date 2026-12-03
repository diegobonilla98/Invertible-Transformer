import torch

from src.evaluators.mixed_harmonic_teacher import TAU, apply_angular_map, radial_taper


AXES = ((0, 1), (1, 2), (2, 3), (0, 3), (1, 3), (0, 2))
STATIC_ANGLES = (0.23, -0.33, 0.18, 0.20, 0.26)
TILT = 0.88
TILT_SCALE = 1.6
MAGNITUDE = 0.68
CENTER_AXIS = 0.43
CENTER_SWEEP = 0.64
CENTER_SCALE = 0.85


def givens(rows, angles, inverse=False):
    parts = list(rows.unbind(-1))
    rotation = tuple(zip(AXES, angles.unbind(dim=-1), strict=True))
    if inverse:
        rotation = tuple((axes, -angle) for axes, angle in reversed(rotation))
    for (first, second), angle in rotation:
        sine, cosine = angle.sin(), angle.cos()
        a, b = parts[first], parts[second]
        parts[first] = cosine * a + sine * b
        parts[second] = cosine * b - sine * a
    return torch.stack(parts, dim=-1)


def teacher_angles(donor):
    constants = donor.new_tensor(STATIC_ANGLES).expand(donor.shape + (5,))
    dynamic = (TILT * torch.tanh(TILT_SCALE * donor)).unsqueeze(-1)
    return torch.cat((constants, dynamic), dim=-1)


def teacher_center(donor):
    phase = CENTER_AXIS + CENTER_SWEEP * torch.tanh(CENTER_SCALE * donor)
    return MAGNITUDE * torch.complex(phase.cos(), phase.sin())


def conjugate(state, center, angles, inverse=False):
    donor = state[..., :1]
    canonical = torch.cat((donor, givens(state[..., 1:], angles)), dim=-1)
    moved, determinant = apply_angular_map(canonical, center, "mixed", inverse)
    observed = givens(moved[..., 1:], angles, inverse=True)
    return torch.cat((donor, observed), dim=-1), determinant


def apply_teacher(state, inverse=False):
    context = state[..., 0]
    return conjugate(state, teacher_center(context)[..., None], teacher_angles(context), inverse)


def teacher_log_ratio(state):
    donor = state[..., 0]
    canonical = givens(state[..., 1:], teacher_angles(donor)).unflatten(-1, (2, 2))
    power = canonical.square().sum(dim=-1)
    taper = radial_taper(power.sum(dim=-1))
    magnitude = MAGNITUDE * taper * (power / (TAU**2 + power)).prod(dim=-1)
    phase = 2 * torch.atan2(canonical[..., 1], canonical[..., 0]).sum(dim=-1)
    axis = CENTER_AXIS + CENTER_SWEEP * torch.tanh(CENTER_SCALE * donor)
    return torch.log1p(-magnitude.square()) - torch.log1p(magnitude.square() - 2 * magnitude * (phase - axis).cos())


def angle_frame(angles):
    identity = torch.eye(4, dtype=angles.dtype, device=angles.device)
    return givens(identity.expand(angles.shape[:-1] + (4, 4)), angles.unsqueeze(-2))
