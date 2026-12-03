import math

import torch
from scipy.special import exp1


MEAN_SHAPE = float(1 - math.e * exp1(1))
BETA_CAP = 1.35
AMPLITUDE_CAP = 0.86
TARGET_BETA = -1.24
TARGET_AMPLITUDE = 0.76
DONOR_SOFTENING = 0.43


def energies(state):
    return 0.5 * state.unflatten(-1, (2, 2)).square().sum(dim=-1)


def radial_scale(energy, beta):
    return 1 - MEAN_SHAPE * beta + beta / (1 + energy)


def radial_slope(energy, beta):
    return 1 - MEAN_SHAPE * beta + beta / (1 + energy).square()


def inverse_energy(output, beta):
    alpha = 1 - MEAN_SHAPE * beta
    b = alpha + beta - output
    root = (b.square() + 4 * alpha * output).sqrt()
    left = b >= 0
    safe = torch.where(left, b + root, 1)
    return torch.where(left, 2 * output / safe, (root - b) / (2 * alpha))


def angular_center(donor, donor_energy, descriptor, amplitude, phase, signed):
    uniform = -torch.expm1(-descriptor)
    z_angle = 4 * math.pi * uniform + phase
    oscillation = torch.complex(z_angle.cos(), z_angle.sin())
    donor_denominator = DONOR_SOFTENING**2 + 2 * donor_energy
    if signed:
        donor_factor = torch.complex(*donor.unbind(-1)) * donor_denominator.rsqrt()
    else:
        donor_factor = 2 * donor_energy / donor_denominator
    strength = -amplitude * (math.pi * uniform).sin().square()
    return oscillation * (strength * donor_factor)


def angular_offset(state, angular_energy, descriptor, donor_energy, amplitude, phase, signed):
    receiver = torch.complex(state[..., 2], state[..., 3])
    radius = (2 * torch.where(angular_energy > 0, angular_energy, 1)).sqrt()
    unit = receiver / radius
    center = angular_center(state[..., :2], donor_energy, descriptor, amplitude, phase, signed)
    return receiver, center.conj() * unit.square().square()


def transport(state, beta=TARGET_BETA, amplitude=TARGET_AMPLITUDE, *, angle_beta=None, phase=0., signed=True,
              inverse=False):
    donor_energy, current_energy = energies(state).unbind(dim=-1)
    energy = inverse_energy(current_energy, beta) if inverse else current_energy
    scale = radial_scale(energy, beta)
    observed_energy = current_energy if inverse else energy * scale
    descriptor = energy if angle_beta is None else inverse_energy(observed_energy, angle_beta)
    receiver, offset = angular_offset(state, current_energy, descriptor, donor_energy, amplitude, phase, signed)
    if inverse:
        offset = -offset
    step = -0.5 * torch.atan2(offset.imag, 1 + offset.real)
    factor = scale.rsqrt() if inverse else scale.sqrt()
    mapped = factor * receiver * torch.complex(step.cos(), step.sin())
    offset_power = offset.real.square() + offset.imag.square()
    angular_logdet = torch.log1p(-offset_power) - torch.log1p(2 * offset.real + offset_power)
    radial_logdet = radial_slope(energy, beta).log()
    logdet = angular_logdet - radial_logdet if inverse else angular_logdet + radial_logdet
    return torch.cat((state[..., :2], torch.stack((mapped.real, mapped.imag), dim=-1)), dim=-1), logdet


def log_ratio(state, beta, amplitude, *, angle_beta=None, phase=0., signed=True):
    donor_energy, observed_energy = energies(state).unbind(dim=-1)
    source_energy = inverse_energy(observed_energy, beta)
    descriptor = source_energy if angle_beta is None else inverse_energy(observed_energy, angle_beta)
    _, offset = angular_offset(state, observed_energy, descriptor, donor_energy, amplitude, phase, signed)
    offset_power = offset.real.square() + offset.imag.square()
    radial = observed_energy - source_energy - radial_slope(source_energy, beta).log()
    angular = torch.log1p(-offset_power) - torch.log1p(offset_power - 2 * offset.real)
    return radial, angular


def teacher_reference(state):
    donor_energy, observed_energy = energies(state).unbind(-1)
    source_energy = inverse_energy(observed_energy, TARGET_BETA)
    uniform = -torch.expm1(-source_energy)
    delta = (4 * torch.atan2(state[..., 3], state[..., 2]) - 4 * math.pi * uniform
             - torch.atan2(state[..., 1], state[..., 0]) - math.pi)
    amplitude = (TARGET_AMPLITUDE * (math.pi * uniform).sin().square()
                 * (2 * donor_energy / (DONOR_SOFTENING**2 + 2 * donor_energy)).sqrt())
    radial = observed_energy - source_energy - radial_slope(source_energy, TARGET_BETA).log()
    angular = torch.log1p(-amplitude.square()) - torch.log1p(amplitude.square() - 2 * amplitude * delta.cos())
    return radial, angular
