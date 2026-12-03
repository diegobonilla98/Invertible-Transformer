import math

import numpy as np
import torch
from torch import nn

from src.candidates.overlap_cycle_phase import _complex_conjugate, _complex_product
from src.candidates.pair_metric_cycle_phase import PairMetricCyclePhase
from src.candidates.recoverable_metric_shear import RadialTaggedFactorReadout, RecoverableMetricShear


class PlateauTaggedReadout(RadialTaggedFactorReadout):
    def _plateau(self, code, center):
        scale = (3 * ((code - center.to(code)).abs() / self.tag_radius) - 1).clamp(0, 1)
        return 1 - scale.pow(3) * (10 + scale * (-15 + 6 * scale))

    def factors(self, energies):
        plus = energies[..., :1]
        donor = self._plateau(plus, self.donor_tags)
        receiver = self._plateau(plus, self.receiver_tags)
        key_code, value_code = self.key_code.to(plus), self.value_code.to(plus)
        payload = (self.payload_scale * (energies[..., 1:] - 0.5)).tanh()
        return receiver @ key_code, donor @ key_code, (donor @ value_code) * payload, receiver @ value_code


class ReceiverProbabilityTransport(nn.Module):
    def __init__(self, width=4, preload=0.82, shear_strength=0.85, metric_gain=24.0):
        super().__init__()
        if not 0 < preload < 1:
            raise ValueError("preload must lie strictly between zero and one")
        self.floor = 0.15
        self.damping = 0.1
        self.envelope_damping = 0.10
        self.preload = preload
        self.shear = RecoverableMetricShear(
            PlateauTaggedReadout(width), center=shear_strength, floor=self.floor, damping=self.damping,
            metric_gain=metric_gain, envelope_damping=self.envelope_damping,
        )

    def _preload(self, x, direction):
        edges = x.unflatten(-2, (-1, 2))
        soft, _, mass = PairMetricCyclePhase._weight_state(self, edges)
        plus, minus = soft.unbind(dim=-2)
        phase = _complex_product(_complex_product(plus, minus),
                                 _complex_product(plus, _complex_conjugate(minus)).roll(1, dims=-2))
        peak = edges.detach().abs().amax(dim=(-2, -1))
        support = torch.maximum(peak, peak.roll(1, dims=-1)).clamp_min(1)
        scale = support.unsqueeze(-1).unsqueeze(-1)
        squared = (edges / scale).square().sum(dim=(-2, -1)) + (edges.roll(1, dims=-3) / scale).square().sum(dim=(-2, -1))
        reciprocal = support.reciprocal()
        envelope = reciprocal * (reciprocal.square() + self.envelope_damping * squared).rsqrt()
        center = direction * (self.preload / math.sqrt(2)) * (mass - math.log(self.damping)).sigmoid() * envelope
        offset_x, offset_y = (center.unsqueeze(-1) * phase).unbind(dim=-1)
        delta = -2 * torch.atan2(offset_y, 1 + offset_x)
        following = delta.roll(-1, dims=-1)
        angle = 0.25 * torch.stack((delta + following, delta - following), dim=-1)
        cosine = -2 * (0.5 * angle).sin().square()
        sine = angle.sin()
        left, right = edges.unbind(dim=-1)
        output = torch.stack((left + cosine * left - sine * right, right + sine * left + cosine * right), dim=-1)
        power = offset_x.square() + offset_y.square()
        logdet = (torch.log1p(-power) - torch.log1p(2 * offset_x + power)).sum(dim=-1)
        return output.flatten(-3, -2), logdet

    def forward(self, inputs):
        dtype = inputs.dtype
        values = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        if values.ndim < 2 or values.shape[-1] != 2 or values.shape[-2] < 4 or values.shape[-2] % 2 or not values.is_floating_point():
            raise ValueError("use an even number of at least four two-coordinate complex planes")
        state, ld = self._preload(values, 1)
        return self.shear(state)[0].to(dtype), ld

    def inverse(self, outputs):
        dtype = outputs.dtype
        values = outputs.float() if dtype in (torch.float16, torch.bfloat16) else outputs
        state, _ = self.shear.inverse(values)
        latent, ld = self._preload(state, -1)
        return latent.to(dtype), ld


def quotient_angles(theta):
    pair_sum = theta.sum(axis=-1)
    prior_difference = np.roll(theta[..., 0] - theta[..., 1], 1, axis=-1)
    return pair_sum + prior_difference, pair_sum - prior_difference


def circle_increment(angles, center):
    return -2 * np.angle(1 + center * np.exp(1j * angles))


def poisson_log(angles, center, phase=0):
    return np.log1p(-center**2) - np.log1p(center**2 - 2 * center * np.cos(angles - phase))


def fixed_k_shift(quotient_move):
    next_move = np.roll(quotient_move, -1, axis=-1)
    return 0.25 * np.stack((quotient_move + next_move, quotient_move - next_move), axis=-1)


class ReceiverLikelihoodTeacher:
    def __init__(self, width=4, payload_radius=0.6):
        self.transport = ReceiverProbabilityTransport(width=width).double()
        self.width = width
        self.count = width**2
        self.groups = 3 * self.count + 17
        self.donor = np.arange(self.count)
        self.receiver = self.count + 8 + 2 * np.arange(self.count)
        self.base_energy = np.full((self.groups, 2), 0.5)
        self.base_energy[:, 0] = 0.25
        controller = self.transport.shear.controller
        self.base_energy[self.donor, 0] = controller.donor_tags.numpy()
        self.base_energy[self.receiver, 0] = controller.receiver_tags.numpy()
        self.radius = payload_radius
        self.halfwidth = controller.tag_radius * 0.15
        self.payload_scale = controller.payload_scale
        if not 0 < self.radius < math.tanh(self.payload_scale / 2):
            raise ValueError("the payload ball must map strictly inside the compact energy domain")
        self.nuisance = np.ones_like(self.base_energy, dtype=bool)
        self.nuisance[self.donor, 1] = False
        weight_correlation = controller.correlation / 1.25
        blocks = (np.ones((width, width)) + weight_correlation * np.eye(width)) / (self.groups + weight_correlation * width)
        self.messages = np.kron(blocks, np.eye(width))
        self.log_ball_volume = self.count / 2 * math.log(math.pi) + self.count * math.log(self.radius) - math.lgamma(self.count / 2 + 1)

    def sample_radii(self, examples, rng):
        payload = rng.normal(size=(examples, self.count))
        payload *= self.radius * rng.random(examples)[:, None]**(1 / self.count) / np.linalg.norm(payload, axis=-1, keepdims=True)
        energy = self.base_energy + rng.uniform(-self.halfwidth, self.halfwidth, size=(examples, *self.base_energy.shape))
        energy[:, self.donor, 1] = 0.5 + np.arctanh(payload) / self.payload_scale
        return np.sqrt(energy / (1 - energy)), payload

    def centers(self, radii):
        power = radii**2
        weight = (self.transport.floor**2 + 0.5 * power.sum(axis=-1))**-1
        mass = weight + np.roll(weight, 1, axis=-1)
        pair_soft = weight * radii.prod(axis=-1)
        softened = pair_soft * np.roll(pair_soft, 1, axis=-1)
        pair_power = power.sum(axis=-1)
        envelope = (1 + self.transport.envelope_damping * (pair_power + np.roll(pair_power, 1, axis=-1)))**-0.5
        guard = mass * softened * envelope / (math.sqrt(2) * (mass + self.transport.damping))
        ratio = np.log(weight)
        base = 0.5 * (ratio - np.roll(ratio, 1, axis=-1))
        return self.transport.preload * guard, self.transport.shear.center * guard, base

    def coefficients(self, radii):
        a, c, base = self.centers(radii)
        power = radii**2
        energy = power / (1 + power)
        payload = np.tanh(self.payload_scale * (energy[..., self.donor, 1] - 0.5))
        shift = np.zeros_like(base)
        shift[..., self.receiver] = payload @ self.messages.T
        strength = self.transport.shear.metric_gain * (shift - np.roll(shift, 1, axis=-1))
        return a, c, np.tanh(base + strength)

    def sample_base(self, examples, rng):
        radii, payload = self.sample_radii(examples, rng)
        phase = rng.uniform(-math.pi, math.pi, size=radii.shape)
        z = (radii * np.exp(1j * phase)).reshape(examples, 2 * self.groups)
        return np.stack((z.real, z.imag), axis=-1), payload

    def direct(self, values, inverse=False):
        z = (values[..., 0] + 1j * values[..., 1]).reshape(*values.shape[:-2], self.groups, 2)
        radii, theta = abs(z), np.angle(z)
        a, c, kappa = self.coefficients(radii)
        first, second = quotient_angles(theta)
        offset = kappa * circle_increment(second, c)
        if inverse:
            first = first - offset
            angle = fixed_k_shift(circle_increment(first, -a) - offset)
            logdet = poisson_log(first, a).sum(axis=-1)
        else:
            angle = fixed_k_shift(circle_increment(first, a) + offset)
            logdet = poisson_log(first, -a).sum(axis=-1)
        output = (z * np.exp(1j * angle)).reshape(*values.shape[:-2], 2 * self.groups)
        return np.stack((output.real, output.imag), axis=-1), logdet

    def base_log_density(self, values):
        pp = values.reshape(*values.shape[:-2], self.groups, 2, 2)
        square = (pp**2).sum(axis=-1)
        energy = square / (1 + square)
        payload = np.tanh(self.payload_scale * (energy[..., self.donor, 1] - 0.5))
        in_ball = (payload**2).sum(axis=-1) <= self.radius**2
        in_box = (abs(energy - self.base_energy)[..., self.nuisance] <= self.halfwidth).all(axis=-1)
        volume = -2 * self.groups * math.log(math.pi) - self.log_ball_volume - self.nuisance.sum() * math.log(2 * self.halfwidth)
        logdet = -2 * np.log1p(square).sum(axis=(-2, -1))
        logdet += (math.log(self.payload_scale) + np.log1p(-payload**2)).sum(axis=-1)
        return np.where(in_ball & in_box, logdet + volume, -np.inf)

    def log_density(self, values):
        z = (values[..., 0] + 1j * values[..., 1]).reshape(*values.shape[:-2], self.groups, 2)
        a, c, kappa = self.coefficients(abs(z))
        alpha, beta = quotient_angles(np.angle(z))
        phase = poisson_log(alpha, a, kappa * circle_increment(beta, c)).sum(axis=-1)
        return self.base_log_density(values) + phase
