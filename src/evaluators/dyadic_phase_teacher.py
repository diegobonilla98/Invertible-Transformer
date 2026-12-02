import math

import numpy as np
import torch


class DyadicPhaseTeacher:
    def __init__(self, axis=0.65, strength=0.78, energies=(0.55, 1.65), twist=0.45, radial_shape=2):
        if not math.isfinite(axis) or not math.isfinite(twist) or not 0 <= strength < 1:
            raise ValueError("use finite angular controls and amplitude strictly below one")
        if len(energies) != 2 or not 0 < energies[0] < energies[1] < math.inf:
            raise ValueError("use two positive increasing radial means")
        if radial_shape not in (1, 2):
            raise ValueError("use shape one or two for squared radii")
        self.axis, self.strength, self.energies, self.twist = axis, strength, tuple(energies), twist
        self.radial_shape = radial_shape

    @staticmethod
    def supports(length):
        if length < 2 or length & (length - 1):
            raise ValueError("the independent oracle uses powers of two")
        return tuple(2**j for j in range(1, length.bit_length()))

    def _base(self, count, length, seed):
        self.supports(length)
        rng = np.random.default_rng(seed)
        mode = rng.integers(0, 2, count)
        power = rng.gamma(self.radial_shape, np.asarray(self.energies)[mode, None] / self.radial_shape,
                          size=(count, length))
        theta = rng.uniform(-np.pi, np.pi, size=(count, length))
        return power, theta

    def _parameters(self, power):
        length = power.shape[-1]
        energy = power / (1 + power)
        global_energy = energy.mean(axis=-1, keepdims=True)
        centers = []
        guards = []
        reciprocal_power = 1 / power
        for size in self.supports(length):
            shape = (*power.shape[:-1], length // size, 2, size // 2)
            energy_halves = energy.reshape(shape).mean(axis=-1)
            average = power.reshape(shape).mean(axis=(-2, -1))
            reciprocal = reciprocal_power.reshape(shape).mean(axis=(-2, -1))
            contrast = energy_halves[..., 0] - energy_halves[..., 1]
            local = energy_halves.mean(axis=-1)
            center, guard = self._amplitude(average, reciprocal, local, contrast, global_energy)
            centers.append(center)
            guards.append(guard)
        average = power.mean(axis=-1, keepdims=True)
        reciprocal = reciprocal_power.mean(axis=-1, keepdims=True)
        contrast = energy[..., :length // 2].mean(axis=-1, keepdims=True) - energy[..., length // 2:].mean(axis=-1, keepdims=True)
        center, guard = self._amplitude(average, reciprocal, global_energy, contrast, global_energy)
        centers.append(center)
        guards.append(guard)
        return centers, guards

    def _amplitude(self, average, reciprocal, local, contrast, global_energy):
        guard = 4 / (reciprocal * (1 + average)**2)
        response = np.tanh(7 * (0.55 * global_energy + local - 0.64))
        outer = self.strength * response * np.exp(1j * (self.axis + self.twist * contrast))
        return outer * guard, guard

    def _coordinates(self, angles):
        length = angles.shape[-1]
        values = []
        for size in self.supports(length):
            groups = angles.reshape(*angles.shape[:-1], length // size, 2, size // 2).sum(axis=-1)
            values.append(groups[..., 0] - groups[..., 1])
        return [*values, angles.sum(axis=-1, keepdims=True)]

    def _translate(self, angles, centers, direction):
        length = angles.shape[-1]
        values = self._coordinates(angles)
        shifts = [-2 * np.angle(1 + direction * amplitude.conj() * np.exp(1j * phase))
                  for amplitude, phase in zip(centers, values)]
        moved = angles + shifts[-1] / length
        for size, shift in zip(self.supports(length), shifts[:-1]):
            weights = np.concatenate((np.ones(size // 2), -np.ones(size // 2))) / size
            moved += (shift[..., None] * weights).reshape(angles.shape)
        return moved

    @staticmethod
    def cartesian(power, angles):
        radius = np.sqrt(power)
        return np.stack((radius * np.cos(angles), radius * np.sin(angles)), axis=-1)

    @staticmethod
    def polar(states):
        x, y = np.moveaxis(states, -1, 0)
        return x*x + y*y, np.arctan2(y, x)

    def phase_factors(self, states):
        power, angles = self.polar(np.asarray(states, dtype=np.float64))
        center, guard = self._parameters(power)
        phase = self._coordinates(angles)
        expected = [-np.log1p(-abs(amplitude)**2) for amplitude in center]
        actual = [-gain - 2 * np.log(abs(1 - amplitude.conj() * np.exp(1j * theta)))
                  for gain, amplitude, theta in zip(expected, center, phase)]
        return actual, expected, center, guard

    def sample(self, count, length, seed, observed=True):
        power, angles = self._base(count, length, seed)
        if observed:
            center, _ = self._parameters(power)
            angles = self._translate(angles, center, 1)
        return torch.from_numpy(self.cartesian(power, angles)).float()

    def base_log_prob(self, x):
        squared = x.square().sum(dim=-1)
        length = x.shape[-2]
        means = x.new_tensor(self.energies)
        rate = self.radial_shape / means
        point_normalization = self.radial_shape * rate.log() - math.log(math.pi) - math.lgamma(self.radial_shape)
        power_term = squared.log().sum(dim=-1) if self.radial_shape == 2 else squared.new_zeros(squared.shape[:-1])
        component = length * point_normalization - rate * squared.sum(dim=-1, keepdims=True)
        return power_term + torch.logsumexp(component, dim=-1) - math.log(2)
