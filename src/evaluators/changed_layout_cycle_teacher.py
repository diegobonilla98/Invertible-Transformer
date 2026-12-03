import math

import numpy as np
import torch
from scipy.special import hyp2f1


LOG_RADIUS_CONTRAST = 0.55
PAIR_LOG_SCALE = 0.33
IDIOSYNCRATIC_LOG_SCALE = 0.11
WEIGHT_FLOOR = 0.24
WEIGHT_EXPONENT = 1.17


def _poisson_log(value, center):
    offset = center.conj() * value
    return torch.log1p(-center.abs().square()) - torch.log1p(offset.abs().square() - 2 * offset.real)


def _phase_increment(value, center):
    return -2 * torch.angle(1 + center.conj() * value)


def _characters(theta):
    plus, minus = theta.unbind(dim=-1)
    outgoing = plus + minus
    incoming = (plus - minus).roll(1, dims=-1)
    return torch.polar(torch.ones_like(outgoing), outgoing + incoming), torch.polar(torch.ones_like(outgoing), outgoing - incoming)


def _mean_exp_shift(kappa, amplitude):
    kappa_array = kappa.detach().cpu().double().numpy()
    amplitude_array = amplitude.detach().cpu().double().numpy()
    result = hyp2f1(-kappa_array, kappa_array, 1, amplitude_array**2)
    return torch.as_tensor(np.clip(result, -1, 1), dtype=kappa.dtype, device=kappa.device)


class ChangedLayoutCycleTeacher:
    def __init__(self, seed=4851):
        rng = np.random.default_rng(seed)
        self.axes = tuple(rng.uniform(-math.pi, math.pi, 2))

    def _parity(self, pairs, reference):
        pos = torch.arange(pairs, device=reference.device)
        return (1 - 2 * pos.remainder(2)).to(reference)

    def sample_radii(self, count, length, *, generator=None, dtype=torch.float64, device=None):
        if length < 4 or length % 2:
            raise ValueError("use at least two complete physical pairs")
        shape = count, length // 2, 1
        shared = torch.randn(shape, generator=generator, dtype=dtype, device=device) * PAIR_LOG_SCALE
        private = torch.randn((*shape[:-1], 2), generator=generator, dtype=dtype, device=device) * IDIOSYNCRATIC_LOG_SCALE
        mean = LOG_RADIUS_CONTRAST * self._parity(shape[-2], shared)
        return (shared + private + mean[:, None]).exp().flatten(-2)

    def _with_uniform_phases(self, radii, generator):
        angle = 2 * math.pi * torch.rand(radii.shape, generator=generator, dtype=radii.dtype, device=radii.device) - math.pi
        return torch.stack((radii * angle.cos(), radii * angle.sin()), dim=-1)

    def sample_base(self, count, length, *, generator=None, dtype=torch.float64, device=None):
        radii = self.sample_radii(count, length, generator=generator, dtype=dtype, device=device)
        return self._with_uniform_phases(radii, generator)

    def sample_conditional(self, radii, *, generator=None):
        return self.forward(self._with_uniform_phases(radii, generator))[0]

    def sample(self, count, length, *, generator=None, dtype=torch.float64, device=None):
        return self.forward(self.sample_base(count, length, generator=generator, dtype=dtype, device=device))[0]

    def _polar(self, state):
        if state.ndim < 2 or state.shape[-2] < 4 or state.shape[-2] % 2 or state.shape[-1] != 2 or not state.is_floating_point():
            raise ValueError("expected floating Cartesian pairs and a nonempty even plane count of at least four")
        work = state.float() if state.dtype in (torch.float16, torch.bfloat16) else state
        pairs = work.unflatten(-2, (-1, 2))
        radius = torch.linalg.vector_norm(pairs, dim=-1)
        theta = torch.atan2(pairs[..., 1], pairs[..., 0])
        return pairs, radius, theta

    def _parameters(self, radius):
        power = radius.square()
        plus, minus = power.unbind(dim=-1)
        weights = (WEIGHT_FLOOR**2 + 0.65 * plus + 0.35 * minus).pow(-WEIGHT_EXPONENT)
        previous = weights.roll(1, dims=-1)
        kappa = (weights - previous) / (weights + previous)
        plus = plus / (1 + plus)
        minus = minus / (1 + minus)
        half = 0.5 * (plus + minus)
        prior = half.roll(1, dims=-1)
        global_mode = (4 * (half.mean(dim=-1, keepdim=True) - 0.5)).tanh()
        soft = (power / (0.12**2 + power)).sqrt().prod(dim=-1)
        support = soft * soft.roll(1, dims=-1)
        left_strength = 0.50 + 0.055 * (math.pi * (half + prior)).cos() + 0.055 * (half - prior)
        right_strength = 0.54 + 0.05 * (2 * math.pi * (half - prior)).cos() + 0.046 * global_mode
        left_angle = self.axes[0] + 0.60 * (2 * math.pi * (plus - minus.roll(1, dims=-1))).sin() + 0.35 * global_mode
        right_angle = self.axes[1] + 0.52 * (math.pi * (half + prior - 1)).sin() - 0.40 * (plus - minus)
        return torch.polar(left_strength * support, left_angle), torch.polar(right_strength * support, right_angle), weights, kappa

    def _rotation(self, increment, weights, changed):
        if not changed:
            neighbor = increment.roll(-1, dims=-1)
            return 0.25 * torch.stack((increment + neighbor, increment - neighbor), dim=-1)
        dual = increment / (2 * (weights + weights.roll(1, dims=-1)))
        adjacent = dual.roll(-1, dims=-1)
        return weights[..., None] * torch.stack((dual - adjacent, dual + adjacent), dim=-1)

    def _transform(self, state, inverse, fixed=False):
        _, radius, theta = self._polar(state)
        left, right, weights, _ = self._parameters(radius)
        logdet = theta.new_zeros(theta.shape[:-2])
        ids = (1, 0) if inverse else (0, 1)
        for index in ids:
            center = (left if index == 0 else right) * (-1 if inverse else 1)
            quotient = _characters(theta)[index]
            increment = _phase_increment(quotient, center)
            if fixed and index == 1:
                rotation = self._rotation(increment, weights, changed=False).flip(-1)
            else:
                rotation = self._rotation(increment, weights, changed=index == 1)
            theta = theta + rotation
            logdet = logdet + _poisson_log(quotient, -center).sum(dim=-1)
        transformed = torch.stack((radius * theta.cos(), radius * theta.sin()), dim=-1).flatten(-3, -2)
        return transformed.to(state.dtype), logdet

    def forward(self, state):
        return self._transform(state, inverse=False)

    def inverse(self, state):
        return self._transform(state, inverse=True)

    def fixed_forward(self, state):
        return self._transform(state, inverse=False, fixed=True)

    def fixed_inverse(self, state):
        return self._transform(state, inverse=True, fixed=True)

    def _base_log_density(self, radius):
        safe = radius.clamp_min(torch.finfo(radius.dtype).tiny)
        log_radius = safe.log()
        mean = LOG_RADIUS_CONTRAST * self._parity(radius.shape[-2], radius)
        difference = log_radius - mean[:, None]
        plus, minus = difference.unbind(dim=-1)
        first = (plus + minus) ** 2 / (2 * (2 * PAIR_LOG_SCALE**2 + IDIOSYNCRATIC_LOG_SCALE**2))
        second = (plus - minus) ** 2 / (2 * IDIOSYNCRATIC_LOG_SCALE**2)
        determinant = IDIOSYNCRATIC_LOG_SCALE**2 * (2 * PAIR_LOG_SCALE**2 + IDIOSYNCRATIC_LOG_SCALE**2)
        correction = 6 * math.log(2 * math.pi) + math.log(determinant)
        value = -0.5 * (first + second + correction) - 2 * log_radius.sum(dim=-1)
        true_value = value.sum(dim=-1)
        return torch.where((radius > 0).all(dim=(-2, -1)), true_value, -math.inf)

    def base_log_density(self, state):
        _, radius, _ = self._polar(state)
        return self._base_log_density(radius)

    def log_density(self, state):
        _, radius, theta = self._polar(state)
        first, second = _characters(theta)
        left, right, _, kappa = self._parameters(radius)
        shift = -kappa * _phase_increment(second, -right)
        conditional_center = left * torch.polar(torch.ones_like(shift), shift)
        angular = _poisson_log(first, conditional_center) + _poisson_log(second, right)
        return self._base_log_density(radius) + angular.sum(dim=-1)

    def _marginal_mix(self, left, right, kappa, nodes):
        angle = (2 * math.pi / nodes) * torch.arange(nodes, dtype=right.real.dtype, device=right.device)
        circle = torch.polar(torch.ones_like(angle), angle)
        displacement = _phase_increment(circle, right.abs()[..., None])
        shift = kappa[..., None] * displacement
        return left[..., None] * torch.polar(torch.ones_like(shift), shift)

    def control_log_density(self, state, kind="matched_fixed", *, nodes=64):
        _, radius, theta = self._polar(state)
        first, second = _characters(theta)
        left, right, _, kappa = self._parameters(radius)
        if kind == "matched_fixed":
            angular = _poisson_log(first, left) + _poisson_log(second, right)
        elif kind == "same_layout":
            composed_center = (left + right) / (1 + right.conj() * left)
            angular = _poisson_log(first, composed_center)
        elif kind == "product":
            if nodes < 4:
                raise ValueError("use at least four marginal quadrature nodes")
            mixed = self._marginal_mix(left, right, kappa, nodes)
            score = torch.logsumexp(_poisson_log(first[..., None], mixed), dim=-1) - math.log(nodes)
            angular = score + _poisson_log(second, right)
        else:
            raise ValueError("choose matched_fixed, same_layout or product")
        return self._base_log_density(radius) + angular.sum(dim=-1)

    def conditioners(self, radii):
        if radii.ndim < 1 or radii.shape[-1] < 4 or radii.shape[-1] % 2 or not radii.is_floating_point():
            raise ValueError("expected positive floating radii with an even plane count of at least four")
        return self._parameters(radii.unflatten(-1, (-1, 2)))

    def mixed_observables(self, state):
        _, radius, theta = self._polar(state)
        first, second = _characters(theta)
        _, right, _, kappa = self._parameters(radius)
        shift = -kappa * _phase_increment(second, -right)
        return first, torch.polar(torch.ones_like(shift), shift)

    def population_floor(self, radii, *, nodes=64, chunk=128):
        if nodes < 4 or chunk < 1:
            raise ValueError("use at least four quadrature nodes and a positive chunk")
        left, right, _, kappa = self.conditioners(radii.double())
        first_norm = left.abs()
        second_norm = right.abs()
        mean_shift = _mean_exp_shift(kappa, second_norm)
        variance = (1 - mean_shift.square()).clamp_min(0)
        lower = 0.5 * first_norm.square() * variance
        left_entropy_gap = -torch.log1p(-first_norm.square())
        second_gap = -torch.log1p(-second_norm.square())
        grid = (2 * math.pi / nodes) * torch.arange(nodes, dtype=first_norm.dtype, device=radii.device)
        circle = torch.polar(torch.ones_like(grid), grid)
        marginal = []
        for a, b, weight in zip(first_norm.flatten().split(chunk), second_norm.flatten().split(chunk), kappa.flatten().split(chunk)):
            mixture = self._marginal_mix(a, b, weight, nodes)
            values = _poisson_log(circle[None, :, None], mixture[:, None, :])
            log_probability = torch.logsumexp(values, dim=-1) - math.log(nodes)
            marginal.append((log_probability.exp() * log_probability).mean(dim=-1))
        conditional_mi = left_entropy_gap - torch.cat(marginal).reshape_as(left_entropy_gap)
        return {"product_kl_lower": lower.sum(dim=-1), "product_kl_quadrature": conditional_mi.sum(dim=-1),
                "same_layout_kl_lower": (lower + second_gap).sum(dim=-1),
                "mixed_character_covariance": left * variance, "mean_shift_phasor": mean_shift}
