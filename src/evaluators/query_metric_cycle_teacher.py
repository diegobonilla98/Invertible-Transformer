import math

import torch

from src.evaluators.changed_layout_cycle_teacher import (
    ChangedLayoutCycleTeacher, _characters, _phase_increment, _poisson_log,
)


DONOR_SHIFT = 0.72
PAIR_NOISE = 0.26
PLANE_NOISE = 0.13
RECEIVER_CONTRAST = 0.24
DONOR_TEMPERATURE = 2.6
RECEIVER_TEMPERATURE = 3.2
METRIC_STRENGTH = 1.15


class QueryMetricCycleTeacher(ChangedLayoutCycleTeacher):
    def _layout(self, pairs, reference):
        if pairs < 4 or pairs % 4:
            raise ValueError("the query metric teacher requires a positive plane count divisible by eight")
        position = torch.arange(pairs, device=reference.device)
        first_receiver = pairs // 2
        receiver = position >= first_receiver
        role = (1 - 2 * ((position - first_receiver) // 2).remainder(2)).to(reference)
        parity = (1 - 2 * position.remainder(2)).to(reference)
        contrast = RECEIVER_CONTRAST * role * receiver
        mean = torch.stack((contrast, -contrast), dim=-1)
        return receiver, parity, mean

    def sample_radii(self, count, length, *, generator=None, dtype=torch.float64, device=None):
        if length < 8 or length % 8:
            raise ValueError("the query metric teacher requires a positive plane count divisible by eight")
        pairs = length // 2
        quarter = pairs // 4
        shared = torch.randn((count, pairs, 1), generator=generator, dtype=dtype, device=device) * PAIR_NOISE
        private = torch.randn((count, pairs, 2), generator=generator, dtype=dtype, device=device) * PLANE_NOISE
        hidden_modes = torch.randint(2, (count, 2, 1), generator=generator, device=device).to(shared)
        offsets = DONOR_SHIFT * (2 * hidden_modes - 1).expand(-1, -1, quarter).flatten(-2)
        receiver_no_offset = torch.zeros_like(offsets)
        shift = torch.cat((offsets, receiver_no_offset), dim=-1)
        _, _, mean = self._layout(pairs, shared)
        return (shared + private + shift[..., None] + mean).exp().flatten(-2)

    def _base_log_density(self, radius):
        pairs = radius.shape[-2]
        quarter = pairs // 4
        _, _, mean = self._layout(pairs, radius)
        log_radius = radius.clamp_min(torch.finfo(radius.dtype).tiny).log()
        difference = log_radius - mean
        plus, minus = difference.unbind(dim=-1)
        sum_power = 2 * PAIR_NOISE**2 + PLANE_NOISE**2
        independent = ((plus - minus).square() / (2 * PLANE_NOISE**2))
        normalizer = 2 * math.log(2 * math.pi) + math.log(PLANE_NOISE**2 * sum_power)
        total = plus + minus
        donor_total = total[..., :2 * quarter].unflatten(-1, (2, quarter))
        donor_difference = independent[..., :2 * quarter].unflatten(-1, (2, quarter))
        positive = -0.5 * ((donor_total - 2 * DONOR_SHIFT).square() / (2 * sum_power) + donor_difference + normalizer)
        negative = -0.5 * ((donor_total + 2 * DONOR_SHIFT).square() / (2 * sum_power) + donor_difference + normalizer)
        donor_log = torch.logaddexp(positive.sum(dim=-1), negative.sum(dim=-1)) - math.log(2)
        receiver_log = -0.5 * (total[..., 2 * quarter:].square() / (2 * sum_power)
                               + independent[..., 2 * quarter:] + normalizer)
        correction = -2 * log_radius.sum(dim=(-2, -1)) - 2 * pairs * math.log(2 * math.pi)
        log_density = donor_log.sum(dim=-1) + receiver_log.sum(dim=-1) + correction
        return torch.where((radius > 0).all(dim=(-2, -1)), log_density, -math.inf)

    def _context(self, radius):
        pairs = radius.shape[-2]
        quarter = pairs // 4
        receiver, parity, _ = self._layout(pairs, radius)
        log_radius = radius.clamp_min(torch.finfo(radius.dtype).tiny).log()
        donor = log_radius[..., :2 * quarter, :].unflatten(-2, (2, quarter)).mean(dim=(-2, -1))
        donor = (DONOR_TEMPERATURE * donor).tanh()
        query = (RECEIVER_TEMPERATURE * (log_radius[..., 0] - log_radius[..., 1])).tanh()
        return donor, query, receiver, parity

    def observable_context(self, radii):
        donor, query, receiver, parity = self._context(radii.unflatten(-1, (-1, 2)))
        return {"donor_channels": donor, "receiver_query": query, "receiver_mask": receiver, "receiver_sign": parity}

    def _log_weights(self, radius, metric):
        donor, query, receiver, parity = self._context(radius)
        left, right = radius.square().unbind(dim=-1)
        base = -1.08 * (0.23**2 + 0.61 * left + 0.39 * right).log()
        if metric == "local":
            return base
        first, second = donor.unbind(dim=-1)
        mean = 0.5 * (first + second)
        contrast = 0.5 * (first - second)
        signal = mean[..., None] + (contrast[..., None] * query if metric == "joint" else 0)
        return base + METRIC_STRENGTH * receiver * parity * signal

    def _centers(self, radius):
        power = radius.square()
        soft_pair = (power / (0.10**2 + power)).sqrt().prod(dim=-1)
        support = soft_pair * soft_pair.roll(1, dims=-1)
        local_power = power.mean(dim=-1)
        damping = (1 + 0.012 * (local_power + local_power.roll(1, dims=-1))).rsqrt()
        bounded = power / (1 + power)
        first, second = bounded.unbind(dim=-1)
        average = bounded.mean(dim=-1)
        previous = average.roll(1, dims=-1)
        left_scale = 0.56 + 0.022 * (math.pi * (average + previous)).cos() + 0.014 * (first - second)
        right_scale = 0.60 + 0.020 * (2 * math.pi * (average - previous)).cos() + 0.012 * (second - first)
        left_phase = self.axes[0] + 0.30 * (2 * math.pi * (first - second.roll(1, dims=-1))).sin()
        right_phase = self.axes[1] + 0.35 * (math.pi * (average + previous - 1)).sin() + 0.18 * (first - second)
        return torch.polar(left_scale * support * damping, left_phase), torch.polar(right_scale * support * damping, right_phase)

    def _parameters(self, radius):
        raw = self._log_weights(radius, metric="joint")
        left, right = self._centers(radius)
        contrast = (0.5 * (raw - raw.roll(1, dims=-1))).tanh()
        return left, right, raw.exp(), contrast

    def swap_donor_radii(self, radii):
        pairs = radii.shape[-1] // 2
        self._layout(pairs, radii)
        block = radii.shape[-1] // 4
        return torch.cat((radii[..., block:2 * block], radii[..., :block], radii[..., 2 * block:]), dim=-1)

    def metric_control_log_density(self, state, kind="local"):
        if kind not in ("local", "symmetric_pool"):
            raise ValueError("choose local or symmetric_pool")
        _, radius, theta = self._polar(state)
        first, second = _characters(theta)
        left, right = self._centers(radius)
        weight = self._log_weights(radius, kind)
        kappa = (0.5 * (weight - weight.roll(1, dims=-1))).tanh()
        shift = -kappa * _phase_increment(second, -right)
        rotated = left * torch.polar(torch.ones_like(shift), shift)
        phase = (_poisson_log(first, rotated) + _poisson_log(second, right)).sum(dim=-1)
        return self._base_log_density(radius) + phase

    def swap_information_floor(self, radii, *, local_radius=2, control_center_cap=0.70):
        if type(local_radius) is not int or local_radius < 0 or not 0.635 <= control_center_cap < 1:
            raise ValueError("use a nonnegative local radius and a center cap between 0.635 and one")
        left, right, _, contrast = self.conditioners(radii.double())
        _, _, _, swapped = self.conditioners(self.swap_donor_radii(radii).double())
        pairs = left.shape[-1]
        position = torch.arange(pairs, device=radii.device)
        interior = (position >= pairs // 2 + local_radius + 1) & (position < pairs - local_radius)
        modulus = right.abs()
        angle_span = 8 * modulus.asin()
        cosine_bound = 0.5 * torch.sinc(angle_span / (2 * math.pi)).square()
        sensitivity = 2 / (1 - control_center_cap)
        coefficient = 2 * cosine_bound * left.abs().square() * modulus.square() / (1 + sensitivity**2)
        delta = (contrast - swapped) * interior
        selected = interior.sum().clamp_min(1)
        return {"swap_refit_kl_lower": (0.25 * coefficient * delta.square()).sum(dim=-1),
                "interior_swap_kappa_rms": (delta.square().sum(dim=-1) / selected).sqrt(),
                "interior_rows": int(interior.sum())}
