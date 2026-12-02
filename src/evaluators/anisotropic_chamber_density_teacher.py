import math

import torch


DEFAULT_KEY = (0.46, -0.59, 0.39, 0.53)
RECEIVER_SCALES = (0.42, 0.95, 1.80)
SOURCE_SCALE = 1.0
BLOCK_SIZE = 8


def smooth_unit_gate(inputs):
    t = inputs.clamp(0, 1)
    return t.square() * (3 - 2 * t)


class AnisotropicChamberDensityTeacher:
    def __init__(self, key=DEFAULT_KEY, angle=0.38, sign_collar=0.22, source_sensitivity=0.48, receiver_rates=None):
        if len(key) < 2 or not all(math.isfinite(value) for value in key) or not any(key):
            raise ValueError("a finite nonzero key with at least two features is required")
        if not 0 < angle <= math.pi / 8 or not 0 < sign_collar < math.inf or not 0 < source_sensitivity < math.inf:
            raise ValueError("expected a positive bounded angle, sign collar and source sensitivity")
        self.key = key
        self.features = len(key)
        self.angle = angle
        self.receiver_rates = None if receiver_rates is None else tuple(receiver_rates)
        if self.receiver_rates is not None:
            if len(self.receiver_rates) != 2:
                raise ValueError("expected one rate per receiver type")
            positive, negative = self.receiver_rates
            if not (0 < positive <= math.pi / 8 and -math.pi / 8 <= negative < 0):
                raise ValueError("receiver rates must have opposite signs in the nonambiguous bounded range")
        self.sign_collar = sign_collar
        self.source_sensitivity = source_sensitivity

    def _blocks(self, x):
        if x.ndim < 2 or x.shape[-1] != self.features or not x.shape[-2] or x.shape[-2] % BLOCK_SIZE:
            raise ValueError("expected a positive multiple of eight tokens and the configured number of features")
        return x.unflatten(-2, (-1, BLOCK_SIZE))

    def axis(self, x):
        key = x.new_tensor(self.key)
        return key / key.norm()

    def slot_scales(self, x):
        return x.new_tensor((*RECEIVER_SCALES, *RECEIVER_SCALES, SOURCE_SCALE, SOURCE_SCALE))[:, None]

    def base_log_prob(self, x):
        groups = self._blocks(x)
        scales = self.slot_scales(x)
        log_prob = -0.5 * (groups / scales).square() - scales.log() - 0.5 * math.log(2 * math.pi)
        return log_prob.sum(dim=(-3, -2, -1))

    def sample_base(self, count, tokens, seed, dtype=torch.float64):
        generator = torch.Generator(device="cpu").manual_seed(seed)
        noise = torch.randn(count, tokens, self.features, generator=generator, dtype=dtype)
        return (self._blocks(noise) * self.slot_scales(noise)).flatten(-3, -2)

    def sample(self, count, tokens, seed, dtype=torch.float64):
        return self.forward(self.sample_base(count, tokens, seed, dtype))[0]

    def source_score(self, x):
        sources = self._blocks(x)[..., 6:, :]
        power = sources.square().sum(dim=-1)
        global_difference = (power[..., 0] - power[..., 1]).sum(dim=-1) / math.sqrt(sources.shape[-3])
        return (self.source_sensitivity * global_difference).tanh()

    def _geometry(self, x):
        blocks = self._blocks(x)
        receivers = blocks[..., :6, :].unflatten(-2, (2, 3))
        axis = self.axis(x)
        projection = receivers @ axis
        positive = projection > 0
        first_matches_second = positive[..., 0] == positive[..., 1]
        first_matches_third = positive[..., 0] == positive[..., 2]
        zero = torch.zeros_like(first_matches_second, dtype=torch.long)
        left = torch.where(first_matches_second | first_matches_third, zero, 1)
        right = torch.where(first_matches_second, zero + 1, 2)
        collar = smooth_unit_gate(projection.square() / self.sign_collar**2).prod(dim=-1)
        return blocks, receivers, axis, projection, left, right, collar

    def routing(self, x):
        _, _, _, _, left, right, collar = self._geometry(x)
        offsets = left.new_tensor([0, 3])
        pairs = torch.stack((left + offsets, right + offsets), dim=-1)
        block_start = BLOCK_SIZE * torch.arange(left.shape[-2], device=x.device)[:, None, None]
        return pairs + block_start, collar > 0

    def _transform(self, inputs, direction):
        blocks, receivers, axis, projection, left, right, collar = self._geometry(inputs)
        residuals = receivers - projection[..., None] * axis
        score = self.source_score(inputs)[..., None, None]
        if self.receiver_rates is None:
            theta = direction * self.angle * score * collar * inputs.new_tensor([1, -1])
        else:
            theta = direction * score * collar * inputs.new_tensor(self.receiver_rates)
        left_index = left[..., None, None].expand(*left.shape, 1, self.features)
        right_index = right[..., None, None].expand(*right.shape, 1, self.features)
        a = residuals.gather(-2, left_index).squeeze(-2)
        b = residuals.gather(-2, right_index).squeeze(-2)
        cos, sin = theta.cos()[..., None], theta.sin()[..., None]
        delta_a, delta_b = (cos - 1) * a + sin * b, (cos - 1) * b - sin * a
        updated = receivers.scatter_add(-2, left_index, delta_a.unsqueeze(-2))
        updated = updated.scatter_add(-2, right_index, delta_b.unsqueeze(-2))
        output = torch.cat((updated.flatten(-3, -2), blocks[..., 6:, :]), dim=-2).flatten(-3, -2)
        return output, inputs.new_zeros(inputs.shape[:-2])

    def forward(self, x):
        return self._transform(x, 1)

    def __call__(self, x):
        return self.forward(x)

    def inverse(self, y):
        return self._transform(y, -1)

    def log_prob(self, y):
        inputs, logdet = self.inverse(y)
        return self.base_log_prob(inputs) + logdet
