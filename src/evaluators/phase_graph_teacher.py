import math

import torch


class PhaseGraphTeacher:
    def __init__(self, stride=4, angle=0.0, strength=0.72, scales=(0.55, 1.65), score_center=0.42, score_gain=7.0):
        if not isinstance(stride, int) or stride < 1 or stride & (stride - 1):
            raise ValueError("stride must be a positive power of two")
        if len(scales) != 2 or not (0 < scales[0] < scales[1] < math.inf):
            raise ValueError("scales must contain two strictly increasing positive finite values")
        if not math.isfinite(angle) or not 0 <= strength < 1 or not 0 < score_center < 1 or not 0 < score_gain < math.inf:
            raise ValueError("invalid amplitude or radial regime scores")
        self.stride = stride
        self.angle = angle
        self.strength = strength
        self.scales = tuple(scales)
        self.score_center = score_center
        self.score_gain = score_gain

    def _validate_length(self, tokens):
        if not isinstance(tokens, int) or tokens < 1 or tokens % (2 * self.stride):
            raise ValueError("sequence length must be a positive multiple of twice the stride")

    def _validate_state(self, state):
        if state.ndim < 2 or state.shape[-1] != 2 or not state.is_floating_point():
            raise ValueError("expected a real floating-point (..., tokens, 2) state")
        self._validate_length(state.shape[-2])

    def pair_indices(self, tokens, device=None):
        self._validate_length(tokens)
        positions = torch.arange(tokens, device=device).reshape(-1, 2, self.stride)
        return positions.transpose(-1, -2).reshape(-1, 2)

    def _working_state(self, state):
        self._validate_state(state)
        return state.to(torch.float64) if state.dtype == torch.float64 else state.to(torch.float32)

    @staticmethod
    def _radius_statistics(state):
        scale = state.detach().abs().amax(dim=-1).clamp_min(1)
        normalized = state / scale[..., None]
        reciprocal = scale.reciprocal()
        squared = normalized.square().sum(dim=-1)
        denominator = squared + reciprocal.square()
        half_phase = normalized * (2 * reciprocal / denominator)[..., None]
        return squared / denominator, reciprocal.square() / denominator, torch.complex(half_phase[..., 0], half_phase[..., 1])

    def _split(self, values):
        blocks = values.shape[-1] // (2 * self.stride)
        return values.reshape(*values.shape[:-1], blocks, 2, self.stride).unbind(dim=-2)

    def _score(self, energy):
        return torch.tanh(self.score_gain * (energy.mean(dim=-1) - self.score_center))

    def regime_score(self, state):
        work = self._working_state(state)
        energy, _, _ = self._radius_statistics(work)
        return self._score(energy)

    def _edge_terms(self, work):
        energy, complement, half_phase = self._radius_statistics(work)
        left, right = self._split(4 * energy * complement)
        guard = left * right
        magnitude = self.strength * self._score(energy)[..., None, None]
        real = math.cos(self.angle) * magnitude
        imag = math.sin(self.angle) * magnitude
        coefficient = torch.complex(real, imag)
        left_phase, right_phase = self._split(half_phase)
        offset = coefficient.conj() * (left_phase * right_phase.conj()).square()
        return coefficient * guard, guard, offset

    def amplitudes(self, state):
        amplitude, _, _ = self._edge_terms(self._working_state(state))
        return amplitude.flatten(-2)

    def _transform(self, inputs, direction):
        work = self._working_state(inputs)
        amplitude, _, offset = self._edge_terms(work)
        denominator = 1 + direction * offset
        magnitude_squared = denominator.real.square() + denominator.imag.square()
        magnitude = magnitude_squared.sqrt()
        cosine = ((magnitude + denominator.real) / (2 * magnitude)).sqrt()
        sine = -denominator.imag / (2 * magnitude * cosine)
        cosine_change = -sine.square() / (1 + cosine)
        delta = torch.stack((torch.complex(cosine_change, sine), torch.complex(cosine_change, -sine)), dim=-2)
        state = torch.complex(work[..., 0], work[..., 1]).reshape_as(delta)
        mapped = (state + delta * state).flatten(-3)
        result = torch.stack((mapped.real, mapped.imag), dim=-1).to(inputs.dtype)
        logdet = (torch.log1p(-amplitude.abs().square()) - magnitude_squared.log()).sum(dim=(-2, -1))
        return result, logdet

    def forward(self, inputs):
        return self._transform(inputs, 1)

    def inverse(self, outputs):
        return self._transform(outputs, -1)

    def phase_log_prob(self, outputs):
        work = self._working_state(outputs)
        amplitude, _, offset = self._edge_terms(work)
        difference = 1 - offset
        norm_squared = difference.real.square() + difference.imag.square()
        return (torch.log1p(-amplitude.abs().square()) - norm_squared.log()).sum(dim=(-2, -1))

    def base_log_prob(self, inputs):
        work = self._working_state(inputs)
        scales = work.new_tensor(self.scales)
        energy = work.square().sum(dim=(-2, -1))
        components = -energy[..., None] / (2 * scales.square()) - work.shape[-2] * (math.log(2 * math.pi) + 2 * scales.log())
        return torch.logsumexp(components, dim=-1) - math.log(2)

    def log_prob(self, outputs):
        return self.base_log_prob(outputs) + self.phase_log_prob(outputs)

    def analytic_product_kl(self, state):
        return -torch.log1p(-self.amplitudes(state).abs().square()).sum(dim=-1)

    def analytic_static_kl(self, state, amplitude=0j):
        coefficient = complex(amplitude)
        if not abs(coefficient) < 1:
            raise ValueError("static amplitude must lie in the open unit disk")
        target, guard, _ = self._edge_terms(self._working_state(state))
        model = coefficient * guard
        residual = 1 - model.conj() * target
        squared = residual.real.square() + residual.imag.square()
        return (-torch.log1p(-target.abs().square()) - torch.log1p(-model.abs().square()) + squared.log()).sum(dim=(-2, -1))

    def sample_base(self, count, tokens, seed, dtype=torch.float64, device=None):
        self._validate_length(tokens)
        if not isinstance(count, int) or count < 1:
            raise ValueError("sample count must be a positive integer")
        device = torch.device("cpu" if device is None else device)
        random = torch.Generator(device=device).manual_seed(seed)
        modes = torch.randint(0, 2, (count,), generator=random, device=device)
        scales = torch.tensor(self.scales, dtype=dtype, device=device)[modes]
        base = torch.randn(count, tokens, 2, generator=random, dtype=dtype, device=device)
        return scales[:, None, None] * base

    def sample(self, count, tokens, seed, dtype=torch.float64, device=None):
        return self.forward(self.sample_base(count, tokens, seed, dtype=dtype, device=device))[0]
