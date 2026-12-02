import math

import torch


class ExtensivePhaseCycleTeacher:
    def __init__(self, *, axes=(0.0, 0.7), strengths=(0.70, 0.69), scales=(0.55, 1.52), floor=0.15,
                 damping=0.1, score_center=0.43, score_gain=7.0, cross_gain=1.8, local_gain=1.4,
                 local_axis_scale=0.0, null_rotation=0.27):
        if len(axes) != 2 or not all(math.isfinite(angle) for angle in axes):
            raise ValueError("use two finite phase axes")
        if len(strengths) != 2 or not all(0 <= strength < 1 for strength in strengths):
            raise ValueError("use two magnitudes in [0, 1)")
        if len(scales) != 2 or not 0 < scales[0] < scales[1] < math.inf:
            raise ValueError("use two increasing positive finite Gaussian scales")
        if not 0 < floor < math.inf or not 0 < damping < math.inf or not 0 < score_center < 1:
            raise ValueError("use a positive radius floor and damping and a score center in (0, 1)")
        if not all(math.isfinite(value) for value in (score_gain, cross_gain, local_gain, local_axis_scale, null_rotation)):
            raise ValueError("score controls and null rotation must be finite")
        self.axes, self.strengths, self.scales = tuple(axes), tuple(strengths), tuple(scales)
        self.floor, self.damping = floor, damping
        self.score_center, self.score_gain, self.cross_gain, self.local_gain = score_center, score_gain, cross_gain, local_gain
        self.local_axis_scale, self.null_rotation = local_axis_scale, null_rotation

    @staticmethod
    def _planes(tokens):
        if not isinstance(tokens, int) or tokens < 8 or tokens % 4:
            raise ValueError("sequence length must be a multiple of four with at least eight planes")
        return tokens // 2

    def _state(self, inputs):
        if inputs.ndim < 2 or inputs.shape[-1] != 2 or not inputs.is_floating_point():
            raise ValueError("expected real floating-point (..., N, 2) complex planes")
        self._planes(inputs.shape[-2])
        return inputs.double() if inputs.dtype == torch.float64 else inputs.float()

    @staticmethod
    def _parity(length, device):
        return (torch.arange(length, device=device) % 2).bool()

    def character_matrix(self, tokens, dtype=torch.int64, device=None):
        heads = self._planes(tokens)
        rows = torch.arange(heads, dtype=torch.int64, device=device)
        previous = (rows - 1) % heads
        signs = 1 - 2 * rows.remainder(2)
        matrix = torch.zeros(heads, tokens, dtype=dtype, device=device)
        matrix[rows, rows] = 1
        matrix[rows, previous] = -1
        matrix[rows, heads + rows] = signs.to(dtype)
        matrix[rows, heads + previous] = -signs.to(dtype)
        return matrix

    @staticmethod
    def _physical_characters(phasors, odd):
        first, second = phasors.chunk(2, dim=-1)
        left = first * first.roll(1, dims=-1).conj()
        right = second * second.roll(1, dims=-1).conj()
        return left * torch.where(odd, right.conj(), right)

    def characters(self, inputs):
        state = self._state(inputs)
        peak = state.detach().abs().amax(dim=-1, keepdim=True)
        nonzero = peak > 0
        scaled = state / torch.where(nonzero, peak, 1)
        unit = scaled / torch.where(nonzero, scaled.square().sum(dim=-1, keepdim=True), 1).sqrt()
        phasor = torch.complex(torch.where(nonzero[..., 0], unit[..., 0], 1), unit[..., 1])
        return self._physical_characters(phasor, self._parity(state.shape[-2] // 2, state.device))

    def _condition(self, energy, odd):
        u, v = energy.chunk(2, dim=-1)
        mean_u, mean_v = u.mean(dim=-1, keepdim=True) - self.score_center, v.mean(dim=-1, keepdim=True) - self.score_center
        drift_u, drift_v = u - u.roll(1, dims=-1), v - v.roll(1, dims=-1)
        cross = torch.where(odd, -mean_u, mean_v)
        primary = torch.where(odd, mean_v, mean_u)
        response = torch.tanh(self.score_gain * primary + self.cross_gain * cross + self.local_gain * drift_u * drift_v)
        axis = torch.where(odd, energy.new_tensor(self.axes[1]), energy.new_tensor(self.axes[0]))
        local_axis = self.local_axis_scale * torch.sin(math.pi * (drift_u + drift_v))
        strength = torch.where(odd, energy.new_tensor(self.strengths[1]), energy.new_tensor(self.strengths[0]))
        magnitude = strength * response
        return torch.complex(magnitude * (axis + local_axis).cos(), magnitude * (axis + local_axis).sin())

    def _radial_terms(self, state):
        scale = state.detach().abs().amax(dim=-1).clamp_min(1)
        scaled = state / scale[..., None]
        square = scaled.square().sum(dim=-1)
        reciprocal_square = scale.reciprocal().square()
        energy = square / (reciprocal_square + square)
        denominator = self.floor**2 * reciprocal_square + square
        local = scaled * denominator.rsqrt()[..., None]
        damped = torch.complex(local[..., 0], local[..., 1])
        local_power = square / denominator
        u_scale, v_scale = scale.chunk(2, dim=-1)
        u_square, v_square = square.chunk(2, dim=-1)
        supported_scales = torch.stack((u_scale, v_scale, u_scale.roll(1, dims=-1), v_scale.roll(1, dims=-1)), dim=-1)
        supported_square = torch.stack((u_square, v_square, u_square.roll(1, dims=-1), v_square.roll(1, dims=-1)), dim=-1)
        peak = supported_scales.amax(dim=-1, keepdim=True)
        total_square = ((supported_scales / peak).square() * supported_square).sum(dim=-1)
        reciprocal = peak[..., 0].reciprocal()
        envelope = reciprocal / (reciprocal.square() + self.damping * total_square).sqrt()
        pu, pv = local_power.chunk(2, dim=-1)
        guard_squared = pu * pv * pu.roll(1, dims=-1) * pv.roll(1, dims=-1) * envelope.square()
        return energy, damped, envelope, guard_squared

    def _quotient(self, state):
        odd = self._parity(state.shape[-2] // 2, state.device)
        energy, damped, envelope, guard_squared = self._radial_terms(state)
        center = self._condition(energy, odd)
        offset = center.conj() * envelope * self._physical_characters(damped, odd)
        power = (center.real.square() + center.imag.square()) * guard_squared
        return odd, offset, power

    def amplitudes(self, inputs):
        state = self._state(inputs)
        energy, _, _, guard_squared = self._radial_terms(state)
        odd = self._parity(state.shape[-2] // 2, state.device)
        return self._condition(energy, odd) * guard_squared.sqrt()

    def _transform(self, inputs, direction):
        state = self._state(inputs)
        odd, offset, power = self._quotient(state)
        offset = direction * offset
        move = -2 * torch.atan2(offset.imag, 1 + offset.real)
        next_move = move.roll(-1, dims=-1)
        contrast = (move - next_move) / 4
        summation = torch.where(odd, -1, 1) * (move + next_move) / 4
        physical_rotation = torch.cat((contrast + self.null_rotation * move.mean(dim=-1, keepdim=True), summation), dim=-1)
        sine = physical_rotation.sin()
        cosine_delta = -2 * (0.5 * physical_rotation).sin().square()
        x, y = state.unbind(dim=-1)
        mapped = torch.stack((x + cosine_delta * x - sine * y, y + sine * x + cosine_delta * y), dim=-1)
        logdet = (torch.log1p(-power) - torch.log1p(2 * offset.real + power)).sum(dim=-1)
        return mapped.to(inputs.dtype), logdet

    def forward(self, inputs):
        return self._transform(inputs, 1)

    def inverse(self, outputs):
        return self._transform(outputs, -1)

    def phase_log_prob(self, outputs):
        state = self._state(outputs)
        _, offset, power = self._quotient(state)
        return (torch.log1p(-power) - torch.log1p(-2 * offset.real + power)).sum(dim=-1)

    def base_log_prob(self, inputs):
        state = self._state(inputs)
        count = state.shape[-2] // 2
        energy = state.reshape(*state.shape[:-2], 2, count, 2).square().sum(dim=(-2, -1))
        scales = state.new_tensor(self.scales)
        density = -energy[..., None] / (2 * scales.square()) - count * (math.log(2 * math.pi) + 2 * scales.log())
        return (torch.logsumexp(density, dim=-1) - math.log(2)).sum(dim=-1)

    def log_prob(self, outputs):
        return self.base_log_prob(outputs) + self.phase_log_prob(outputs)

    def analytic_character_kl(self, inputs):
        state = self._state(inputs)
        _, _, power = self._quotient(state)
        return -torch.log1p(-power)

    def analytic_product_kl(self, inputs):
        return self.analytic_character_kl(inputs).sum(dim=-1)

    def analytic_independent_banks_kl(self, inputs):
        state = self._state(inputs)
        _, _, power = self._quotient(state)
        return -torch.log1p(-power).sum(dim=-1) + 2 * torch.log1p(-power.prod(dim=-1))

    def eligible_characters(self, tokens, scope):
        heads = self._planes(tokens)
        observed = set(scope)
        if any(not isinstance(plane, int) or plane < 0 or plane >= tokens for plane in observed):
            raise ValueError("scope must contain valid physical plane indices")
        forced = set()
        constraints = [[] for _ in range(heads)]
        for i in range(heads):
            following = (i + 1) % heads
            missing_first, missing_second = i not in observed, heads + i not in observed
            if missing_first and missing_second:
                forced.update((i, following))
            elif missing_first or missing_second:
                sign = 1 if missing_first else -1
                constraints[i].append((following, sign))
                constraints[following].append((i, sign))
        signs = {}
        eligible = set()
        for i in range(heads):
            if i in signs:
                continue
            signs[i] = 1
            stack = [i]
            component = []
            allowed = True
            while stack:
                node = stack.pop()
                component.append(node)
                allowed = allowed and node not in forced
                for adjacent, relation in constraints[node]:
                    sign = signs[node] * relation
                    if adjacent in signs:
                        allowed = allowed and signs[adjacent] == sign
                    else:
                        signs[adjacent] = sign
                        stack.append(adjacent)
            if allowed:
                eligible.update(component)
        return tuple(sorted(eligible))

    def analytic_scope_kl(self, inputs, scopes):
        tokens = inputs.shape[-2]
        covered = set().union(*(self.eligible_characters(tokens, scope) for scope in scopes))
        omitted = [i for i in range(self._planes(tokens)) if i not in covered]
        return self.analytic_character_kl(inputs)[..., omitted].sum(dim=-1)

    def sample_base(self, count, tokens, seed, dtype=torch.float64, device=None):
        heads = self._planes(tokens)
        if not isinstance(count, int) or count < 1:
            raise ValueError("sample count must be a positive integer")
        device = torch.device("cpu" if device is None else device)
        rng = torch.Generator(device=device).manual_seed(seed)
        regimes = torch.randint(0, 2, (count, 2), generator=rng, device=device)
        scales = torch.tensor(self.scales, device=device, dtype=dtype)[regimes]
        y = torch.randn(count, 2, heads, 2, generator=rng, device=device, dtype=dtype)
        return (y * scales[..., None, None]).flatten(-3, -2)

    def sample(self, count, tokens, seed, dtype=torch.float64, device=None):
        return self.forward(self.sample_base(count, tokens, seed, dtype=dtype, device=device))[0]
