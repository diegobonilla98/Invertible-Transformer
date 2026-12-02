import math

import torch
from torch import nn

from src.candidates.periodic_mobius import phase_plane, radius_statistics


def _validate_bounds(lower, upper):
    if not 0 < lower < upper < math.inf:
        raise ValueError("the annular bounds must be finite, positive and strictly ordered")


def _working_state(state):
    if state.ndim < 2 or state.shape[-2] == 0 or state.shape[-1] != 2 or not state.is_floating_point():
        raise ValueError("expected a nonempty floating tensor of shape (..., planes, 2)")
    return state.float() if state.dtype in (torch.float16, torch.bfloat16) else state


def _radii(state):
    left, right = state.unbind(dim=-1)
    active = (left.detach() != 0) | (right.detach() != 0)
    radius = torch.hypot(torch.where(active, left, 1), torch.where(active, right, 0))
    return torch.where(active, radius, 0)


def _interior_fraction(fraction):
    margin = -0.125 / math.log(torch.finfo(fraction.dtype).tiny)
    return (fraction > margin) & (fraction < 1 - margin)


def _annular_gate(radii, lower, upper):
    fraction = (radii - lower) / (upper - lower)
    inside = _interior_fraction(fraction)
    safe = torch.where(inside, fraction, 0.5)
    gate = torch.exp(4 - 1 / (safe * (1 - safe)))
    return torch.where(inside, gate, 0)


def _disk_parameter(raw, limit):
    peak = raw.detach().abs().amax().clamp_min(1)
    scaled = raw / peak
    effective_limit = min(limit, 1 - 8 * torch.finfo(raw.dtype).eps)
    return effective_limit * scaled / (scaled.square().sum() + peak.reciprocal().square()).sqrt()


def _replace_plane(state, plane, replacement):
    return torch.cat((state[..., :plane, :], replacement.unsqueeze(-2), state[..., plane + 1:, :]), dim=-2)


def _scalar_chart(u):
    return (2 * u - 1) / (u * (1 - u))


def _inverse_scalar_chart(s):
    hypot = torch.hypot(s, torch.full_like(s, 2.0))
    inner = (1 + 2 / (hypot + s.abs())) / (hypot + 2)
    outer = torch.where(s < 0, inner, 1 - inner)
    central = 0.5 * (1 + s / (2 + hypot))
    return torch.where(s.abs() <= 8, central, outer)


def _translated_sinh_chart(s, shift):
    central = s.abs() <= 8
    safe_central = torch.where(central, s, 0)
    sinh = torch.sinh(safe_central)
    central_change = torch.asinh(sinh + shift) - torch.asinh(sinh)
    outer = torch.where(central, 9.0, s)
    scaled_one = torch.exp(-outer.abs())
    delta = outer.sign() * shift * scaled_one
    current = (1 - scaled_one.square()) / 2
    norm_before = (1 + scaled_one.square()) / 2
    norm_after = torch.hypot(current + delta, scaled_one)
    change = torch.log1p(delta * (1 + (2 * current + delta) / (norm_after + norm_before)))
    return s + torch.where(central, central_change, outer.sign() * change)


def _log_chart_slope(u, s):
    log_cosh = torch.logaddexp(s, -s) - math.log(2)
    return log_cosh + torch.log(u.square() + (1 - u).square()) - 2 * torch.log(u) - 2 * torch.log1p(-u)


class AnnularLocalPhase(nn.Module):
    def __init__(self, lower=0.25, upper=2.25, plane=0, power_reader=False, readout_slope=0.4, limit=0.9):
        super().__init__()
        _validate_bounds(lower, upper)
        if not isinstance(plane, int) or plane < 0:
            raise ValueError("the phase plane index must be a nonnegative integer")
        if not 0 < limit < 1 or not 0 < readout_slope < math.inf:
            raise ValueError("expected a disk limit in (0, 1) and a positive finite readout slope")
        self.lower, self.upper = lower, upper
        self.plane, self.power_reader, self.readout_slope, self.limit = plane, power_reader, readout_slope, limit
        self.raw = nn.Parameter(torch.zeros(2))

    def _transform(self, inputs, direction):
        state = _working_state(inputs)
        if self.plane >= state.shape[-2]:
            raise ValueError("the addressed phase plane is outside the input")
        gate = _annular_gate(_radii(state), self.lower, self.upper).prod(dim=-1)
        left, right = state[..., self.plane, :].unbind(dim=-1)
        if self.power_reader:
            energy, _ = radius_statistics(left, right)
            gate = gate * torch.tanh(self.readout_slope * energy)
        amplitude = direction * gate[..., None] * _disk_parameter(self.raw.to(state), self.limit)
        left, right, logdet = phase_plane(left, right, amplitude, 1)
        replacement = torch.stack((left, right), dim=-1)
        return _replace_plane(state, self.plane, replacement).to(inputs.dtype), logdet

    def forward(self, state):
        return self._transform(state, 1)

    def inverse(self, state):
        return self._transform(state, -1)


class AnnularRelativePhase(nn.Module):
    def __init__(self, lower=0.25, upper=2.25, shift=0, limit=0.9):
        super().__init__()
        _validate_bounds(lower, upper)
        if not isinstance(shift, int) or not 0 < limit < 1:
            raise ValueError("expected an integer matching shift and a disk limit in (0, 1)")
        self.lower, self.upper, self.shift, self.limit = lower, upper, shift, limit
        self.raw = nn.Parameter(torch.zeros(2))

    def _transform(self, inputs, direction):
        state = _working_state(inputs)
        paired = state.shape[-2] - state.shape[-2] % 2
        if paired == 0:
            return inputs, state.new_zeros(state.shape[:-2])
        shifted = state.roll(-self.shift, dims=-2) if self.shift else state
        radii = _radii(shifted)
        gate = _annular_gate(radii, self.lower, self.upper).prod(dim=-1)
        active = gate[..., None] > 0
        safe_radius = torch.where(active, radii, 1)
        safe = torch.where(active[..., None], shifted, 0)
        unit = safe / safe_radius[..., None]
        left, right = unit[..., :paired, :].unflatten(-2, (paired // 2, 2)).unbind(-2)
        left_x, left_y = left.unbind(-1)
        right_x, right_y = right.unbind(-1)
        relative_x = left_x * right_x + left_y * right_y
        relative_y = left_x * right_y - left_y * right_x
        amplitude = direction * gate.square()[..., None] * _disk_parameter(self.raw.to(state), self.limit)
        real, imag = amplitude.unbind(-1)
        d_real = real[..., None] * relative_x - imag[..., None] * relative_y
        d_imag = real[..., None] * relative_y + imag[..., None] * relative_x
        h_real = 1 + d_real
        h = torch.hypot(h_real, d_imag)
        sine = d_imag / h
        cosine_delta = -d_imag.square() / (h * (h + h_real))
        left, right = shifted[..., :paired, :].unflatten(-2, (paired // 2, 2)).unbind(-2)
        left_x, left_y = left.unbind(-1)
        right_x, right_y = right.unbind(-1)
        left_change = torch.stack((cosine_delta * left_x - sine * left_y,
                                   sine * left_x + cosine_delta * left_y), dim=-1)
        right_change = torch.stack((cosine_delta * right_x + sine * right_y,
                                    -sine * right_x + cosine_delta * right_y), dim=-1)
        result = torch.stack((left + left_change, right + right_change), dim=-2).flatten(-3, -2)
        if paired != shifted.shape[-2]:
            result = torch.cat((result, shifted[..., paired:, :]), dim=-2)
        if self.shift:
            result = result.roll(self.shift, dims=-2)
        size = d_real.square() + d_imag.square()
        cancelling = d_real < -0.5
        scale_log = torch.where(cancelling, 2 * h.log(), torch.log1p(torch.where(cancelling, 0, 2 * d_real + size)))
        logdet = (torch.log1p(-size) - scale_log).sum(dim=-1)
        return result.to(inputs.dtype), logdet

    def forward(self, state):
        return self._transform(state, 1)

    def inverse(self, state):
        return self._transform(state, -1)


class AnnularRadialTranslation(nn.Module):
    def __init__(self, lower=0.25, upper=2.25, plane=0, component=0, readout_slope=0.7, limit=2.0):
        super().__init__()
        _validate_bounds(lower, upper)
        if not isinstance(plane, int) or plane < 0 or component not in (0, 1):
            raise ValueError("expected a nonnegative plane index and a Cartesian reader component of 0 or 1")
        if not 0 < limit <= 16 or not 0 < readout_slope < math.inf:
            raise ValueError("expected a chart shift limit in (0, 16] and a positive finite readout slope")
        self.lower, self.upper, self.plane = lower, upper, plane
        self.component, self.readout_slope, self.limit = component, readout_slope, limit
        self.raw = nn.Parameter(torch.zeros(()))

    def _transform(self, inputs, direction):
        state = _working_state(inputs)
        if self.plane >= state.shape[-2]:
            raise ValueError("the addressed radial plane is outside the input")
        radii = _radii(state)
        span = self.upper - self.lower
        radius = radii[..., self.plane]
        fraction = (radius - self.lower) / span
        active = _interior_fraction(fraction)
        safe_fraction = torch.where(active, fraction, 0.5)
        safe_radius = torch.where(active, radius, 1)
        own = state[..., self.plane, :]
        reader = torch.where(active, own[..., self.component], 0) / safe_radius
        gate = _annular_gate(radii, self.lower, self.upper)
        other = torch.cat((gate[..., :self.plane], gate[..., self.plane + 1:]), dim=-1)
        shift = direction * self.limit * self.raw.to(state).tanh()
        shift = shift * torch.tanh(self.readout_slope * reader) * other.prod(dim=-1)
        s = _scalar_chart(safe_fraction)
        changed_s = _translated_sinh_chart(s, shift)
        change = _inverse_scalar_chart(changed_s) - _inverse_scalar_chart(s)
        moved = safe_fraction + change
        relative = span * change / safe_radius
        mapped = own * (1 + relative[..., None])
        logdet = _log_chart_slope(safe_fraction, s) - _log_chart_slope(moved, changed_s) + torch.log1p(relative)
        logdet = torch.where(active, logdet, 0)
        return _replace_plane(state, self.plane, mapped).to(inputs.dtype), logdet

    def forward(self, state):
        return self._transform(state, 1)

    def inverse(self, state):
        return self._transform(state, -1)
