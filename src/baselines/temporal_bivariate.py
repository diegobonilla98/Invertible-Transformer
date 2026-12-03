import math

import torch
from torch import nn
from torch.nn import functional as functional

from src.architectures.spline_transport import rational_quadratic_spline, spline_derivatives, spline_knots
from src.candidates.attention_kernel import bounded_attention


class FittedTrajectoryWhitening(nn.Module):
    def __init__(self, mean, root):
        super().__init__()
        if mean.ndim != 2 or mean.shape[-1] != 2 or not mean.shape[0]:
            raise ValueError("the fitted mean must be a nonempty temporal sequence of two-coordinate vectors")
        dimension = mean.numel()
        if root.shape != (dimension, dimension) or root.dtype != mean.dtype or root.device != mean.device:
            raise ValueError("the Cholesky matrix must match the complete trajectory dimension, dtype and device")
        if (not mean.is_floating_point() or not mean.isfinite().all() or not root.isfinite().all()
                or not torch.equal(root, root.tril()) or not (root.diagonal() > 0).all()):
            raise ValueError("use finite floating-point coordinates and a lower-triangular matrix with positive diagonal")
        location, factor = mean.detach().clone(), root.detach().clone()
        identity = torch.eye(dimension, dtype=factor.dtype, device=factor.device)
        self.register_buffer("mean", location)
        self.register_buffer("root", factor)
        self.register_buffer("whitening", torch.linalg.solve_triangular(factor, identity, upper=False))
        self.register_buffer("logdet", factor.diagonal().log().sum())

    @classmethod
    @torch.no_grad()
    def fit(cls, training, *, shrinkage=.05, ridge=1e-4):
        if training.ndim != 3 or training.shape[-1] != 2 or not training.shape[-2] or training.shape[0] < 2:
            raise ValueError("pass at least two training examples of one fixed two-coordinate trajectory length")
        if not (0 <= shrinkage <= 1 and 0 < ridge < math.inf):
            raise ValueError("use shrinkage in [0,1] and a strictly positive finite ridge")
        sample = training.detach().to(device="cpu", dtype=torch.float64)
        if not sample.isfinite().all():
            raise ValueError("the training trajectories must be finite")
        mean = sample.mean(dim=0)
        center = (sample - mean).flatten(1)
        covariance = (center.mT @ center) / len(center)
        variance = covariance.diagonal()
        diagonal = torch.diag(variance)
        identity = torch.eye(covariance.shape[0], dtype=covariance.dtype)
        variance_scale = torch.where(variance.mean() > 0, variance.mean(), 1)
        covariance = (1 - shrinkage) * covariance + shrinkage * diagonal + (ridge * variance_scale) * identity
        root = torch.linalg.cholesky(covariance)
        return cls(mean, root)

    def _transform(self, inputs, direction):
        if inputs.ndim < 2 or inputs.shape[-2:] != self.mean.shape or not inputs.is_floating_point():
            raise ValueError("the floating-point input length and features must match the fitted trajectory chart")
        dtype = inputs.dtype
        state = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        flat = state.flatten(-2)
        mean = self.mean.to(state).flatten()
        if direction == 1:
            mapped = functional.linear(flat, self.root.to(state), mean)
        else:
            mapped = functional.linear(flat - mean, self.whitening.to(state))
        return mapped.reshape_as(state).to(dtype), direction * self.logdet.to(state).expand(state.shape[:-2])

    def forward(self, inputs):
        return self._transform(inputs, 1)

    def inverse(self, outputs):
        return self._transform(outputs, -1)


def _position(index, tokens, like):
    phase = (index.to(like) + .5) * (2 * math.pi / tokens)
    return torch.stack((phase.sin(), phase.cos(), (2 * phase).sin(), (2 * phase).cos()), dim=-1)


def _rotate(values, cosine, sine):
    first, second = values.unbind(dim=-1)
    return torch.stack((cosine * first - sine * second, sine * first + cosine * second), dim=-1)


class TemporalBivariateCoupling(nn.Module):
    def __init__(self, *, width=12, heads=2, bins=4, bound=3.5, parity=0, kernel="softmax", within_token=True):
        super().__init__()
        if not (heads >= 1 and width >= heads and width % heads == 0 and bins >= 2 and 0 < bound < math.inf):
            raise ValueError("use a positive width divisible by the head count, at least two bins and a finite bound")
        if parity not in (0, 1) or kernel not in ("softmax", "linear") or not isinstance(within_token, bool):
            raise ValueError("use a donor parity of zero or one, a supported attention kernel and Boolean within_token")
        self.width, self.heads, self.bins, self.bound = width, heads, bins, bound
        self.parity, self.kernel, self.within_token = parity, kernel, within_token
        self.spline_size = 3 * bins - 1
        self.query = nn.Linear(10, width)
        self.key_value = nn.Linear(6, 2 * width)
        self.combine = nn.Linear(10 + width, width)
        self.readout = nn.Linear(width, 6 + (3 if within_token else 2) * self.spline_size)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    @staticmethod
    def _project(layer, inputs):
        return functional.linear(inputs, layer.weight.to(inputs), layer.bias.to(inputs))

    def _parameters_at(self, fixed, fixed_indices, active_indices, tokens):
        donor = (fixed / 2).tanh()
        count = donor.shape[-2]
        index = torch.arange(active_indices.shape[0], device=fixed.device)
        left, right = index - self.parity, index + 1 - self.parity
        left_ok, right_ok = left >= 0, right < count
        left_value = torch.where(left_ok[..., None], donor.index_select(-2, left.clamp(0, count - 1)), 0)
        right_value = torch.where(right_ok[..., None], donor.index_select(-2, right.clamp(0, count - 1)), 0)
        boundaries = torch.stack((left_ok, right_ok), dim=-1).to(donor).expand(*left_value.shape[:-1], 2)
        active_position = _position(active_indices, tokens, donor).expand(*left_value.shape[:-1], 4)
        fixed_position = _position(fixed_indices, tokens, donor).expand(*donor.shape[:-1], 4)
        local = torch.cat((left_value, right_value, boundaries, active_position), dim=-1)
        query = self._project(self.query, local).unflatten(-1, (self.heads, -1)).transpose(-2, -3)
        projected = self._project(self.key_value, torch.cat((donor, fixed_position), dim=-1))
        key, value = (part.unflatten(-1, (self.heads, -1)).transpose(-2, -3)
                      for part in projected.chunk(2, dim=-1))
        if self.kernel == "linear":
            query, key = query.tanh(), key.tanh()
        attention = bounded_attention(query, key, value, self.kernel).transpose(-2, -3).flatten(-2)
        features = functional.silu(self._project(self.combine, torch.cat((local, attention), dim=-1)))
        return self._project(self.readout, features)

    def _spline(self, values, controls, direction):
        width, height, derivatives = controls.split((self.bins, self.bins, self.bins - 1), dim=-1)
        mapped, point_ld = rational_quadratic_spline(values.unsqueeze(-1).contiguous(),
                                                    spline_knots(width, self.bound).contiguous(),
                                                    spline_knots(height, self.bound).contiguous(),
                                                    spline_derivatives(derivatives).contiguous(),
                                                    self.bound, direction, displacement=True)
        return values + mapped.squeeze(-1), point_ld.squeeze(-1)

    def _innovations(self, state, controls, direction):
        if not self.within_token:
            blocks = controls.unflatten(-1, (2, self.spline_size))
            output, logdet = self._spline(state, blocks, direction)
            return output, logdet.sum(dim=-1)
        first_controls, second_controls, shape_change = controls.split(self.spline_size, dim=-1)
        first, second = state.unbind(dim=-1)
        first_mapped, first_det = self._spline(first, first_controls, direction)
        observed_first = first_mapped if direction == 1 else first
        other_controls = second_controls + (observed_first / 2).tanh()[..., None] * shape_change
        second_mapped, second_det = self._spline(second, other_controls, direction)
        return torch.stack((first_mapped, second_mapped), dim=-1), first_det + second_det

    def _active_update(self, values, parameters, direction):
        bias, log_scale, shear, angle = parameters[..., :6].tanh().split((2, 2, 1, 1), dim=-1)
        bias, log_scale = 2 * bias, .8 * log_scale
        shear, angle = .9 * shear.squeeze(-1), math.pi * angle.squeeze(-1)
        cosine, sine = angle.cos(), angle.sin()
        if direction == 1:
            active, logdet = self._innovations(values, parameters[..., 6:], 1)
            first, second = (active * log_scale.exp()).unbind(dim=-1)
            active = _rotate(torch.stack((first, second + shear * first), dim=-1), cosine, sine) + bias
        else:
            first, second = _rotate(values - bias, cosine, -sine).unbind(dim=-1)
            standardized = torch.stack((first, second - shear * first), dim=-1) * (-log_scale).exp()
            active, logdet = self._innovations(standardized, parameters[..., 6:], -1)
        return active, logdet + direction * log_scale.sum(dim=-1)

    def _transform(self, inputs, direction):
        if inputs.ndim < 2 or inputs.shape[-1] != 2 or not inputs.shape[-2] or not inputs.is_floating_point():
            raise ValueError("expected a nonempty sequence of real two-coordinate vectors")
        dtype = inputs.dtype
        state = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        tokens = state.shape[-2]
        if tokens == 1:
            return inputs, state.new_zeros(state.shape[:-2])
        indices = torch.arange(tokens, device=state.device)
        fixed_indices, active_indices = indices[self.parity::2], indices[1 - self.parity::2]
        fixed, active = state[..., self.parity::2, :], state[..., 1 - self.parity::2, :]
        parameters = self._parameters_at(fixed, fixed_indices, active_indices, tokens)
        mapped, logdet = self._active_update(active, parameters, direction)
        output = state.index_copy(-2, active_indices, mapped)
        return output.to(dtype), logdet.sum(dim=-1)

    def forward(self, inputs):
        return self._transform(inputs, 1)

    def inverse(self, outputs):
        return self._transform(outputs, -1)


class CalibratedTemporalBivariateFlow(nn.Module):
    def __init__(self, *, depth=2, width=12, heads=2, bins=4, bound=3.5, kernel="softmax",
                 within_token=True, calibration=None):
        super().__init__()
        if depth < 1:
            raise ValueError("use a positive number of alternating temporal couplings")
        self.layers = nn.ModuleList(TemporalBivariateCoupling(width=width, heads=heads, bins=bins, bound=bound,
                                                            parity=index % 2, kernel=kernel, within_token=within_token)
                                    for index in range(depth))
        self.calibration = calibration

    def forward(self, inputs):
        output, logdet = self.layers[0](inputs)
        for layer in self.layers[1:]:
            output, increment = layer(output)
            logdet = logdet + increment
        if self.calibration is not None:
            output, increment = self.calibration(output)
            logdet = logdet + increment
        return output, logdet

    def inverse(self, outputs):
        if self.calibration is not None:
            outputs, prefix = self.calibration.inverse(outputs)
        output, logdet = self.layers[-1].inverse(outputs)
        for layer in reversed(self.layers[:-1]):
            output, increment = layer.inverse(output)
            logdet = logdet + increment
        if self.calibration is not None:
            logdet = logdet + prefix
        return output, logdet
