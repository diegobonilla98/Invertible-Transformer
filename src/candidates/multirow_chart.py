import math

import torch
from torch import nn
from torch.nn.functional import linear

from src.candidates.attention_kernel import bounded_attention, two_harmonics
from src.candidates.noncompact_quadrant_route import _bump, _inverse_bump


def _smoothstep(value):
    value = value.clamp(0, 1)
    return value.square() * (3 - 2 * value)


class MultirowFrameChart(nn.Module):
    def __init__(self, features, rows=4, heads=2, width=8, inner=0.75, outer=1.5, shape_limit=0.14,
                 radial_inner=0.25, radial_threshold=0.75, radial_transition=0.8, radial_limit=0.25,
                 positional=False, shift=0):
        super().__init__()
        if rows not in (3, 4) or features < rows or min(heads, width) < 1:
            raise ValueError("use three or four rows, at least as many features, and positive head dimensions")
        if not (0 < inner < outer <= 4 and 0 < 2 * shape_limit < inner):
            raise ValueError("the bounds must leave a finite shape collar and positive scalar slopes")
        if not (0 < radial_inner < radial_threshold < math.inf and
                0 < 2 * radial_limit < min(radial_threshold, radial_transition) < math.inf and
                math.isfinite(radial_transition)):
            raise ValueError("the radial bounds must leave a finite collar and positive scalar slopes")
        if not isinstance(shift, int):
            raise ValueError("the grouping shift must be an integer")
        self.features, self.rows = features, rows
        self.heads, self.width = heads, width
        self.inner, self.outer, self.shape_limit = inner, outer, shape_limit
        self.radial_inner, self.radial_threshold = radial_inner, radial_threshold
        self.radial_transition, self.radial_limit = radial_transition, radial_limit
        self.positional, self.shift = positional, shift
        self.size = rows * (rows + 1) // 2
        max_root_norm = math.sqrt(rows) * math.exp(outer) * math.sqrt(1 + (rows - 1) * math.sinh(outer)**2)
        self.pivot_floor = 0.1 * math.exp(-outer) / max_root_norm
        self.project = nn.Linear(rows * features + 1 + (4 if positional else 0), 3 * heads * width)
        self.readout = nn.Linear(heads * width, self.size)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def _layout(self, state):
        shifted = state.roll(-self.shift, dims=-2) if self.shift else state
        count = shifted.shape[-2] // self.rows
        covered = count * self.rows
        return shifted, shifted[..., :covered, :].unflatten(-2, (count, self.rows))

    def _extract(self, groups):
        peak = groups.detach().abs().amax(dim=(-2, -1))
        observed = peak > self.radial_inner / math.sqrt(self.rows * self.features)
        safe_peak = torch.where(observed, peak, 1)
        scaled = torch.where(observed[..., None, None], groups / safe_peak[..., None, None], 0)
        length = torch.where(observed, scaled.square().sum(dim=(-2, -1)), 1).sqrt()
        unit = scaled / length[..., None, None]
        radius = torch.where(observed, peak * length, 0)
        frame, diag, entries = [], [], []
        valid = observed
        for i in range(self.rows):
            residual = unit[..., i, :]
            coefficients = []
            for basis in frame:
                contraction = (residual * basis).sum(dim=-1)
                residual = residual - contraction[..., None] * basis
                coefficients.append(contraction)
            for j, basis in enumerate(frame):
                correction = (residual * basis).sum(dim=-1)
                residual = residual - correction[..., None] * basis
                coefficients[j] = coefficients[j] + correction
            pivot = torch.linalg.vector_norm(residual, dim=-1)
            valid = valid & (pivot.detach() > self.pivot_floor)
            diagonal = torch.where(valid, pivot, 1)
            frame.append(torch.where(valid[..., None], residual / diagonal[..., None], 0))
            diag.append(diagonal.log())
            entries.extend((coefficient / diagonal).asinh() for coefficient in coefficients)
        shapes = torch.stack([*(diagonal - diag[-1] for diagonal in diag[:-1]), *entries], dim=-1)
        shapes = torch.where(valid[..., None], shapes, 0)
        frame = torch.where(valid[..., None, None], torch.stack(frame, dim=-2), 0)
        shape_guard = _smoothstep((self.outer - shapes.abs()) / (self.outer - self.inner)).prod(dim=-1)
        radial_guard = _smoothstep((radius - self.radial_inner) / (self.radial_threshold - self.radial_inner))
        guard = radial_guard * shape_guard * valid
        return radius, unit, frame, shapes, guard

    def _root(self, coordinates):
        diagonal = coordinates[..., :self.rows - 1].exp()
        one = torch.ones_like(diagonal[..., :1])
        diagonal = torch.cat((diagonal, one), dim=-1)
        entries = coordinates[..., self.rows - 1:].sinh()
        rows = []
        offset = 0
        for i in range(self.rows):
            diag_i = diagonal[..., i:i + 1]
            lower = diag_i * entries[..., offset:offset + i]
            upper = torch.zeros_like(diagonal[..., i + 1:])
            rows.append(torch.cat((lower, diag_i, upper), dim=-1))
            offset += i
        root = torch.stack(rows, dim=-2)
        length = torch.linalg.vector_norm(root.flatten(-2), dim=-1)
        return root / length[..., None, None], length.log()

    def _controls(self, signature):
        if self.positional:
            signature = torch.cat((signature, two_harmonics(signature)), dim=-1)
        projected = linear(signature, self.project.weight.to(signature).tanh() / math.sqrt(self.project.in_features),
                           self.project.bias.to(signature).tanh()).tanh()
        projected = projected.unflatten(-1, (3, self.heads, self.width))
        query, key, value = (part.transpose(-3, -2) for part in projected.unbind(dim=-3))
        attended = bounded_attention(query, key, value, "linear").transpose(-3, -2).flatten(-2)
        return linear(attended, self.readout.weight.to(signature).tanh() / math.sqrt(self.readout.in_features),
                      self.readout.bias.to(signature).tanh())

    def _radial(self, radius, gain, direction):
        relative = gain / self.radial_transition
        observed = (radius - self.radial_threshold) / self.radial_transition
        if direction == 1:
            fraction = observed.clamp(0, 1)
        else:
            midpoint = 0.5 * (1 + relative)
            left = observed <= midpoint
            distance = torch.where(left, observed, 1 + relative - observed).clamp_min(0)
            progress = (distance / midpoint).clamp(0, 1)
            root = torch.lerp(torch.ones_like(relative), (1 + 2 * relative).square(), progress).sqrt()
            part = 2 * distance / (1 + root)
            fraction = torch.where(left, part, 1 - part)
        ramp = torch.where(fraction <= 0.5, 2 * fraction.square(), 1 - 2 * (1 - fraction).square())
        derivative = 4 * torch.minimum(fraction, 1 - fraction)
        return direction * gain * ramp, direction * torch.log1p(relative * derivative)

    def _transform(self, inputs, direction):
        if inputs.ndim < 2 or inputs.shape[-1] != self.features or not inputs.shape[-2]:
            raise ValueError("expected a nonempty sequence with the configured feature count")
        if not inputs.is_floating_point():
            raise ValueError("the frame chart requires real floating point input")
        if inputs.shape[-2] < self.rows:
            return inputs, inputs.new_zeros(inputs.shape[:-2])
        dtype = inputs.dtype
        state = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        shifted, groups = self._layout(state)
        radius, unit, frame, shapes, guard = self._extract(groups)
        signature = torch.cat((guard[..., None] * frame.flatten(-2), guard[..., None]), dim=-1)
        controls = self._controls(signature).tanh() * guard[..., None]
        radial_gain = self.radial_limit * controls[..., 0]
        radial_move, radial_logdet = self._radial(radius, radial_gain, direction)
        forward_radius = radius if direction == 1 else radius + radial_move
        damping = torch.hypot(forward_radius, torch.ones_like(forward_radius)).reciprocal()
        gain = self.shape_limit * damping[..., None] * controls[..., 1:]
        inside = shapes.abs() < self.inner
        values = torch.where(inside, shapes / self.inner, 0)
        original = values if direction == 1 else _inverse_bump(values, gain / self.inner)
        bump, slope = _bump(original)
        shape_move = torch.where(inside, direction * gain * bump, 0)
        shape_logdet = torch.where(inside, direction * torch.log1p((gain / self.inner) * slope), 0).sum(dim=-1)
        active = guard > 0
        supported_shape = torch.where(active[..., None], shapes, 0)
        original_root, original_size = self._root(supported_shape)
        final_shape = supported_shape + shape_move
        final_root, final_size = self._root(final_shape)
        moved_radius = radius + radial_move
        mapped = groups + radial_move[..., None, None] * unit
        mapped = mapped + moved_radius[..., None, None] * ((final_root - original_root) @ frame)
        mapped = mapped.flatten(-3, -2)
        moved = torch.cat((mapped, shifted[..., mapped.shape[-2]:, :]), dim=-2)
        if self.shift:
            moved = moved.roll(self.shift, dims=-2)
        radial_ratio = radial_move / torch.where(radius > self.radial_inner, radius, 1)
        logdet = (self.rows * self.features - 1) * torch.log1p(radial_ratio) + radial_logdet + shape_logdet
        logdet = logdet + self.features * shape_move[..., :self.rows - 1].sum(dim=-1)
        logdet = logdet - self.rows * self.features * (final_size - original_size)
        change = final_shape[..., self.rows - 1:]
        before = supported_shape[..., self.rows - 1:]
        logdet = logdet + (torch.logaddexp(change, -change) - torch.logaddexp(before, -before)).sum(dim=-1)
        return moved.to(dtype), logdet.sum(dim=-1)

    def forward(self, inputs):
        return self._transform(inputs, 1)

    def inverse(self, outputs):
        return self._transform(outputs, -1)
