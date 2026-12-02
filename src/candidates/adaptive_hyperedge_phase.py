import math

import torch
from torch import nn
from torch.nn.functional import linear, pad

from src.candidates.attention_kernel import signed_factor_attention, two_harmonics


def _phasor_product(real, imaginary):
    while real.shape[-1] > 1:
        paired = real.shape[-1] // 2 * 2
        left_r, right_r = real[..., :paired:2], real[..., 1:paired:2]
        left_i, right_i = imaginary[..., :paired:2], imaginary[..., 1:paired:2]
        product_r = left_r * right_r - left_i * right_i
        product_i = left_r * right_i + left_i * right_r
        if paired != real.shape[-1]:
            product_r = torch.cat((product_r, real[..., -1:]), dim=-1)
            product_i = torch.cat((product_i, imaginary[..., -1:]), dim=-1)
        real, imaginary = product_r, product_i
    real, imaginary = real.squeeze(-1), imaginary.squeeze(-1)
    inverse_norm = (real.square() + imaginary.square()).rsqrt()
    return real * inverse_norm, imaginary * inverse_norm


def _plane_statistics(pairs, valid, damping):
    peak = pairs.detach().abs().amax(dim=-1)
    live = valid & (peak > 0)
    safe_peak = torch.where(live, peak, 1)
    scaled = pairs / safe_peak.unsqueeze(-1)
    norm = torch.where(live, scaled.square().sum(dim=-1), 1).sqrt()
    unit_real, unit_imaginary = (scaled / norm.unsqueeze(-1)).unbind(dim=-1)
    unit_real = torch.where(live, unit_real, 1)
    unit_imaginary = torch.where(live, unit_imaginary, 0)

    positive_min = torch.where(live, peak, math.inf).amin(dim=-1, keepdim=True)
    positive_min = torch.where(positive_min.isfinite(), positive_min, 1)
    positive_max = torch.where(live, peak, 0).amax(dim=-1, keepdim=True).clamp_min(1)
    inverse_ratios = (positive_min / torch.where(live, safe_peak, positive_min)) / norm
    inverse_weights = torch.where(live, inverse_ratios.square(), 0)
    total_weight = inverse_weights.sum(dim=-1, keepdim=True)
    normalized_weights = inverse_weights / torch.where(total_weight > 0, total_weight, 1)

    scale = torch.minimum(positive_min.sqrt().clamp_max(1), positive_max.reciprocal())
    scaled_inverse = (scale / safe_peak.sqrt()).square() / norm
    scaled_square = ((scale * safe_peak) * norm).square()
    group_count = valid.sum(dim=-1)
    denominator = scale.squeeze(-1).square()
    tails = torch.where(live, scaled_inverse + scaled_square, 0).sum(dim=-1) / group_count
    guard = denominator / (denominator + damping * tails)
    guard = torch.where((live | ~valid).all(dim=-1), guard, 0)

    energy_scale = safe_peak.clamp_min(1)
    square = ((safe_peak / energy_scale) * norm).square()
    energy = torch.where(live, square / (energy_scale.reciprocal().square() + square), 0)
    return unit_real, unit_imaginary, normalized_weights, guard, energy


class AdaptiveHyperedgePhase(nn.Module):
    def __init__(self, group_size=None, heads=2, width=8, limit=0.85, damping=0.15,
                 positional=False, readout_scale=1.0, signs=None, mean_query=False):
        super().__init__()
        if group_size is not None and (not isinstance(group_size, int) or group_size < 1):
            raise ValueError("group size must be a positive integer or None")
        if heads < 1 or width < 1 or not 0 < limit < 1 or not 0 < damping < math.inf:
            raise ValueError("heads, width and damping must be positive, with an amplitude limit below one")
        if not 0 <= readout_scale < math.inf:
            raise ValueError("readout scale must be finite and nonnegative")
        signs = torch.empty(0) if signs is None else torch.as_tensor(signs)
        if signs.ndim != 1 or not torch.all(signs.abs() == 1):
            raise ValueError("signs must be a one-dimensional sequence of plus or minus ones")
        self.register_buffer("signs", signs.to(dtype=torch.int8))
        self.group_size, self.heads, self.width = group_size, heads, width
        self.limit, self.damping = limit, damping
        self.positional, self.readout_scale, self.mean_query = positional, readout_scale, mean_query
        self.project = nn.Linear(3 + 4 * int(positional), 3 * heads * width)
        self.readout = nn.Linear(heads * width, 2, bias=False)
        self.base = nn.Parameter(torch.zeros(2))
        nn.init.zeros_(self.readout.weight)

    def _layout(self, x):
        if x.ndim < 2 or not x.is_floating_point() or x.shape[-2] < 1 or x.shape[-1] < 2 or x.shape[-1] % 2:
            raise ValueError("expected nonempty real tokens with a positive even feature dimension")
        planes = x.reshape(*x.shape[:-2], -1, 2)
        count = planes.shape[-2]
        width = count if self.group_size is None else min(count, self.group_size)
        groups = (count + width - 1) // width
        padded = groups * width - count
        valid = torch.arange(groups * width, device=x.device).reshape(groups, width) < count
        if self.signs.numel():
            if self.signs.numel() != count:
                raise ValueError("one explicit sign is required per complex plane")
            signs = pad(self.signs.to(x), (0, padded), value=1).reshape(groups, width)
        else:
            signs = (1 - 2 * (torch.arange(width, device=x.device) % 2)).to(x).expand(groups, width)
        return pad(planes, (0, 0, 0, padded)).reshape(*x.shape[:-2], groups, width, 2), valid, signs, count

    def _conditioning(self, energy, valid, signs):
        count = valid.sum(dim=-1)
        descriptor = torch.stack((energy.sum(dim=-1), energy.square().sum(dim=-1),
                                  (energy * signs).sum(dim=-1)), dim=-1) / count.unsqueeze(-1)
        if self.positional:
            descriptor = torch.cat((descriptor, two_harmonics(descriptor)), dim=-1)
        weights = self.project.weight.to(descriptor).tanh() / math.sqrt(self.project.in_features)
        fields = linear(descriptor, weights, self.project.bias.to(descriptor).tanh()).tanh()
        fields = fields.unflatten(-1, (3, self.heads, self.width)).unbind(-3)
        query, key, value = (field.transpose(-3, -2) for field in fields)
        if self.mean_query:
            query = query.mean(dim=-2, keepdim=True).expand_as(query)
        context = signed_factor_attention(query, key, value).transpose(-3, -2).flatten(-2)
        readout_gain = self.readout_scale / math.sqrt(self.readout.in_features)
        raw = linear(context, self.readout.weight.to(context).tanh() * readout_gain) + self.base.to(context)
        scale = raw.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1)
        scaled = raw / scale
        norm = (scale.reciprocal().square() + scaled.square().sum(dim=-1, keepdim=True)).sqrt()
        return scaled / norm

    def radius_guard(self, inputs):
        x = inputs.float() if inputs.dtype in (torch.float16, torch.bfloat16) else inputs
        pairs, valid, _, _ = self._layout(x)
        return _plane_statistics(pairs, valid, self.damping)[3]

    def _transform(self, inputs, direction):
        dtype = inputs.dtype
        x = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        pairs, valid, signs, count = self._layout(x)
        real, imaginary, allocation, guard, energy = _plane_statistics(pairs, valid, self.damping)
        phase_real, phase_imaginary = _phasor_product(real, signs * imaginary)
        amplitude = (direction * self.limit * guard).unsqueeze(-1) * self._conditioning(energy, valid, signs)
        amp_real, amp_imaginary = amplitude.unbind(dim=-1)
        offset_x = amp_real * phase_real + amp_imaginary * phase_imaginary
        offset_y = amp_real * phase_imaginary - amp_imaginary * phase_real
        angle = -2 * torch.atan2(offset_y, 1 + offset_x).unsqueeze(-1) * signs * allocation
        sine = angle.sin()
        cosine_delta = -2 * (0.5 * angle).sin().square()
        left, right = pairs.unbind(dim=-1)
        out_left = left + (cosine_delta * left - sine * right)
        out_right = right + (sine * left + cosine_delta * right)
        output = torch.stack((out_left, out_right), dim=-1).flatten(-3, -2)[..., :count, :].reshape_as(x)
        power = amplitude.square().sum(dim=-1)
        logdet = (torch.log1p(-power) - torch.log1p(2 * offset_x + power)).sum(dim=-1)
        return output.to(dtype), logdet

    def forward(self, x):
        return self._transform(x, 1)

    def inverse(self, y):
        return self._transform(y, -1)
