import math

import torch
from torch import nn
from torch.nn.functional import linear, pad

from src.candidates.adaptive_hyperedge_phase import _phasor_product
from src.candidates.attention_kernel import signed_factor_attention, two_harmonics


def _walsh(values):
    stride = 1
    width = values.shape[-1]
    while stride < width:
        shape = (width // (2 * stride), 2, stride)
        left, right = values.unflatten(-1, shape).unbind(-2)
        values = torch.stack((left + right, left - right), dim=-2).flatten(-3)
        stride *= 2
    return values


def _walsh_product(real, imaginary):
    stride = 1
    width = real.shape[-1]
    while stride < width:
        shape = (width // (2 * stride), 2, stride)
        left_r, right_r = real.unflatten(-1, shape).unbind(-2)
        left_i, right_i = imaginary.unflatten(-1, shape).unbind(-2)
        real = torch.stack((left_r * right_r - left_i * right_i, left_r * right_r + left_i * right_i),
                           dim=-2).flatten(-3)
        imaginary = torch.stack((left_i * right_r + left_r * right_i, left_i * right_r - left_r * right_i),
                                dim=-2).flatten(-3)
        stride *= 2
    scale = (real.square() + imaginary.square()).rsqrt()
    return real * scale, imaginary * scale


def _subgroup_statistics(planes, valid, damping):
    peak = planes.detach().abs().amax(dim=-1)
    live = valid & (peak > 0)
    safe_peak = torch.where(live, peak, 1)
    scaled = planes / safe_peak.unsqueeze(-1)
    norm = torch.where(live, scaled.square().sum(dim=-1), 1).sqrt()
    real, imaginary = (scaled / norm.unsqueeze(-1)).unbind(dim=-1)
    real, imaginary = torch.where(live, real, 1), torch.where(live, imaginary, 0)

    positive_min = torch.where(live, peak, math.inf).amin(dim=-1, keepdim=True)
    subgroup_min = torch.where(positive_min.isfinite(), positive_min, 1)
    inverse = (subgroup_min / torch.where(live, safe_peak, subgroup_min)) / norm
    inverse_square = torch.where(live, inverse.square(), 0)
    weight_sum = inverse_square.sum(dim=-1, keepdim=True)
    safe_sum = torch.where(weight_sum > 0, weight_sum, 1)
    weights = inverse_square / safe_sum
    log_masses = safe_sum.squeeze(-1).log() - 2 * subgroup_min.squeeze(-1).log()
    centered_log_masses = log_masses - log_masses.detach().mean(dim=-1, keepdim=True)
    log_chi = math.log(planes.shape[-3]) - 0.5 * (centered_log_masses.logsumexp(dim=-1)
                                                   + (-centered_log_masses).logsumexp(dim=-1))
    chi = log_chi.exp()

    global_min = positive_min.amin(dim=-2, keepdim=True)
    global_min = torch.where(global_min.isfinite(), global_min, 1)
    global_max = torch.where(live, peak, 0).amax(dim=(-2, -1), keepdim=True).clamp_min(1)
    scale = torch.minimum(global_min.sqrt().clamp_max(1), global_max.reciprocal())
    scaled_inverse = (scale / safe_peak.sqrt()).square() / norm
    scaled_square = ((scale * safe_peak) * norm).square()
    tails = torch.where(live, scaled_inverse + scaled_square, 0).sum(dim=(-2, -1)) / valid.sum()
    seed = scale.squeeze(-1).squeeze(-1).square()
    guard = seed / (seed + damping * tails)
    guard = torch.where((live | ~valid).all(dim=(-2, -1)), guard, 0)

    energy_scale = safe_peak.clamp_min(1)
    square = ((safe_peak / energy_scale) * norm).square()
    energy = torch.where(live, square / (energy_scale.reciprocal().square() + square), 0)
    return real, imaginary, weights, guard, chi, energy


class AdaptiveHadamardHyperedge(nn.Module):
    def __init__(self, heads=2, width=8, limit=0.85, damping=0.15,
                 positional=False, readout_scale=1.0, signs=None, mean_query=False):
        super().__init__()
        if heads not in (2, 4) or width < 1:
            raise ValueError("use two or four heads and a positive attention width")
        if not 0 < limit < 1 or not 0 < damping < math.inf or not 0 <= readout_scale < math.inf:
            raise ValueError("use amplitude limit below one, positive damping and nonnegative readout scale")
        signs = torch.empty(0) if signs is None else torch.as_tensor(signs)
        if signs.ndim != 1 or not torch.all(signs.abs() == 1):
            raise ValueError("signs must be a one-dimensional sequence of plus or minus ones")
        self.register_buffer("signs", signs.to(dtype=torch.int8))
        self.heads, self.width, self.limit, self.damping = heads, width, limit, damping
        self.positional, self.readout_scale, self.mean_query = positional, readout_scale, mean_query
        self.project = nn.Linear(3 + 4 * int(positional), 3 * width)
        self.readout = nn.Linear(width, 2, bias=False)
        self.base = nn.Parameter(torch.zeros(heads, 2))
        nn.init.zeros_(self.readout.weight)

    def _layout(self, x):
        if x.ndim < 2 or not x.is_floating_point() or x.shape[-2] < 1 or x.shape[-1] < 2 or x.shape[-1] % 2:
            raise ValueError("expected nonempty real tokens with a positive even feature dimension")
        planes = x.reshape(*x.shape[:-2], -1, 2)
        count = planes.shape[-2]
        if count < self.heads:
            raise ValueError("the number of complex planes must be at least the head count")
        chunk = (count + self.heads - 1) // self.heads
        total = chunk * self.heads
        padded = total - count
        positions = torch.arange(total, device=x.device)
        valid = (positions < count).reshape(chunk, self.heads).mT
        if self.signs.numel():
            if self.signs.numel() != count:
                raise ValueError("one explicit sign is required per complex plane")
            signs = pad(self.signs.to(x), (0, padded), value=1)
        else:
            signs = (1 - 2 * (positions % 2)).to(x)
        signs = signs.reshape(chunk, self.heads).mT
        groups = pad(planes, (0, 0, 0, padded)).reshape(*x.shape[:-2], chunk, self.heads, 2).transpose(-3, -2)
        return groups, valid, signs, count

    def _conditioning(self, energy, valid, signs):
        count = valid.sum(dim=-1)
        descriptor = torch.stack((energy.sum(dim=-1), energy.square().sum(dim=-1),
                                  (energy * signs).sum(dim=-1)), dim=-1) / count.unsqueeze(-1)
        if self.positional:
            descriptor = torch.cat((descriptor, two_harmonics(descriptor)), dim=-1)
        weights = self.project.weight.to(descriptor).tanh() / math.sqrt(self.project.in_features)
        fields = linear(descriptor, weights, self.project.bias.to(descriptor).tanh()).tanh()
        query, key, value = fields.unflatten(-1, (3, self.width)).unbind(-2)
        if self.mean_query:
            query = query.mean(dim=-2, keepdim=True).expand_as(query)
        context = signed_factor_attention(query, key, value)
        readout_gain = self.readout_scale / math.sqrt(self.width)
        raw = linear(context, self.readout.weight.to(context).tanh() * readout_gain) + self.base.to(context)
        scale = raw.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1)
        scaled = raw / scale
        norm = (scale.reciprocal().square() + scaled.square().sum(dim=-1, keepdim=True)).sqrt()
        return scaled / norm

    def radius_guards(self, inputs):
        x = inputs.float() if inputs.dtype in (torch.float16, torch.bfloat16) else inputs
        planes, valid, _, _ = self._layout(x)
        return _subgroup_statistics(planes, valid, self.damping)[3:5]

    def _transform(self, inputs, direction):
        dtype = inputs.dtype
        x = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        planes, valid, signs, count = self._layout(x)
        real, imaginary, weights, guard, chi, energy = _subgroup_statistics(planes, valid, self.damping)
        sub_real, sub_imaginary = _phasor_product(real, signs * imaginary)
        phase_real, phase_imaginary = _walsh_product(sub_real, sub_imaginary)
        amplitude = (direction * self.limit * guard * chi)[..., None, None] * self._conditioning(energy, valid, signs)
        amp_real, amp_imaginary = amplitude.unbind(dim=-1)
        offset_x = amp_real * phase_real + amp_imaginary * phase_imaginary
        offset_y = amp_real * phase_imaginary - amp_imaginary * phase_real
        head_rotation = -2 * torch.atan2(offset_y, 1 + offset_x)
        phase_rotation = (_walsh(head_rotation) / self.heads).unsqueeze(-1) * signs * weights
        sine = phase_rotation.sin()
        cosine_delta = -2 * (0.5 * phase_rotation).sin().square()
        left, right = planes.unbind(dim=-1)
        out_left = left + (cosine_delta * left - sine * right)
        out_right = right + (sine * left + cosine_delta * right)
        output = torch.stack((out_left, out_right), dim=-1).transpose(-3, -2).flatten(-3, -2)
        power = amplitude.square().sum(dim=-1)
        logdet = (torch.log1p(-power) - torch.log1p(2 * offset_x + power)).sum(dim=-1)
        return output[..., :count, :].reshape_as(x).to(dtype), logdet

    def forward(self, x):
        return self._transform(x, 1)

    def inverse(self, y):
        return self._transform(y, -1)
