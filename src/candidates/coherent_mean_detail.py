import math

import torch
from torch import nn
from torch.nn.functional import linear

from src.candidates.attention_kernel import two_harmonics
from src.candidates.monomial_fibre import _complex_product, _conjugate, _remote_attention, _step


ROOT_HALF = 1 / math.sqrt(2)


def _detail_geometry(detail):
    scale = detail.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1)
    reduced = detail / scale
    half_norm = .5 * reduced.square().sum(dim=-1)
    reciprocal = scale.squeeze(-1).reciprocal()
    square = reciprocal.square()
    denominator = half_norm + square
    compact = half_norm / denominator
    inverse = square / denominator
    softened = reduced * (reciprocal / (2 * half_norm + square))[..., None]
    return compact, inverse, softened


def _angle_increment(detail, center, softened, direction):
    product = direction * _complex_product(center, _conjugate(softened))
    real, imaginary = product.unbind(dim=-1)
    modulus = real.square() + imaginary.square()
    change = 2 * real + modulus
    denominator = 1 + change
    sine = 2 * (1 + real) * imaginary / denominator
    cosine_change = -2 * imaginary.square() / denominator
    x, y = detail.unbind(dim=-1)
    increment = torch.stack((cosine_change * x - sine * y, sine * x + cosine_change * y), dim=-1)
    return increment, torch.log1p(-modulus) - torch.log1p(change)


def _detail_update(detail, compact, inverse, softened, strength, center, direction):
    if direction == 1:
        original_compact, original_inverse = compact, inverse
        image_inverse = inverse / (1 + strength * compact * inverse)
    else:
        image_inverse = inverse
        linear_term = 1 + strength * image_inverse
        discriminant = linear_term.square() - 4 * strength * image_inverse * compact
        original_compact = 2 * compact / (linear_term + discriminant.sqrt())
        original_inverse = image_inverse / (1 - strength * original_compact * image_inverse)
    radial_ratio = (.5 * direction * (strength * original_inverse).log1p()).expm1()
    radial_logdet = direction * (strength * original_inverse.square()).log1p()
    forward_compact_change = strength * original_compact * original_inverse * image_inverse
    if direction == 1:
        radial_change = detail * radial_ratio[..., None]
        radial_detail = detail + radial_change
        angle_change, angular_logdet = _angle_increment(radial_detail, center, _detail_geometry(radial_detail)[2], 1)
    else:
        angle_change, angular_logdet = _angle_increment(detail, center, softened, -1)
        radial_change = (detail + angle_change) * radial_ratio[..., None]
    return (radial_change + angle_change, radial_logdet + angular_logdet, original_compact,
            original_inverse, image_inverse, forward_compact_change)


class CoherentMeanDetailTransport(nn.Module):
    def __init__(self, *, beta=.55, heads=2, width=7, radial_limit=.8, angular_limit=.8, q_bounds=(1.5, 3.),
                 value_kind="signed", shift=0):
        super().__init__()
        if not (math.isfinite(beta) and beta >= -1 and 0 < radial_limit < 1 and 0 < angular_limit < math.sqrt(2)):
            raise ValueError("use bounded beta, radial strength and angular center")
        if not (0 < q_bounds[0] < q_bounds[1] < math.inf and heads >= 1 and width >= 1 and isinstance(shift, int)):
            raise ValueError("use positive attention dimensions, increasing finite q bounds and integer shift")
        if value_kind not in ("signed", "axis", "local"):
            raise ValueError("use signed, axis or local remote values")
        self.beta, self.heads, self.width = beta, heads, width
        self.radial_limit, self.angular_limit, self.q_bounds = radial_limit, angular_limit, q_bounds
        self.value_kind, self.shift = value_kind, shift
        self.query_key = nn.Linear(5, 2 * heads * width)
        self.value = nn.Linear(7, heads * width)
        self.local = nn.Linear(7, 3)
        self.remote = nn.Linear(heads * width, 3, bias=False)
        nn.init.zeros_(self.local.weight)
        nn.init.zeros_(self.local.bias)
        nn.init.zeros_(self.remote.weight)

    @staticmethod
    def _project(x, layer):
        weight = layer.weight.to(x).tanh() / math.sqrt(layer.in_features)
        bias = layer.bias.to(x).tanh() if layer.bias is not None else None
        return linear(x, weight, bias)

    def _signature(self, mean, scale):
        inner, outer = self.q_bounds
        eligible = mean.detach().abs().amax(dim=-1) * scale.detach() < outer
        product = torch.where(eligible[..., None], mean, 0) * scale[..., None]
        magnitude_sq = product.square().sum(dim=-1)
        window = _step((outer**2 - magnitude_sq) / (outer**2 - inner**2))
        window = torch.where(eligible, window, 0)
        return product, product * (window * (1 + magnitude_sq).rsqrt())[..., None], window

    def _parameters_at(self, signature):
        magnitude_sq = signature.square().sum(dim=-1, keepdim=True)
        routing = torch.cat((magnitude_sq, two_harmonics(signature)), dim=-1)
        local = torch.cat((signature, routing), dim=-1)
        values = signature if self.value_kind != "axis" else _complex_product(signature, signature)
        query_key = self._project(routing, self.query_key).tanh().unflatten(-1, (2, self.heads, self.width))
        query, key = (part.transpose(-3, -2) for part in query_key.unbind(-3))
        value = self._project(torch.cat((values, routing), dim=-1), self.value).tanh()
        value = value.unflatten(-1, (self.heads, self.width)).transpose(-3, -2)
        context = _remote_attention(query, key, value).transpose(-3, -2).flatten(-2)
        if self.value_kind == "local":
            context = context * 0
        return self._project(local, self.local) + 2 * self._project(context, self.remote)

    def _pair_updates(self, z, w, direction):
        mean = ROOT_HALF * z + ROOT_HALF * w
        detail = ROOT_HALF * z - ROOT_HALF * w
        compact, inverse, softened = _detail_geometry(detail)
        product, signature, window = self._signature(mean, inverse + (1 + self.beta) * compact)
        parameters = self._parameters_at(signature).tanh()
        strength = self.radial_limit * window * parameters[..., 0]
        center = (self.angular_limit * window)[..., None] * parameters[..., 1:]
        detail_change, logdet, old_compact, old_inverse, new_inverse, compact_change = _detail_update(
            detail, compact, inverse, softened, strength, center, direction)
        new_compact = old_compact + compact_change
        if self.beta == -1:
            p_old, p_new = 1., 1.
        else:
            p_old = old_inverse / (old_inverse + (1 + self.beta) * old_compact)
            p_new = new_inverse / (new_inverse + (1 + self.beta) * new_compact)
        p_output = p_new if direction == 1 else p_old
        mean_coefficient = -direction * self.beta * strength * old_compact
        mean_change = product * (mean_coefficient * p_old * p_new)[..., None]
        log_mean_ratio = torch.log1p(mean_coefficient * inverse * p_output)
        return (z + ROOT_HALF * (mean_change + detail_change), w + ROOT_HALF * (mean_change - detail_change),
                logdet + 2 * log_mean_ratio)

    def _transform(self, inputs, direction):
        if inputs.ndim < 2 or inputs.shape[-1] != 2 or not inputs.shape[-2] or not inputs.is_floating_point():
            raise ValueError("expected a nonempty sequence of real two-coordinate vectors")
        dtype = inputs.dtype
        state = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        count = state.shape[-2]
        paired = count - count % 2
        if paired == 0:
            return inputs, state.new_zeros(inputs.shape[:-2])
        shifted = state.roll(-self.shift, dims=-2) if self.shift else state
        z, w = shifted[..., :paired, :].unflatten(-2, (paired // 2, 2)).unbind(-2)
        z, w, logdet = self._pair_updates(z, w, direction)
        mapped = torch.stack((z, w), dim=-2).flatten(-3, -2)
        if paired != count:
            mapped = torch.cat((mapped, shifted[..., -1:, :]), dim=-2)
        if self.shift:
            mapped = mapped.roll(self.shift, dims=-2)
        return mapped.to(dtype), logdet.sum(dim=-1)

    def forward(self, inputs):
        return self._transform(inputs, 1)

    def inverse(self, outputs):
        return self._transform(outputs, -1)
