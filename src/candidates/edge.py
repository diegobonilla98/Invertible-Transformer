import math

import torch
from torch import nn
from torch.nn import functional as F

from src.candidates.routing import sorted_routing


def butterfly_schedule(tokens):
    if not isinstance(tokens, int) or tokens < 1:
        raise ValueError("tokens must be a positive integer")
    levels = tuple(range((tokens - 1).bit_length()))
    if tokens & (tokens - 1):
        return levels + levels[-2::-1]
    return levels


def butterfly_order(positions, level):
    tokens = positions.numel()
    if level >= (tokens - 1).bit_length():
        return positions
    stride = 1 << level
    full_blocks, remainder = divmod(tokens, 2 * stride)
    overlap = max(remainder - stride, 0)
    edges = positions[:full_blocks * stride + overlap]
    left = (edges // stride) * (2 * stride) + edges % stride
    paired = torch.stack((left, left + stride), dim=-1).flatten()
    unmatched_start = full_blocks * (2 * stride) + overlap
    unmatched_count = remainder - 2 * overlap
    return torch.cat((paired, positions[unmatched_start:unmatched_start + unmatched_count]))


class _EdgeAction(nn.Module):
    def __init__(
        self,
        features,
        heads,
        shift,
        topology,
        partner_feature_shift,
        relative,
        balanced,
        damp_partner,
        route_cutoff,
        butterfly_level=0,
    ):
        super().__init__()
        if features < 2 or heads < 1 or features % (2 * heads):
            raise ValueError("features must be divisible by twice the positive head count")
        if topology not in ("adjacent", "bipartite", "sorted", "butterfly"):
            raise ValueError("topology must be adjacent, bipartite, sorted, or butterfly")
        if not isinstance(butterfly_level, int) or butterfly_level < 0:
            raise ValueError("butterfly_level must be a nonnegative integer")
        if balanced and not relative:
            raise ValueError("balanced phase updates require the relative mode")
        self.features = features
        self.heads = heads
        self.channels = features // (2 * heads)
        self.shift = shift
        self.topology = topology
        self.butterfly_level = butterfly_level
        self.partner_feature_shift = partner_feature_shift
        self.relative = relative
        self.balanced = balanced
        self.damp_partner = not balanced if damp_partner is None else damp_partner
        if topology == "sorted":
            if not math.isfinite(route_cutoff) or route_cutoff <= 0:
                raise ValueError("route_cutoff must be finite and positive")
            weights = torch.zeros(heads, self.channels)
            weights[:, 0] = 1
            self.routing_weights = nn.Parameter(weights)
            self.route_cutoff = route_cutoff

    @staticmethod
    def _multiply(first, second):
        ar, ai = first.unbind(dim=-1)
        br, bi = second.unbind(dim=-1)
        return torch.stack((ar * br - ai * bi, ar * bi + ai * br), dim=-1)

    @staticmethod
    def _conjugate(x):
        real, imaginary = x.unbind(dim=-1)
        return torch.stack((real, -imaginary), dim=-1)

    @staticmethod
    def _scaled_norm(x):
        scale = x.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1)
        normalized = x / scale
        reciprocal = scale.reciprocal()
        inverse_norm = (normalized.square().sum(dim=-1, keepdim=True) + reciprocal.square()).rsqrt()
        return normalized * inverse_norm, reciprocal * inverse_norm

    def _routing(self, blocks):
        normalized, _ = self._scaled_norm(blocks)
        radii = normalized.square().sum(dim=-1)
        keys = (radii * self.routing_weights.to(radii)[:, None, :]).sum(dim=-1)
        return sorted_routing(keys, cutoff=self.route_cutoff / blocks.shape[-3])

    def _matching(self, x, direction, routing=None):
        if routing is not None:
            order = routing.order if direction == 1 else routing.undo
            return x.gather(-3, order[..., None, None].expand(x.shape))
        tokens = x.shape[-3]
        positions = torch.arange(tokens, device=x.device)
        offsets = self.shift + torch.arange(self.heads, device=x.device)[:, None]
        if self.topology == "adjacent":
            order = positions
        elif self.topology == "butterfly":
            order = butterfly_order(positions, self.butterfly_level)
        else:
            pairs = tokens // 2
            order = torch.stack((positions[:pairs] + (tokens + 1) // 2, positions[:pairs]), dim=-1).flatten()
            if tokens % 2:
                order = torch.cat((order, positions[pairs:pairs + 1]))
        order = (order + offsets) % tokens
        if direction == -1:
            order = torch.empty_like(order).scatter(-1, order, positions.expand_as(order))
        return x.gather(-3, order[..., None, None].expand(x.shape))

    def _rotations(self, offset, left_inverse_norm, right_inverse_norm):
        real_offset, imaginary_part = offset.unbind(dim=-1)
        real_part = 1 + real_offset
        denominator = real_part.square() + imaginary_part.square()
        if self.balanced:
            angle = torch.atan2(imaginary_part, real_part)
            left_rate = left_inverse_norm.squeeze(-1)
            right_rate = right_inverse_norm.squeeze(-1)
            rate_sum = left_rate + right_rate
            active_angle = (2 * left_rate / rate_sum) * angle
            source_angle = (-2 * right_rate / rate_sum) * angle
            active = torch.stack((-2 * (0.5 * active_angle).sin().square(), active_angle.sin()), dim=-1)
            source = torch.stack((-2 * (0.5 * source_angle).sin().square(), source_angle.sin()), dim=-1)
            return active, source
        if self.relative:
            norm = denominator.sqrt()
            cosine_delta = -imaginary_part.square() / (norm * (norm + real_part))
            sine = imaginary_part / norm
        else:
            cosine_delta = -2 * imaginary_part.square() / denominator
            sine = -2 * real_part * imaginary_part / denominator
        return torch.stack((cosine_delta, sine), dim=-1), torch.stack((cosine_delta, -sine), dim=-1)

    def _transform(self, inputs, sign):
        if inputs.ndim < 2 or inputs.shape[-1] != self.features or inputs.shape[-2] < 1:
            raise ValueError("expected a nonempty sequence with the configured feature count")
        dtype = inputs.dtype
        x = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        tokens = x.shape[-2]
        pairs = tokens // 2
        if pairs == 0:
            return inputs, x.new_zeros(x.shape[:-2])
        blocks = x.reshape(*x.shape[:-1], self.heads, self.channels, 2).transpose(-4, -3)
        routing = self._routing(blocks) if self.topology == "sorted" else None
        ordered = self._matching(blocks, 1, routing)
        left, right = ordered[..., ::2, :, :], ordered[..., 1::2, :, :]
        if self.partner_feature_shift:
            right = right.roll(shifts=self.partner_feature_shift, dims=-2)
        if tokens % 2:
            right = torch.cat((right, torch.zeros_like(left[..., -1:, :, :])), dim=-3)
        left_normalized, left_inverse_norm = self._scaled_norm(left)
        right_normalized, right_inverse_norm = self._scaled_norm(right)
        statistics = (
            left_normalized.square().sum(dim=-1, keepdim=True),
            right_normalized.square().sum(dim=-1, keepdim=True),
        )
        if not self.balanced:
            statistics = (*statistics, self._multiply(left_normalized, right_normalized))
        description = torch.cat(statistics, dim=-1)
        if routing is not None:
            gate = routing.gate[..., None, None]
            description = description[..., :pairs, :, :] * gate
        context = self._context(description.transpose(-4, -3).flatten(-3))
        if routing is not None:
            context = context * gate
        if self.damp_partner:
            context = context * right_inverse_norm[..., :context.shape[-3], :, :]
        active = (sign * context)[..., :pairs, :, :]
        left_coordinate = (left_normalized * left_inverse_norm)[..., :pairs, :, :]
        if self.relative:
            relative_coordinate = self._multiply(self._conjugate(left_coordinate), right_normalized[..., :pairs, :, :])
            offset = self._multiply(active, relative_coordinate)
        else:
            offset = self._multiply(self._conjugate(active), left_coordinate)
        active_rotation, source_rotation = self._rotations(
            offset, left_inverse_norm[..., :pairs, :, :], right_inverse_norm[..., :pairs, :, :]
        )
        left_part, right_part = left[..., :pairs, :, :], right[..., :pairs, :, :]
        updated_left = left_part + self._multiply(left_part, active_rotation)
        updated_right = right_part + self._multiply(right_part, source_rotation)
        if self.partner_feature_shift:
            updated_right = updated_right.roll(shifts=-self.partner_feature_shift, dims=-2)
        updated = torch.stack((updated_left, updated_right), dim=-3).flatten(-4, -3)
        if tokens % 2:
            updated = torch.cat((updated, left[..., -1:, :, :]), dim=-3)
        y = self._matching(updated, -1, routing).transpose(-4, -3).reshape_as(x)
        squared_offset = offset.square().sum(dim=-1)
        logdet = torch.log1p(-squared_offset) - torch.log1p(2 * offset[..., 0] + squared_offset)
        return y.to(dtype), logdet.sum(dim=(-3, -2, -1))

    def forward(self, x):
        return self._transform(x, 1)

    def inverse(self, y):
        return self._transform(y, -1)


class EdgeAttention(_EdgeAction):
    def __init__(
        self,
        features,
        heads=1,
        width=8,
        shift=0,
        kernel="softmax",
        limit=1.5,
        positional=True,
        damp_partner=None,
        topology="adjacent",
        partner_feature_shift=0,
        relative=False,
        balanced=False,
        route_cutoff=0.25,
        exclude_self=False,
        butterfly_level=0,
    ):
        super().__init__(
            features, heads, shift, topology, partner_feature_shift, relative, balanced, damp_partner, route_cutoff,
            butterfly_level,
        )
        if width < 1:
            raise ValueError("width must be positive")
        if kernel not in ("softmax", "linear", "local", "pool"):
            raise ValueError("kernel must be softmax, linear, local, or pool")
        if not 0 < limit < 2:
            raise ValueError("limit must lie strictly between zero and two")
        self.width = width
        self.kernel = kernel
        self.limit = limit
        self.positional = positional
        self.exclude_self = exclude_self
        conditioning_features = features * (1 if balanced else 2) + (4 if positional else 0)
        self.project = nn.Linear(conditioning_features, 3 * heads * width)
        self.output = nn.Linear(heads * width + conditioning_features, features)
        nn.init.normal_(self.output.weight, std=0.1)
        nn.init.zeros_(self.output.bias)

    def _context(self, inputs):
        edges = inputs.shape[-2]
        if self.positional:
            angle = (2 * math.pi / edges) * (
                torch.arange(edges, device=inputs.device, dtype=inputs.dtype) + 0.5
            )
            clock = torch.stack((angle.sin(), angle.cos(), (2 * angle).sin(), (2 * angle).cos()), dim=-1)
            inputs = torch.cat((inputs, clock.expand(*inputs.shape[:-1], 4)), dim=-1)
        projection = F.linear(inputs, self.project.weight.to(inputs), self.project.bias.to(inputs))
        projection = projection.reshape(*inputs.shape[:-1], 3, self.heads, self.width)
        query, key, value = (part.transpose(-2, -3).tanh() for part in projection.unbind(dim=-3))
        if self.kernel == "softmax":
            if self.exclude_self and edges == 1:
                attended = torch.zeros_like(value)
            else:
                mask = ~torch.eye(edges, dtype=torch.bool, device=inputs.device) if self.exclude_self else None
                attended = F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
        elif self.kernel == "linear":
            if self.exclude_self and edges == 1:
                attended = torch.zeros_like(value)
            else:
                query = query * (0.5 / self.width)
                summary = key.mT @ (value / edges)
                normalization = 1 + query @ key.mean(dim=-2, keepdim=True).mT
                numerator = value.mean(dim=-2, keepdim=True) + query @ summary
                if self.exclude_self:
                    diagonal = (1 + (query * key).sum(dim=-1, keepdim=True)) / edges
                    numerator = numerator - diagonal * value
                    normalization = normalization - diagonal
                attended = numerator / normalization
        elif self.kernel == "local":
            attended = (query + key + value) / 3
        else:
            if self.exclude_self:
                pooled = (value.sum(dim=-2, keepdim=True) - value) / max(edges - 1, 1)
            else:
                pooled = value.mean(dim=-2, keepdim=True)
            attended = (query + key) / 4 + pooled / 2
        attended = attended.transpose(-2, -3).reshape(*inputs.shape[:-1], -1)
        combined = torch.cat((inputs, attended), dim=-1)
        raw = F.linear(combined, self.output.weight.to(inputs), self.output.bias.to(inputs))
        raw = raw.reshape(*inputs.shape[:-1], self.heads, self.channels, 2).transpose(-4, -3)
        bounded, _ = self._scaled_norm(raw)
        return self.limit * bounded


class RelativePhaseOracle(_EdgeAction):
    def __init__(
        self, features, strength=1.65, balanced=True, topology="bipartite", route_cutoff=0.25,
        partner_feature_shift=None,
    ):
        feature_shift = int(topology == "bipartite") if partner_feature_shift is None else partner_feature_shift
        super().__init__(features, 1, 0, topology, feature_shift, True, balanced, False, route_cutoff)
        if not -2 < strength < 2:
            raise ValueError("strength must lie strictly between negative two and two")
        self.strength = strength
        if topology == "sorted":
            weights = self.routing_weights.detach()
            del self.routing_weights
            self.register_buffer("routing_weights", weights)

    def _context(self, inputs):
        shape = (*inputs.shape[:-2], self.heads, inputs.shape[-2], self.channels)
        return torch.stack((inputs.new_full(shape, self.strength), inputs.new_zeros(shape)), dim=-1)
