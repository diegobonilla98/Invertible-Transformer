import math

import torch
from torch import nn

from src.architectures.fit import FeatureTransport, SequenceFlow
from src.candidates.grouped_quadratic_fibre import quadratic_spline_displacement
from src.candidates.paired_token_rotation import PairedTokenRotation
from src.candidates.weighted_paired_rotation import WeightedPairedRotation


LOG_DOT_LIPSCHITZ = (5 / 3) * (4 - 2 * math.sqrt(3))
ATTENTION_LIPSCHITZ = math.sqrt(3 + 4 * LOG_DOT_LIPSCHITZ**2)


def reciprocal_absolute_norm(weight, like, bound):
    weight = weight.to(like)
    scale = weight.detach().abs().amax().clamp_min(1)
    reciprocal = scale.reciprocal()
    reduced = weight / scale
    if bound == "schatten4":
        gram = reduced.mT @ reduced if reduced.shape[-2] >= reduced.shape[-1] else reduced @ reduced.mT
        return reciprocal * (gram.square().sum() + reciprocal.pow(4)).pow(-0.25)
    return reciprocal * (reduced.square().sum() + reciprocal.square()).rsqrt()


def spectral_upper_bound(weight, bound):
    scale = weight.detach().abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1)
    normalized = weight / scale
    scale = scale.squeeze(-1).squeeze(-1)
    if bound == "schatten4":
        gram = normalized.mT @ normalized if weight.shape[-2] >= weight.shape[-1] else normalized @ normalized.mT
        return scale * (gram.square().sum(dim=(-2, -1)) + (1e-3 / scale).pow(4)).pow(0.25)
    return scale * (normalized.square().sum(dim=(-2, -1)) + (1e-3 / scale).square()).sqrt()


class BudgetedPairedRotation(PairedTokenRotation):
    def __init__(self, features, log_budget, heads, width, level, positional, weight_bound="frobenius"):
        super().__init__(features, heads=heads, width=width, level=level, kernel="linear", positional=positional)
        if not math.isfinite(log_budget) or log_budget <= 0:
            raise ValueError("the context budget must be positive and finite")
        if weight_bound not in ("frobenius", "schatten4"):
            raise ValueError("the weight bound must be frobenius or schatten4")
        self.log_budget = log_budget
        self.weight_bound = weight_bound

    def _context_scale(self, like):
        reciprocal = reciprocal_absolute_norm(self.project.weight, like, self.weight_bound) * reciprocal_absolute_norm(
            self.output.weight, like, self.weight_bound
        )
        radial_margin = 2 / (3 * math.sqrt(3))
        return (2 * self.log_budget) * reciprocal / (radial_margin * reciprocal + ATTENTION_LIPSCHITZ)


class BudgetedWeightedPairedRotation(WeightedPairedRotation):
    def __init__(self, features, log_budget, heads, width, level, positional, weight_bound, floor,
                 certificate="standard", exact_log_shear=False):
        super().__init__(features, heads, width, level, positional, floor=floor, virtual_floor=True)
        if not math.isfinite(log_budget) or log_budget <= 0:
            raise ValueError("the context budget must be positive and finite")
        if weight_bound not in ("frobenius", "schatten4"):
            raise ValueError("the weight bound must be frobenius or schatten4")
        if certificate not in ("standard", "centered", "headwise"):
            raise ValueError("the certificate must be standard, centered or headwise")
        self.log_budget = log_budget
        self.weight_bound = weight_bound
        self.certificate = certificate
        self.exact_log_shear = exact_log_shear
        self.shear_budget = 2 * math.sinh(min(32, log_budget)) if exact_log_shear else 2 * log_budget
        self.weighted_lipschitz = math.sqrt(LOG_DOT_LIPSCHITZ**2 / 4 +
                                            3 * (heads + floor) * (LOG_DOT_LIPSCHITZ**2 + 1))
        self.mass_lipschitz = 2 * math.sqrt(3 * heads * width)
        critical = (2 - heads + math.sqrt(heads * heads - heads + 1)) / 3
        self.source_mass_derivative = (heads - 1 + critical) * critical * (1 - critical)
        self.source_derivative_bound = math.sqrt(12 * self.source_mass_derivative)

    def _context_scale(self, like):
        projection = reciprocal_absolute_norm(self.project.weight, like, self.weight_bound)
        readout = reciprocal_absolute_norm(self.output.weight, like, self.weight_bound)
        product = projection * readout
        denominator = self.weighted_lipschitz + self.mass_lipschitz * projection + 0.5 * product
        scale = self.shear_budget * product / denominator
        if self.certificate != "standard":
            bound = self._centered_bound(like)
            if self.certificate == "headwise":
                bound = torch.minimum(bound, self._headwise_bound(like))
            scale = torch.maximum(scale, self.shear_budget / bound.clamp_min(1e-8))
        return scale.clamp_max(4) if self.exact_log_shear else scale

    def _centered_bound(self, like):
        project = self.project.weight.to(like).reshape(3, self.heads, self.width, -1)
        descriptors = project[..., :self.features]
        value_radius = math.sqrt(self.heads) * spectral_upper_bound(descriptors[2], self.weight_bound)
        if self.positional:
            value_radius = value_radius + math.sqrt(2) * spectral_upper_bound(
                project[2, ..., self.features:], self.weight_bound
            )
        value_radius = value_radius.clamp_max(math.sqrt(self.width))
        score_bound = (LOG_DOT_LIPSCHITZ / math.sqrt(self.width)) * value_radius.max()
        coefficients = torch.stack((score_bound / 2, self.source_derivative_bound * score_bound,
                                    score_bound.new_tensor(self.source_derivative_bound)))
        blocks = descriptors.flatten(1, 2)
        separated = (coefficients * spectral_upper_bound(blocks, self.weight_bound)).sum()
        joint = coefficients.norm() * spectral_upper_bound(blocks.flatten(0, 1), self.weight_bound)
        mass = (2 * math.sqrt(3)) * value_radius.norm()
        readout = spectral_upper_bound(self.output.weight.to(like), self.weight_bound)
        return torch.hypot(readout * (torch.minimum(separated, joint) + mass), readout.new_tensor(0.5))

    def _headwise_bound(self, like):
        project = self.project.weight.to(like).reshape(3, self.heads, self.width, -1)
        bias = self.project.bias.to(like).reshape(3, self.heads, self.width)
        descriptors = project[..., :self.features]
        norms = spectral_upper_bound(descriptors, self.weight_bound)
        radius = math.sqrt(self.heads) * norms
        keys = descriptors[1].reshape(self.heads, self.width, self.heads, self.features // self.heads)
        key_low = keys.amin(dim=-1).clamp_max(0).sum(dim=-1) + bias[1]
        key_high = keys.amax(dim=-1).clamp_min(0).sum(dim=-1) + bias[1]
        value_position = 0
        if self.positional:
            position_weights = project[..., self.features:]
            position_norms = spectral_upper_bound(position_weights, self.weight_bound)
            position_row_radius = math.sqrt(2) * position_weights[1].norm(dim=-1)
            key_low = key_low - position_row_radius
            key_high = key_high + position_row_radius
            radius = radius + math.sqrt(2) * position_norms
            value_position = position_norms[2]
        score_ratio = ((1 + 0.5 * key_high.tanh()) / (1 + 0.5 * key_low.tanh())).amax(dim=-1).clamp_max(3)
        gamma = radius[2].clamp_max(math.sqrt(self.width))
        if self.width == 1:
            query_lipschitz = torch.zeros_like(gamma)
        else:
            centered_query = (5 / (3 * math.sqrt(self.width))) * radius[1]
            query_lipschitz = centered_query.clamp_max(LOG_DOT_LIPSCHITZ)
        tau = 2 * (score_ratio * self.source_mass_derivative).sqrt()
        mass = torch.minimum(2 * score_ratio.sqrt() * gamma,
                             math.sqrt(self.heads) * score_ratio * norms[2] +
                             (8 * score_ratio).sqrt() * value_position)
        attention_bounds = (0.5 * query_lipschitz * gamma * norms[0] +
                            tau * LOG_DOT_LIPSCHITZ * gamma * norms[1]) / math.sqrt(self.width) + tau * norms[2] + mass
        weights = self.output.weight.to(like)
        contextual = spectral_upper_bound(weights, self.weight_bound) * attention_bounds.norm()
        value_anchor = bias[2].tanh().flatten()
        center = weights @ value_anchor + self.output.bias.to(like)
        displacement = radius[2].clamp_max(2 * math.sqrt(self.width)).norm()
        gain = (center.abs() + weights.norm(dim=-1) * displacement).amax().tanh()
        combined = torch.hypot(contextual, 0.5 * (2 - gain.square()).rsqrt())
        return torch.minimum(combined, contextual + 0.5 * gain)


class BudgetedFeatureTransport(FeatureTransport):
    def __init__(self, features, affine_budget, spline_budget, bins, bound, zero_anchor=False):
        super().__init__(features)
        del self.shape
        if bins < 3 or not math.isfinite(bound) or bound <= 0:
            raise ValueError("a nontrivial bounded spline needs at least three bins and a positive finite bound")
        if not math.isfinite(affine_budget) or affine_budget <= 0 or not math.isfinite(spline_budget) or spline_budget <= 0:
            raise ValueError("positive finite affine and spline budgets are required")
        deviation = -math.expm1(-spline_budget)
        if deviation >= 1:
            raise ValueError("the scalar slope deviation must be representably below one")
        self.affine_budget = affine_budget
        self.spline_deviation = deviation
        self.bound = bound
        self.slope_logits = nn.Parameter(torch.zeros(features, bins - 1))
        if zero_anchor:
            self.register_parameter("bias", None)
        self.zero_anchor = zero_anchor

    def _feature_scale(self, x):
        return self.affine_budget * super()._feature_scale(x)

    def _feature_bias(self, x):
        if self.zero_anchor:
            return x.new_zeros(self.slope_logits.shape[-2])
        return super()._feature_bias(x)

    def _warp(self, x, direction):
        table = self.slope_logits.to(x)
        offset = None
        if self.zero_anchor:
            zero = table.new_zeros(table.shape[:-1])
            delta, _ = quadratic_spline_displacement(zero, table, 1, self.bound, self.spline_deviation, 1)
            offset = delta[..., 0]
        state = x if direction == 1 or offset is None else x + offset
        logits = table.expand(*state.shape, table.shape[-1])
        delta, logdet = quadratic_spline_displacement(state, logits, 1, self.bound, self.spline_deviation, direction)
        mapped = state + delta[..., 0]
        if direction == 1 and offset is not None:
            mapped = mapped - offset
        return mapped, logdet.sum(dim=(-3, -2, -1))


class BudgetedSequenceFlow(SequenceFlow):
    def __init__(self, features, depth, total_log_budget, heads=2, width=8, bins=8, bound=3.0, positional=True,
                 weight_bound="frobenius", source_floor=None, budget_weights=None,
                 weighted_certificate="standard", exact_log_shear=False):
        if depth < 1 or not math.isfinite(total_log_budget) or total_log_budget <= 0:
            raise ValueError("a positive depth and positive finite log budget are required")
        if source_floor is None and (weighted_certificate != "standard" or exact_log_shear):
            raise ValueError("these certificate options require virtual source masses")
        if budget_weights is None:
            affine_budget = spline_budget = context_budget = total_log_budget / (3 * depth)
        else:
            if len(budget_weights) != 3 or any(not math.isfinite(value) or value <= 0 for value in budget_weights):
                raise ValueError("three positive finite weights are required for affine, spline and context budgets")
            allocation = total_log_budget / (depth * math.fsum(budget_weights))
            affine_budget, spline_budget, context_budget = (value * allocation for value in budget_weights)
        levels = iter(range(depth))

        def mixer_factory():
            level = next(levels)
            if source_floor is None:
                return BudgetedPairedRotation(features, context_budget, heads, width, level, positional, weight_bound)
            return BudgetedWeightedPairedRotation(
                features, context_budget, heads, width, level, positional, weight_bound, source_floor,
                certificate=weighted_certificate, exact_log_shear=exact_log_shear,
            )

        def feature_factory(channels):
            return BudgetedFeatureTransport(channels, affine_budget, spline_budget, bins, bound,
                                            zero_anchor=source_floor is not None)

        super().__init__(features, mixer_factory, depth, feature_factory=feature_factory)
        self.total_log_budget = total_log_budget
