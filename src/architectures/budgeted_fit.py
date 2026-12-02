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
    def __init__(self, features, log_budget, heads, width, level, positional, weight_bound, floor):
        super().__init__(features, heads, width, level, positional, floor=floor, virtual_floor=True)
        if not math.isfinite(log_budget) or log_budget <= 0:
            raise ValueError("the context budget must be positive and finite")
        if weight_bound not in ("frobenius", "schatten4"):
            raise ValueError("the weight bound must be frobenius or schatten4")
        self.log_budget = log_budget
        self.weight_bound = weight_bound
        self.weighted_lipschitz = math.sqrt(LOG_DOT_LIPSCHITZ**2 / 4 +
                                            3 * (heads + floor) * (LOG_DOT_LIPSCHITZ**2 + 1))
        self.mass_lipschitz = 2 * math.sqrt(3 * heads * width)

    def _context_scale(self, like):
        projection = reciprocal_absolute_norm(self.project.weight, like, self.weight_bound)
        readout = reciprocal_absolute_norm(self.output.weight, like, self.weight_bound)
        product = projection * readout
        denominator = self.weighted_lipschitz + self.mass_lipschitz * projection + 0.5 * product
        return (2 * self.log_budget) * product / denominator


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
                 weight_bound="frobenius", source_floor=None):
        if depth < 1 or not math.isfinite(total_log_budget) or total_log_budget <= 0:
            raise ValueError("a positive depth and positive finite log budget are required")
        budget = total_log_budget / (3 * depth)
        levels = iter(range(depth))

        def mixer_factory():
            level = next(levels)
            if source_floor is None:
                return BudgetedPairedRotation(features, budget, heads, width, level, positional, weight_bound)
            return BudgetedWeightedPairedRotation(
                features, budget, heads, width, level, positional, weight_bound, source_floor
            )

        def feature_factory(channels):
            return BudgetedFeatureTransport(channels, budget, budget, bins, bound, zero_anchor=source_floor is not None)

        super().__init__(features, mixer_factory, depth, feature_factory=feature_factory)
        self.total_log_budget = total_log_budget
