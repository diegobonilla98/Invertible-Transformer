import math

import torch
from torch import nn


def bounded_phasors(observations, softening):
    value = observations.float() if observations.dtype in (torch.float16, torch.bfloat16) else observations
    maximum = value.abs().amax(dim=-1, keepdim=True).clamp_min(softening)
    scale = torch.where(maximum > 0, maximum, 1)
    scaled = value / scale
    power = scaled.square().sum(dim=-1, keepdim=True) + (softening / scale).square()
    unit = scaled * torch.where(power > 0, power, 1).rsqrt()
    return torch.complex(*unit.unbind(dim=-1))


def pair_moments(phasors):
    square = phasors.square()
    count = len(square)
    direct = square.mT @ (square / count)
    conjugate = square.mT @ (square.conj() / count)
    return direct, conjugate


def reorder_pairs(phasors, matching):
    values = phasors[:, matching]
    first, second = values.unbind(dim=-1)
    totals = first * second / len(values)
    contrasts = first * second.conj()
    return totals.mT @ contrasts, totals.mT @ contrasts.conj()


@torch.no_grad()
def recover_complementary_pairs(observations, softening=0.15):
    if (observations.ndim != 3 or observations.shape[-1] != 2 or observations.shape[-2] < 6
            or observations.shape[-2] % 2 or len(observations) < 1 or not observations.is_floating_point()
            or not 0 <= softening < math.inf):
        raise ValueError("use a nonempty Cartesian batch with at least three complete complex pairs")
    phasors = bounded_phasors(observations, softening)
    direct, conjugate = pair_moments(phasors)
    score = torch.sqrt(direct.abs().square() + conjugate.abs().square())
    planes = observations.shape[-2]
    pairs = planes // 2
    first, second = torch.triu_indices(planes, planes, offset=1, device=observations.device)
    best = score[first, second].topk(pairs + 1)
    chosen = best.indices[:-1]
    matching = torch.stack((first[chosen], second[chosen]), dim=-1)
    record = {"matching": matching, "layout": None, "pair_score_gap": float(best.values[-2] - best.values[-1])}
    if matching.flatten().unique().numel() != planes:
        return record
    sum_plus, sum_minus = reorder_pairs(phasors, matching)
    cycle_score = torch.sqrt(sum_plus.abs().square() + sum_minus.abs().square())
    cycle_score.fill_diagonal_(0)
    ranking = cycle_score.topk(2, dim=0)
    successor = ranking.indices[0]
    record["successor"] = successor
    record["cycle_score_gap"] = float((ranking.values[0] - ranking.values[1]).min())
    if successor.unique().numel() != pairs:
        return record
    successor_cpu = successor.tolist()
    order = [0]
    for _ in range(pairs - 1):
        order.append(successor_cpu[order[-1]])
    if len(set(order)) != pairs or successor_cpu[order[-1]] != 0:
        return record
    labels = torch.arange(pairs, device=observations.device)
    positive = sum_plus[successor, labels].abs()
    negative = sum_minus[successor, labels].abs()
    lane_sorted = torch.where((positive > negative).unsqueeze(-1), matching.flip(-1), matching)
    record["lane_score_gap"] = float((positive - negative).abs().min())
    record["layout"] = lane_sorted[order].flatten()
    return record


class RecoveredPairChart(nn.Module):
    def __init__(self, layer, layout):
        super().__init__()
        count = layout.numel()
        if layout.ndim != 1 or layout.dtype != torch.long or not torch.equal(layout.sort().values, torch.arange(count, device=layout.device)):
            raise ValueError("layout must be a complete permutation of the complex-plane slots")
        self.layer = layer
        self.register_buffer("layout", layout.detach().clone())
        self.register_buffer("reverse_layout", layout.argsort())

    def _apply_chart(self, states, operation):
        if states.shape[-2:] != (self.layout.numel(), 2):
            raise ValueError("the calibrated layout requires its original plane count")
        moved, logdet = operation(states.index_select(-2, self.layout))
        return moved.index_select(-2, self.reverse_layout), logdet

    def forward(self, states):
        return self._apply_chart(states, self.layer)

    def inverse(self, states):
        return self._apply_chart(states, self.layer.inverse)


def givens_chart(states, angle):
    groups = states.unflatten(-2, (-1, 2))
    first, last = groups.unbind(dim=-2)
    angle = torch.as_tensor(angle, dtype=states.dtype, device=states.device)
    a, b = angle.cos(), angle.sin()
    return torch.stack((a * first + b * last, a * last - b * first), dim=-2).flatten(-3, -2)


@torch.no_grad()
def fit_global_givens_angle(observations, kurtosis_sign=1, eligible_groups=None):
    if kurtosis_sign not in (-1, 1):
        raise ValueError("a nonzero known kurtosis sign is required")
    pairs = observations.double().unflatten(-2, (-1, 2))
    if eligible_groups is not None:
        pairs = pairs[:, eligible_groups]
    if not pairs.numel():
        raise ValueError("at least one eligible raw chart group is required")
    first, second = pairs.unbind(dim=-2)
    contrast = first.square().sum(dim=-1) - second.square().sum(dim=-1)
    exchange = 2 * (first * second).sum(dim=-1)
    second_moment = torch.complex(contrast, exchange).square().mean() * kurtosis_sign
    return -0.25 * second_moment.angle(), second_moment.abs()


class RecoveredGivensPairChart(RecoveredPairChart):
    def __init__(self, layer, layout, angle):
        super().__init__(layer, layout)
        self.angle = nn.Parameter(torch.as_tensor(angle).detach().clone())

    def _apply_chart(self, states, operation):
        mapped, logdet = super()._apply_chart(givens_chart(states, -self.angle), operation)
        return givens_chart(mapped, self.angle), logdet
