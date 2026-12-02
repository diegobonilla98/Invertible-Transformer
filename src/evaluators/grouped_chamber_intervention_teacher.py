import math

import torch
from torch.nn import functional as F

from src.evaluators.grouped_chamber_teacher import IndependentChamberTeacher


KEY = (0.51, -0.47, 0.58, 0.41)
BASE_ANGLE = 1.0
ANGLE_AMPLITUDE = 1.45
SCORE_COUPLING = 0.88


def reference_frame(like):
    unit = F.normalize(like.new_tensor(KEY), dim=0)
    u = unit[1:]
    lower = torch.eye(3, dtype=like.dtype, device=like.device) - (u[:, None] * u[None, :]) / (1 + unit[0])
    return torch.cat((torch.cat((unit[0:1], -u))[None], torch.cat((u[:, None], lower), dim=-1)), dim=-2)


class CovarianceSwitchTeacher:
    def __init__(self, amplitude=ANGLE_AMPLITUDE):
        self.amplitude = amplitude
        self.geometry = IndependentChamberTeacher(key=KEY)

    def _transform(self, inputs, direction):
        frame = reference_frame(inputs)
        geometries = []
        energies = []
        for group in inputs.split(4, dim=-2):
            chart, projection, collar, route = self.geometry._chart_group(group, frame)
            donor = torch.take_along_dim(chart, route.partner[..., None], dim=-2)
            pair_energy = chart.square() + donor.square()
            energy_total = pair_energy.sum(dim=-1)
            signature = pair_energy * collar[..., None, None] / (1 + energy_total[..., None])
            energies.append(signature)
            geometries.append((group, chart, projection, collar, route, donor))
        t0, t1, t2, t3 = torch.cat(energies, dim=-2).unbind(-1)
        query = (7 * (t1 - t2)).tanh()
        key = (6 * (t1 - t2)).tanh()
        value = (7 * (t3 - t0)).tanh()
        kernel = 1 + SCORE_COUPLING * query[..., :, None] * key[..., None, :]
        attended = (kernel @ value[..., None]).squeeze(-1) / kernel.sum(dim=-1)
        pieces = attended.split([group[0].shape[-2] for group in geometries], dim=-1)
        results = []
        logdet = inputs.new_zeros(inputs.shape[:-2])
        for (group, chart, projection, collar, route, donor), piece in zip(geometries, pieces):
            angle = direction * collar[..., None] * (BASE_ANGLE + self.amplitude * piece)
            sign = torch.where(route.earlier, 1, -1)
            moved = angle.cos()[..., None] * chart + (sign * angle.sin())[..., None] * donor
            first = torch.where(projection < 0, -F.softplus(moved[..., 0]), F.softplus(moved[..., 0]))
            updated = torch.cat((first[..., None], moved[..., 1:]), dim=-1) @ frame.mT
            results.append(torch.where(route.active[..., None], updated, group))
            ld = F.softplus(-chart[..., 0]) - F.softplus(-moved[..., 0])
            logdet = logdet + torch.where(route.active, ld, 0).sum(dim=-1)
        return torch.cat(results, dim=-2), logdet

    def __call__(self, x):
        return self._transform(x, 1)

    def inverse(self, y):
        return self._transform(y, -1)


def intervention_samples(count, tokens, seed, dtype=torch.float64, sources_fraction=0.5):
    if tokens % 4:
        raise ValueError("balanced covariance interventions use complete four-token groups")
    groups = tokens // 4
    sources = round(groups * sources_fraction)
    receivers = groups - sources
    if sources < 1 or receivers < 1:
        raise ValueError("at least one receiver and one source group are needed")
    random = torch.Generator(device="cpu").manual_seed(seed)
    uniforms = torch.rand(count, groups, 4, dtype=dtype, generator=random)
    prototype = torch.empty_like(uniforms)
    receiver = uniforms[:, :receivers]
    common = 0.13 + 0.27 * receiver[..., 0]
    prototype[:, :receivers] = torch.stack((common, 1.00 + 0.55 * receiver[..., 1],
                                            0.04 + 0.15 * receiver[..., 2], common), dim=-1)
    source = uniforms[:, receivers:]
    prototype[:, receivers:] = torch.stack((0.05 + 0.14 * source[..., 0], 1.05 + 0.55 * source[..., 1],
                                            0.04 + 0.15 * source[..., 2], 0.88 + 0.42 * source[..., 3]), dim=-1)
    mirrored = prototype[..., [3, 2, 1, 0]]
    energy = torch.stack((prototype, mirrored), dim=-2)
    alternate = energy.clone()
    alternate[:, receivers:] = alternate[:, receivers:, :, [3, 1, 2, 0]]
    phi = (2 * math.pi) * torch.rand(count, groups, 2, 4, dtype=dtype, generator=random)
    directions = torch.stack((phi.cos(), phi.sin()), dim=-2)
    first_chart = (energy.sqrt()[..., None, :] * directions).flatten(-3, -2)
    second_chart = (alternate.sqrt()[..., None, :] * directions).flatten(-3, -2)
    permutation = torch.rand(count, groups, 4, dtype=dtype, generator=random).argsort(dim=-1)
    order_a = permutation[..., :2].sort(dim=-1).values
    order_b = permutation[..., 2:].sort(dim=-1).values
    reordered = torch.cat((order_a, order_b), dim=-1)
    group_perm = torch.rand(count, groups, dtype=dtype, generator=random).argsort(dim=-1)
    group_start = 4 * group_perm[..., None]
    slot = (group_start + reordered).flatten(-2)
    flip = torch.rand(count, groups, 1, dtype=dtype, generator=random) < 0.5
    positive = torch.tensor([True, True, False, False])[None, None, :].expand(count, groups, 4) ^ flip

    def embed(chart):
        first = torch.where(positive, F.softplus(chart[..., 0]), -F.softplus(chart[..., 0]))
        ambient = torch.cat((first[..., None], chart[..., 1:]), dim=-1) @ reference_frame(chart).mT
        flat = ambient.flatten(-3, -2)
        return torch.empty_like(flat).scatter(-2, slot[..., None].expand_as(flat), flat)

    receiver_indices = (group_start[:, :receivers] + reordered[:, :receivers]).unflatten(-1, (2, 2))
    return embed(first_chart), embed(second_chart), receiver_indices


def receiver_phasors(first, second, receiver_indices):
    frame = reference_frame(first)
    batch = torch.arange(len(first), device=first.device)[:, None, None, None]
    after = (first @ frame)[batch, receiver_indices][..., 1:]
    before = (second @ frame)[batch, receiver_indices][..., 1:]
    ninety = torch.stack((before[..., 1, :], -before[..., 0, :]), dim=-2)
    first_energy, second_energy = after.square().sum(dim=(-2, -1)), before.square().sum(dim=(-2, -1))
    norm = (first_energy * second_energy).clamp_min(1e-20).sqrt()
    cos = (after * before).sum(dim=(-2, -1)) / norm
    sin = (after * ninety).sum(dim=(-2, -1)) / norm
    return torch.stack((cos, sin), dim=-1)
