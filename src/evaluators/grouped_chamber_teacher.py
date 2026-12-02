import math
from typing import NamedTuple

import torch
from torch.nn import functional as F


class TeacherRouting(NamedTuple):
    partner: torch.Tensor
    earlier: torch.Tensor
    paired: torch.Tensor
    active: torch.Tensor


def sample_base(count, tokens, features, seed, dtype=torch.float64, scale=0.9):
    random = torch.Generator(device="cpu").manual_seed(seed)
    return scale * torch.randn(count, tokens, features, generator=random, dtype=dtype)


def gaussian_log_density(x, scale=0.9):
    return (-0.5 * (x / scale).square() - math.log(scale * math.sqrt(2 * math.pi))).sum(dim=(-2, -1))


def _projection_frame(key, like):
    axis = F.normalize(torch.as_tensor(key, dtype=like.dtype, device=like.device), dim=0)
    e = torch.eye(axis.numel(), dtype=like.dtype, device=like.device)
    displacement = e[0] - axis
    squared_norm = displacement.square().sum()
    if float(squared_norm.detach()) == 0:
        return e
    return e - (2 / squared_norm) * displacement[:, None] * displacement[None, :]


def _queued_group(raw, matching):
    partners = []
    orientation = []
    mask = []
    n = raw.shape[-1]
    for sequence in raw.detach().reshape(-1, n).tolist():
        if matching == "chamber":
            bins = ([idx for idx, value in enumerate(sequence) if value < 0],
                    [idx for idx, value in enumerate(sequence) if value >= 0])
        elif matching == "static":
            bins = (list(range(n)),)
        else:
            bins = (sorted(range(n), key=sequence.__getitem__),)
        peers = list(range(n))
        prior = [False] * n
        valid = [False] * n
        for queue in bins:
            for left, right in zip(queue[::2], queue[1::2]):
                peers[left], peers[right] = right, left
                prior[left], valid[left], valid[right] = True, True, True
        partners.append(peers)
        orientation.append(prior)
        mask.append(valid)
    return (
        torch.tensor(partners, dtype=torch.long, device=raw.device).reshape_as(raw),
        torch.tensor(orientation, dtype=torch.bool, device=raw.device).reshape_as(raw),
        torch.tensor(mask, dtype=torch.bool, device=raw.device).reshape_as(raw),
    )


class IndependentChamberTeacher:
    def __init__(self, features=4, group_size=4, inner=16.0, outer=36.0, key=None, matching="chamber",
                 base_angle=math.pi / 2, deviation=0.4, retain_score=False, score_gap=0.025,
                 global_deviation=0.0):
        if group_size < 1 or features < 1 or not 0 < inner < outer:
            raise ValueError("positive group and feature counts and an ordered positive collar are required")
        if matching not in ("chamber", "static", "continuous") or score_gap <= 0:
            raise ValueError("invalid reference matching or gap")
        if key is None:
            key = (0.51, -0.47, 0.58, 0.41) if features == 4 else [1.0] * features
        if len(key) != features or not bool(torch.as_tensor(key).norm() > 0):
            raise ValueError("a nonzero feature key is required")
        self.features, self.group_size = features, group_size
        self.inner, self.outer = inner, outer
        self.key = key
        self.matching = matching
        self.base_angle = base_angle
        self.deviation = deviation
        self.retain_score = retain_score or matching == "continuous"
        self.score_gap = score_gap
        self.global_deviation = global_deviation

    def _chart_group(self, x, rotation):
        projected = x @ rotation
        raw = projected[..., 0]
        absolute = raw.abs()
        radius = math.sqrt(self.outer)
        floor = math.log1p(math.exp(-radius))
        ceiling = radius + floor
        eligible = ((absolute > floor) & (absolute < ceiling)).all(dim=-1)
        eligible = eligible & (projected[..., 1:].abs() < radius).all(dim=(-2, -1))
        safe = torch.where(eligible[..., None], absolute, math.log(2))
        first = safe + (-torch.expm1(-safe)).log()
        rest = torch.where(eligible[..., None, None], projected[..., 1:], 0)
        z = torch.cat((first[..., None], rest), dim=-1)
        radius_square = z.square().sum(dim=(-2, -1))
        ramp = ((self.outer - radius_square) / (self.outer - self.inner)).clamp(0, 1)
        collar = torch.where(eligible, ramp.square() * (3 - 2 * ramp), 0)
        if self.matching == "continuous":
            first_idx, second_idx = torch.triu_indices(raw.shape[-1], raw.shape[-1], 1, device=x.device)
            square_gap = ((raw[..., first_idx] - raw[..., second_idx]) / self.score_gap).square()
            spacing = ((square_gap - 1) / 3).clamp(0, 1)
            collar = collar * (spacing.square() * (3 - 2 * spacing)).prod(dim=-1)
        partner, earlier, paired = _queued_group(raw, self.matching)
        return z, raw, collar, TeacherRouting(partner, earlier, paired, paired & (collar[..., None] > 0))

    def _transform(self, x, direction):
        if x.ndim < 2 or x.shape[-2] == 0 or x.shape[-1] != self.features:
            raise ValueError("a nonempty token axis and the configured feature count are required")
        frame = _projection_frame(self.key, x)
        outputs = []
        logdet = x.new_zeros(x.shape[:-2])
        groups = []
        for block in x.split(self.group_size, dim=-2):
            z, raw, collar, route = self._chart_group(block, frame)
            donor = torch.take_along_dim(z, route.partner[..., None], dim=-2)
            energy = z.square() + donor.square()
            groups.append((block, z, raw, collar, route, donor, energy))
        context = [0] * len(groups)
        if self.global_deviation:
            signatures = []
            for _, _, _, collar, _, _, energy in groups:
                first, rest = energy[..., 0], energy[..., 1:].sum(dim=-1)
                taper = collar[..., None] / (1 + first + rest)
                signatures.append(torch.stack((taper * first, taper * rest), dim=-1))
            a, b = torch.cat(signatures, dim=-2).unbind(-1)
            query = (6 * a - 4.5 * b + 0.26).tanh()
            key = (-5.5 * a + 3.8 * b - 0.12).tanh()
            value = (5 * a - 2.4 * b).tanh()
            weights = 1 + 0.72 * query[..., :, None] * key[..., None, :]
            mean_value = value.mean(dim=-1, keepdim=True)
            attended = (weights @ value[..., None]).squeeze(-1) / weights.sum(dim=-1) - 0.30 * mean_value
            context = attended.split([group[0].shape[-2] for group in groups], dim=-1)
        for (block, z, raw, collar, route, donor, energy), remote in zip(groups, context):
            gain = self.base_angle + self.deviation * (0.42 * energy[..., 0] - 0.19 * energy[..., 1:].sum(dim=-1)).tanh()
            gain = gain + self.global_deviation * remote
            angle = direction * gain * collar[..., None]
            orientation = torch.where(route.earlier, 1, -1)
            result = angle.cos()[..., None] * z + (orientation * angle.sin())[..., None] * donor
            latent_first = z[..., 0] if self.retain_score else result[..., 0]
            new_projection = torch.where(raw < 0, -F.softplus(latent_first), F.softplus(latent_first))
            updated = torch.cat((new_projection[..., None], result[..., 1:]), dim=-1) @ frame
            outputs.append(torch.where(route.active[..., None], updated, block))
            local = F.softplus(-z[..., 0]) - F.softplus(-latent_first)
            logdet = logdet + torch.where(route.active, local, 0).sum(dim=-1)
        return torch.cat(outputs, dim=-2), logdet

    def forward(self, x):
        return self._transform(x, 1)

    def __call__(self, x):
        return self.forward(x)

    def inverse(self, y):
        return self._transform(y, -1)

    def log_density(self, y, scale=0.9):
        z, inverse_logdet = self.inverse(y)
        return gaussian_log_density(z, scale) + inverse_logdet

    def routing(self, x):
        frame = _projection_frame(self.key, x)
        groups = []
        offset = 0
        for block in x.split(self.group_size, dim=-2):
            _, _, _, local = self._chart_group(block, frame)
            groups.append(TeacherRouting(local.partner + offset, local.earlier, local.paired, local.active))
            offset += block.shape[-2]
        return TeacherRouting(*(torch.cat(fields, dim=-1) for fields in zip(*groups)))

    def from_chart(self, z, positive):
        first = torch.where(positive, F.softplus(z[..., 0]), -F.softplus(z[..., 0]))
        signed = torch.cat((first[..., None], z[..., 1:]), dim=-1)
        return signed @ _projection_frame(self.key, z)


def linear_score_error_floor(x, target, key=None):
    desired = (target - x).flatten(0, -2)
    energy = desired.square().sum()
    if key is None:
        projected_energy = torch.linalg.eigvalsh(desired.mT @ desired)[0].clamp_min(0)
    else:
        key = F.normalize(torch.as_tensor(key, dtype=x.dtype, device=x.device), dim=0)
        projected_energy = (desired @ key).square().sum()
    return float(projected_energy / energy.clamp_min(torch.finfo(x.dtype).tiny))


def donor_recall(prediction, truth, directed=True):
    agreement = (prediction.partner == truth.partner) & prediction.active & truth.active
    if directed:
        agreement = agreement & (prediction.earlier == truth.earlier)
    return float(agreement.sum() / truth.active.sum().clamp_min(1))


def moment_axis_from_outputs(data, scale=0.9):
    flat = data.flatten(0, -2)
    scatter = flat.mT @ flat / len(flat)
    values, vectors = torch.linalg.eigh(scatter)
    return vectors[:, (values - scale**2).abs().argmax()], values


def axis_from_paired_gram_intersection(x, y, tolerance=1e-8):
    difference = y.mT @ y - x.mT @ x
    values, vectors = torch.linalg.eigh(difference)
    leading = values.abs().topk(2).indices
    signal = values.gather(-1, leading)[..., 1].abs()
    selected = vectors.gather(-1, leading[..., None, :].expand_as(vectors[..., :2]))
    subspace = selected[signal > tolerance]
    if len(subspace) < 2:
        raise ValueError("two rank-two Gram differences are required")
    projectors = subspace @ subspace.mT
    _, basis = torch.linalg.eigh(projectors.mean(dim=0))
    return basis[:, -1]
