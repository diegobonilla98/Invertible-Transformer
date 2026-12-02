import math

import torch


def bank_coordinates(observations, softening):
    state = observations.float() if observations.dtype in (torch.float16, torch.bfloat16) else observations
    scale = state.abs().amax(dim=-1, keepdim=True).clamp_min(softening)
    scaled = state / scale
    energy = scaled.square().sum(dim=-1)
    softened = scaled * ((softening / scale[..., 0]).square() + energy).rsqrt()[..., None]
    phase = torch.complex(softened[..., 0], softened[..., 1])
    radius = energy / (scale[..., 0].reciprocal().square() + energy)
    stabilized = radius.unflatten(-1, (2, -1)).mean(dim=-1)
    return (*phase.chunk(2, dim=-1), stabilized)


def moment_coordinates(observations, softening=0.15):
    left, right, stabilized = bank_coordinates(observations, softening)
    return left * left.roll(1, dims=-1).conj(), right, stabilized


def radial_codes(stabilized, cuts):
    first, second = (stabilized > cuts).unbind(dim=-1)
    return 2 * first.long() + second.long()


def aggregate_edge_scores(first, second, strata, regions=4):
    squared = second.real.new_zeros(second.shape[-1], second.shape[-1])
    sum_first = first.sum(dim=-1)
    populated = []
    for region in range(regions):
        selected = strata == region
        count = int(selected.sum())
        populated.append(count)
        if count:
            plane = second[selected]
            projected = plane.T @ (plane.conj() * sum_first[selected, None])
            squared += projected.abs().square() / count
    score = ((squared + squared.T) / len(second)).sqrt()
    score.fill_diagonal_(0)
    return score, populated


def find_simple_cycle(edge_scores):
    vertices = edge_scores.shape[0]
    triangular = torch.triu_indices(vertices, vertices, offset=1, device=edge_scores.device)
    ranked = edge_scores[tuple(triangular)].topk(vertices).indices
    pairs = triangular.index_select(-1, ranked).T
    neighbors = [[] for _ in range(vertices)]
    for left, right in pairs.tolist():
        neighbors[left].append(right)
        neighbors[right].append(left)
    if any(len(entry) != 2 for entry in neighbors):
        return pairs, None
    path = [0, min(neighbors[0])]
    visited = set(path)
    while len(path) < vertices:
        previous, current = path[-2:]
        left, right = neighbors[current]
        next_node = left if left != previous else right
        if next_node in visited:
            return pairs, None
        path.append(next_node)
        visited.add(next_node)
    if path[0] not in neighbors[path[-1]]:
        return pairs, None
    return pairs, torch.tensor(path, device=edge_scores.device)


def align_cycle(first, second, strata, path, regions=4, chunk=1024):
    vertices = first.shape[-1]
    indices = torch.arange(vertices, device=first.device)
    role = (indices % 2).bool()
    masked = role.unsqueeze(0)
    squared = first.real.new_zeros(2, 2, vertices)
    orders = torch.stack((path, path.flip(0)))
    for region in range(regions):
        rows = (strata == region).nonzero(as_tuple=False).flatten()
        if len(rows) == 0:
            continue
        spectral = first.new_zeros(2, 2, 2, vertices)
        for selected in rows.split(chunk):
            left = first[selected]
            even = torch.fft.fft(torch.where(masked, 0, left).conj()).conj()
            odd = torch.fft.fft(torch.where(masked, left, 0).conj()).conj()
            right = second[selected][:, orders]
            contrast = right * right.roll(1, dims=-1).conj()
            phase = torch.fft.fft(contrast)
            antipodal = torch.fft.fft(contrast.conj())
            phase_polarity = torch.stack((phase, antipodal), dim=2)
            spectral[:, :, 0] += (even[:, None, None, :] * phase_polarity).sum(dim=0)
            spectral[:, :, 1] += (odd[:, None, None, :] * phase_polarity.flip(2)).sum(dim=0)
        moments = torch.fft.ifft(spectral) / (len(rows) * (vertices / 2))
        squared += (moments.abs().square().sum(dim=2)) * (len(rows) / len(first))
    score = squared.sqrt()
    rank = score.flatten().topk(2)
    choice = int(rank.indices[0])
    orientation = choice // (2 * vertices)
    polarity = (choice // vertices) % 2
    offset = choice % vertices
    permutation = orders[orientation].index_select(-1, (indices + offset) % vertices)
    chirality = (1 - 2 * (indices % 2)) * (1 - 2 * polarity)
    return permutation, chirality, {"alignment_score": float(rank.values[0]), "alignment_gap": float(rank.values[0] - rank.values[1])}


def infer_projected_cycle(observations, softening=0.15):
    if (observations.ndim != 3 or len(observations) < 10 or observations.shape[-1] != 2 or observations.shape[-2] < 12
            or observations.shape[-2] % 4 or not observations.is_floating_point() or not 0 < softening < math.inf):
        raise ValueError("a real sample batch with two even banks of at least six planes is required")
    first, second, radii = moment_coordinates(observations, softening)
    pilot = min(1024, len(observations) // 5)
    cuts = radii[:pilot].median(dim=0).values
    first, second = first[pilot:], second[pilot:]
    codes = radial_codes(radii[pilot:], cuts)
    score, populations = aggregate_edge_scores(first, second, codes)
    edges, cycle = find_simple_cycle(score)
    if cycle is None:
        return {"cuts": cuts, "edge_scores": score, "edges": edges, "populations": populations, "permutation": None,
                "cut_pilot_examples": pilot}
    permutation, chirality, diagnostics = align_cycle(first, second, codes, cycle)
    return {"cuts": cuts, "edge_scores": score, "edges": edges, "populations": populations, "permutation": permutation,
            "chirality": chirality, "cut_pilot_examples": pilot, **diagnostics}
