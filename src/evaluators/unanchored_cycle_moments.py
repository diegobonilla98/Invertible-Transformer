import math

import torch

from src.evaluators.projected_cycle_moments import aggregate_edge_scores, align_cycle, bank_coordinates, find_simple_cycle, radial_codes


def complete_contrast(phasors):
    return phasors.sum(dim=-1).abs().square() - phasors.abs().square().sum(dim=-1)


@torch.no_grad()
def infer_unanchored_cycle(observations, softening=0.15):
    if (observations.ndim != 3 or len(observations) < 10 or observations.shape[-1] != 2 or observations.shape[-2] < 12
            or observations.shape[-2] % 4 or not observations.is_floating_point() or not 0 < softening < math.inf):
        raise ValueError("a real sample batch with two even banks of at least six planes is required")
    left, right, radial = bank_coordinates(observations, softening)
    pilot = min(1024, len(observations) // 5)
    cuts = radial[:pilot].median(dim=0).values
    left, right = left[pilot:], right[pilot:]
    strata = radial_codes(radial[pilot:], cuts)
    left_projector, right_projector = complete_contrast(left), complete_contrast(right)
    left_scores, populations = aggregate_edge_scores(right_projector[:, None], left, strata)
    right_scores, _ = aggregate_edge_scores(left_projector[:, None], right, strata)
    left_edges, left_path = find_simple_cycle(left_scores)
    right_edges, right_path = find_simple_cycle(right_scores)
    result = {"edges": (left_edges, right_edges), "paths": (left_path, right_path),
              "edge_scores": (left_scores, right_scores), "cuts": cuts, "populations": populations,
              "cut_pilot_examples": pilot, "projector_second_moments": [float(projector.square().mean())
                                                                           for projector in (left_projector, right_projector)],
              "permutations": None, "chirality": None}
    powers = (left.abs().square(), right.abs().square())
    result["conditional_projector_second_moments"] = [float((power.sum(dim=-1).square() - power.square().sum(dim=-1)).mean())
                                                      for power in powers]
    if left_path is not None and right_path is not None:
        ordered = left.index_select(-1, left_path)
        oriented = ordered * ordered.roll(1, dims=-1).conj()
        permutation, chirality, diagnostics = align_cycle(oriented, right, strata, right_path)
        result.update(permutations=(left_path, permutation), chirality=chirality, **diagnostics)
    return result
