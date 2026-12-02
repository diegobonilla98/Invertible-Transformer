import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from experiments.extensive_phase_moment_checks import hidden_permutation, infer_edges, score_contrasts, set_layout, unwrap_matching
from src.evaluators.extensive_phase_cycle_teacher import ExtensivePhaseCycleTeacher
from src.evaluators.projected_cycle_moments import aggregate_edge_scores, align_cycle, find_simple_cycle, moment_coordinates, radial_codes


OUTPUT = Path(__file__).parent / "results" / "projected_cycle_timing_checks.json"
SCREENS = (32, 64, 96)
RECOVERIES = (32, 64, 96, 128)
FIXED_ROWS = 2048
ROWS_PER_PLANE = 500
REPEATS = 3
EXHAUSTIVE_CHUNK = 256


def prepare(observations):
    first, second, radial = moment_coordinates(observations)
    pilot = min(1024, len(observations) // 5)
    cuts = radial[:pilot].median(dim=0).values
    labels = radial_codes(radial[pilot:], cuts)
    return first[pilot:], second[pilot:], labels, cuts, pilot


def exhaustive_scores(first, second, labels):
    count = first.shape[-1]
    squared = first.real.new_zeros(count, count, count)
    for level in range(4):
        rows = (labels == level).nonzero(as_tuple=False).flatten()
        if not len(rows):
            continue
        moment = first.new_zeros(count, count * count)
        for selected in rows.split(EXHAUSTIVE_CHUNK):
            phase = second[selected]
            pair = (phase.unsqueeze(-1) * phase.conj().unsqueeze(-2)).flatten(-2)
            moment += first[selected].T @ pair
        squared += moment.unflatten(-1, (count, count)).abs().square() / len(rows)
    scores = (squared / len(first)).sqrt()
    indices = torch.arange(count)
    scores[:, indices, indices] = 0
    return scores


def read_projected(scores, first, second, labels):
    edges, order = find_simple_cycle(scores)
    if order is None:
        return edges, None, None, None
    permutation, chirality, _ = align_cycle(first, second, labels, order)
    return edges, order, permutation, chirality


def read_exhaustive(scores):
    edges = infer_edges(scores)
    permutation, chirality = unwrap_matching(edges)
    return edges, permutation, chirality


def unknown_cycle(tokens, recovery):
    if recovery:
        use_seed = 2371 + 31 * tokens
        axes = np.random.default_rng(use_seed + 711).uniform(-np.pi, np.pi, 2).tolist()
        hidden = hidden_permutation(tokens // 2, use_seed + 1229)
        length = tokens * ROWS_PER_PLANE
        sample_seed = use_seed + 1597 + 3111
    else:
        axes = (1.67, -0.5)
        hidden = torch.arange(tokens // 2)
        length = FIXED_ROWS
        sample_seed = 8117 + tokens
    teacher = ExtensivePhaseCycleTeacher(axes=axes, local_axis_scale=0.37)
    observations = teacher.sample(length, tokens, sample_seed, dtype=torch.float32)
    if recovery:
        observations = set_layout(observations, hidden)
    return observations, hidden, sample_seed


def accuracy(edges, permutation, chirality, expected):
    signs = 1 - 2 * (torch.arange(len(expected)) % 2)
    target_edges = torch.stack((expected, expected.roll(1, dims=-1)), dim=-1).sort(dim=-1).values
    estimated = edges.sort(dim=-1).values
    hits = (estimated[:, None] == target_edges[None]).all(dim=-1).any(dim=0)
    found = permutation is not None
    exact = found and torch.equal(permutation, expected) and torch.equal(chirality, signs)
    return {"formed_cycle": found, "exact_permutation_and_chirality": exact, "edge_recall": float(hits.double().mean())}


def sample_timing(operation):
    start = time.perf_counter()
    result = operation()
    return result, 1000 * (time.perf_counter() - start)


def summary(samples):
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


def measure_case(tokens, recovery):
    observations, hidden, sample_seed = unknown_cycle(tokens, recovery)
    prepared = prepare(observations)
    first, second, labels, cuts, pilot = prepared

    def projected_score():
        return aggregate_edge_scores(first, second, labels)[0]

    def exhaustive_score():
        return exhaustive_scores(first, second, labels)

    projected = projected_score()
    exhaustive = exhaustive_score()
    p_edges, p_order, p_perm, p_chirality = read_projected(projected, first, second, labels)
    e_edges, e_perm, e_chirality = read_exhaustive(exhaustive)
    p_quality = accuracy(p_edges, p_perm, p_chirality, hidden)
    e_quality = accuracy(e_edges, e_perm, e_chirality, hidden)
    if recovery:
        assert p_quality["exact_permutation_and_chirality"] and e_quality["exact_permutation_and_chirality"], (tokens, p_quality, e_quality)
    if tokens == 32:
        reference = score_contrasts(observations[pilot:], cuts)[0]
        reference_error = float((reference - exhaustive).abs().max())
        assert reference_error < 5e-7
    else:
        reference_error = None

    p_scores, e_scores, orientation, orientation_and_graph, e_unwrap = [], [], [], [], []
    first_path = ((p_scores, projected_score), (e_scores, exhaustive_score))
    for repetition in range(REPEATS):
        for details, operation in first_path if repetition % 2 == 0 else first_path[::-1]:
            _, elapsed = sample_timing(operation)
            details.append(elapsed)
        if p_quality["exact_permutation_and_chirality"]:
            result, elapsed = sample_timing(lambda: align_cycle(first, second, labels, p_order))
            assert torch.equal(result[0], hidden) and torch.equal(result[1], p_chirality)
            orientation.append(elapsed)
            result, elapsed = sample_timing(lambda: read_projected(projected, first, second, labels))
            assert torch.equal(result[2], hidden) and torch.equal(result[3], p_chirality)
            orientation_and_graph.append(elapsed)
        if e_quality["exact_permutation_and_chirality"]:
            result, elapsed = sample_timing(lambda: read_exhaustive(exhaustive))
            assert torch.equal(result[1], hidden) and torch.equal(result[2], e_chirality)
            e_unwrap.append(elapsed)

    ratio = statistics.median(e_scores) / statistics.median(p_scores)
    return {"tokens": tokens, "bank_width": tokens // 2, "purpose": "exact_recovery" if recovery else "screen_at_archived_size",
            "sample_seed": sample_seed, "total_rows": len(observations), "shared_pilot_rows": pilot, "shared_scoring_rows": len(first),
            "score_populations": torch.bincount(labels, minlength=4).tolist(), "projected_quality": p_quality, "exhaustive_quality": e_quality,
            "exhaustive_score_vs_old_unpooled_max_error": reference_error, "projected_phase_scores": summary(p_scores),
            "exhaustive_phase_scores": summary(e_scores), "exhaustive_over_projected_scoring_ratio": ratio,
            "projected_successful_alignment_only": summary(orientation) if orientation else None,
            "projected_successful_graph_and_alignment": summary(orientation_and_graph) if orientation_and_graph else None,
            "exhaustive_successful_unwrap": summary(e_unwrap) if e_unwrap else None}


def run():
    if OUTPUT.exists():
        raise FileExistsError(f"existing timing evidence at {OUTPUT}")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    records = []
    for recovery, sizes in ((False, SCREENS), (True, RECOVERIES)):
        for tokens in sizes:
            row = measure_case(tokens, recovery)
            records.append(row)
            print(tokens, row["purpose"], row["exhaustive_over_projected_scoring_ratio"],
                  row["projected_quality"], row["exhaustive_quality"], flush=True)
    details = {"device": "cpu", "torch": torch.__version__, "numpy": np.__version__, "threads": torch.get_num_threads(),
               "scores": "Shared precomputed FP32 complex phasors and stratum labels. No pooled scores, preprocessing, pilot fitting, or graph handling in either score timing.",
               "orientation": "Separate, checked for exact layout in every timed call. None indicates unavailable exact geometry.",
               "timing_repeats": REPEATS, "exhaustive_score_chunk": EXHAUSTIVE_CHUNK, "records": records}
    OUTPUT.write_text(json.dumps(details, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    run()
