import json
import time
from pathlib import Path

import numpy as np
import torch

from src.evaluators.extensive_phase_cycle_teacher import ExtensivePhaseCycleTeacher
from src.evaluators.unanchored_cycle_moments import complete_contrast, infer_unanchored_cycle


OUTPUT = Path(__file__).parent / "results" / "unanchored_cycle_moment_checks.json"
CONFIG = {"seeds": [1631, 1663, 1697], "tokens": [16, 32, 64], "examples_per_bank_squared": [16, 160, 400],
          "sample_chunk": 4096, "axis_local_scale": 0.37, "softening": 0.15, "cpu_threads": 2}


def moment_lattice_membership(wave, characters):
    coefficient = wave @ characters.T
    return coefficient.remainder(4).eq(0).all(dim=-1) & ((coefficient @ characters) == 4 * wave).all(dim=-1)


def deterministic_checks():
    m = 8
    teacher = ExtensivePhaseCycleTeacher()
    characters = teacher.character_matrix(2 * m)
    gram = characters @ characters.T
    assert torch.equal(gram, 4 * torch.eye(m, dtype=torch.int64))
    edge = torch.eye(m, dtype=torch.int64)
    off_diagonal = ~torch.eye(m, dtype=torch.bool)
    differences = (edge[:, None] - edge[None, :])[off_diagonal]
    left = torch.cat((differences, torch.zeros_like(differences)), dim=-1)
    right = torch.cat((torch.zeros_like(differences), differences), dim=-1)
    cross = left[:, None, :] + right[None, :, :]
    allowed = moment_lattice_membership(cross, characters)
    assert int(allowed.sum()) == 2 * m
    assert int(allowed.sum(dim=0).max()) == int(allowed.sum(dim=1).max()) == 1
    supported = cross[allowed]
    signed_match = (supported[:, None, :] == characters).all(dim=-1) | (supported[:, None, :] == -characters).all(dim=-1)
    assert torch.equal(signed_match.sum(dim=0), torch.full((m,), 2))
    two = left[:, None, :] + left[None, :, :]
    variance_members = moment_lattice_membership(two, characters)
    assert torch.equal(variance_members, two.eq(0).all(dim=-1))
    assert int(variance_members.sum()) == m * (m - 1)
    phase = torch.randn((11, m), generator=torch.Generator().manual_seed(4103), dtype=torch.complex128)
    explicit = (phase[:, :, None] * phase[:, None, :].conj())[:, off_diagonal].sum(dim=-1)
    error = float((complete_contrast(phase) - explicit).abs().max())
    assert error < 1e-12
    return {"bank_size": m, "gram_is_four_identity": True, "ordered_cross_candidates": int(allowed.numel()),
            "supported_cross_candidates": int(allowed.sum()), "unique_per_contrast_direction": True,
            "single_bank_pair_products_with_nonzero_expectation": int(variance_members.sum()),
            "all_contrast_factorization_max_abs": error}


def allocate_sample(teacher, count, tokens, seed, hidden):
    output = torch.empty((count, tokens, 2), dtype=torch.float32)
    layout = torch.cat((hidden[0].argsort(), hidden[1].argsort() + tokens // 2))
    chunk = CONFIG["sample_chunk"]
    for index, start in enumerate(range(0, count, chunk)):
        stop = min(start + chunk, count)
        sample = teacher.sample(stop - start, tokens, seed + 1009 * index, dtype=output.dtype)
        output[start:stop] = sample[:, layout]
    return output


def bank_metrics(edges, scores, hidden):
    canonical = torch.stack((hidden, hidden.roll(1)), dim=-1)
    correct = (edges.sort(dim=-1).values[:, None, :] == canonical.sort(dim=-1).values).all(dim=-1).any(dim=-1)
    included = torch.eye(len(hidden), dtype=torch.bool)
    included[canonical[:, 0], canonical[:, 1]] = True
    included[canonical[:, 1], canonical[:, 0]] = True
    return {"undirected_edge_recall": float(correct.double().mean()),
            "weakest_true_score": float(scores[canonical[:, 0], canonical[:, 1]].min()),
            "strongest_false_score": float(scores.masked_fill(included, 0).max()), "selected_edges": edges.tolist()}


def predicted_rows(permutations, chirality):
    left, right = permutations
    size = len(left)
    row_index = torch.arange(size)
    rows = torch.zeros((size, 2 * size), dtype=torch.int64)
    rows[row_index, left] = 1
    rows[row_index, left.roll(1)] = -1
    rows[row_index, right + size] = chirality
    rows[row_index, right.roll(1) + size] = -chirality
    return rows


def trial(tokens, seed, coefficient):
    size = tokens // 2
    random = np.random.default_rng(seed + 47 * tokens)
    hidden = tuple(torch.from_numpy(random.permutation(size)) for _ in range(2))
    axes = random.uniform(-np.pi, np.pi, 2).tolist()
    teacher = ExtensivePhaseCycleTeacher(axes=axes, local_axis_scale=CONFIG["axis_local_scale"])
    count = coefficient * size**2
    data_seed = 10601 + seed + 101 * tokens + 137 * coefficient
    state = allocate_sample(teacher, count, tokens, data_seed, hidden)
    start = time.perf_counter()
    recovered = infer_unanchored_cycle(state, CONFIG["softening"])
    elapsed = time.perf_counter() - start
    banks = [bank_metrics(edges, scores, order) for edges, scores, order in zip(recovered["edges"], recovered["edge_scores"], hidden)]
    paths = recovered["paths"]
    result = {"tokens": tokens, "bank_size": size, "seed": seed, "data_seed": data_seed, "axes": axes,
              "examples_per_bank_squared": coefficient, "examples": count, "cut_pilot_examples": recovered["cut_pilot_examples"],
              "populations": recovered["populations"], "inference_seconds": elapsed, "banks": banks,
              "hidden_permutations": [order.tolist() for order in hidden],
              "projector_second_moments": recovered["projector_second_moments"],
              "conditional_projector_second_moments": recovered["conditional_projector_second_moments"],
              "cycles_found": [path is not None for path in paths], "exact_signed_support": False}
    if recovered["permutations"] is None:
        result["signed_character_recall"] = None
        return result
    truth = torch.empty((size, tokens), dtype=torch.int64)
    truth[:, torch.cat((hidden[0], hidden[1] + size))] = teacher.character_matrix(tokens)
    estimate = predicted_rows(recovered["permutations"], recovered["chirality"])
    matched = (estimate[:, None, :] == truth).all(dim=-1) | (estimate[:, None, :] == -truth).all(dim=-1)
    result.update(signed_character_recall=float(matched.any(dim=-1).double().mean()),
                  exact_signed_support=bool(matched.sum(dim=0).eq(1).all() and matched.sum(dim=1).eq(1).all()),
                  alignment_score=recovered["alignment_score"], alignment_gap=recovered["alignment_gap"],
                  inferred_permutations=[order.tolist() for order in recovered["permutations"]],
                  inferred_chirality=recovered["chirality"].tolist())
    return result


def main():
    torch.set_num_threads(CONFIG["cpu_threads"])
    rows = []
    numerical = deterministic_checks()
    prior = json.loads(OUTPUT.read_text(encoding="utf-8")) if OUTPUT.exists() else None
    stored = {}
    if prior is not None:
        for key, value in prior["config"].items():
            if key == "examples_per_bank_squared":
                assert set(value) <= set(CONFIG[key])
            else:
                assert value == CONFIG[key]
        stored = {(row["tokens"], row["seed"], row["examples_per_bank_squared"]): row for row in prior["cases"]}
    for tokens in CONFIG["tokens"]:
        for coefficient in CONFIG["examples_per_bank_squared"]:
            for seed in CONFIG["seeds"]:
                key = (tokens, seed, coefficient)
                row = stored[key] if key in stored else trial(tokens, seed, coefficient)
                rows.append(row)
                print(tokens, coefficient, seed, [bank["undirected_edge_recall"] for bank in row["banks"]],
                      row["signed_character_recall"], flush=True)
    report = {"config": CONFIG, "exact_success": "Equality of the sets of signed character rows modulo row sign and order",
              "scope": "Independent both-bank permutations of a known two-cycle teacher. Exploratory structure recovery only.",
              "torch": str(torch.__version__), "numpy": str(np.__version__), "deterministic": numerical, "cases": rows}
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
