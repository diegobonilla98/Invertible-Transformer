import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from src.evaluators.extensive_phase_cycle_teacher import ExtensivePhaseCycleTeacher


OUTPUT = Path(__file__).parent / "results" / "extensive_phase_moment_checks.json"
CONFIG = {
    "seeds": [1021, 1031, 1033], "calibration": 10240, "held": 4096,
    "training_tokens": 32, "tiled_lengths": [64, 96], "fresh_tokens": 64,
    "chunk": 256, "floor": 0.15, "damping": 0.1, "local_axis_scale": 0.37,
}


def hidden_permutation(count, seed):
    return torch.from_numpy(np.random.default_rng(seed).permutation(count))


def tiled_permutation(permutation, count):
    width = permutation.numel()
    if count % width:
        raise ValueError("the new bank length must be a multiple of the learned template")
    return (permutation[None, :] + width * torch.arange(count // width)[:, None]).flatten()


def set_layout(state, permutation):
    first, second = state.chunk(2, dim=-2)
    return torch.cat((first, second.index_select(-2, permutation.argsort())), dim=-2)


def describe(data):
    radius_square = data.square().sum(dim=-1)
    pair = data / torch.where(radius_square > 0, radius_square, 1).sqrt()[..., None]
    phase = torch.complex(pair[..., 0], pair[..., 1])
    guard = (radius_square / (CONFIG["floor"]**2 + radius_square)).sqrt()
    energy = radius_square / (1 + radius_square)
    t = torch.stack([bank.mean(dim=-1) for bank in energy.chunk(2, dim=-1)], dim=-1)
    return phase, guard, t, radius_square


def get_quadrants(statistics, cuts):
    return (statistics > cuts).int() @ torch.tensor([2, 1], dtype=torch.int32)


def score_contrasts(data, cuts):
    phase, guard, t, _ = describe(data)
    left, right = (phase * guard).chunk(2, dim=-1)
    anchored = left * left.roll(1, dims=-1).conj()
    codes = get_quadrants(t, cuts)
    heads = left.shape[-1]
    squared_scores = left.real.new_zeros(heads, heads, heads)
    pooled_information = left.new_zeros(heads, heads, heads)
    populations = []
    for level in range(4):
        selected = torch.nonzero(codes == level, as_tuple=False).flatten()
        populations.append(selected.numel())
        assert selected.numel() > 0
        moment = left.new_zeros(heads, heads * heads)
        for indices in selected.split(CONFIG["chunk"]):
            values = right[indices]
            pairs = (values[..., :, None] * values[..., None, :].conj()).flatten(-2)
            moment += anchored[indices].T @ pairs
        moment = moment.unflatten(-1, (heads, heads))
        squared_scores += moment.abs().square() / selected.numel()
        pooled_information += moment
    score = squared_scores.sqrt() / math.sqrt(len(data))
    pooled = pooled_information.abs() / len(data)
    diagonal = torch.arange(heads)
    score[:, diagonal, diagonal] = 0
    pooled[:, diagonal, diagonal] = 0
    return score, pooled, populations


def infer_edges(scores):
    heads = scores.shape[0]
    selected = scores.flatten(-2).argmax(dim=-1)
    return torch.stack((selected // heads, selected % heads), dim=-1)


def unwrap_matching(edges):
    size = len(edges)
    ends = [set(edge) for edge in edges.tolist()]
    permutation = []
    chirality = []
    for i in range(size):
        shared = ends[i] & ends[(i + 1) % size]
        if len(shared) != 1:
            return None, None
        permutation.append(shared.pop())
        chirality.append(1 if permutation[-1] == int(edges[i, 0]) else -1)
    if len(set(permutation)) != size or any(chirality[i] == chirality[(i + 1) % size] for i in range(size)):
        return None, None
    return torch.tensor(permutation), torch.tensor(chirality)


def canonical_reference(hidden):
    m = hidden.numel()
    parity = torch.arange(m) % 2
    previous = hidden.roll(1, dims=-1)
    a = torch.where(parity.bool(), previous, hidden)
    b = torch.where(parity.bool(), hidden, previous)
    return torch.stack((a, b), dim=-1)


def expected_rows(candidates, hidden):
    actual = canonical_reference(hidden)
    correct = (actual == candidates).all(dim=-1).double()
    correct_unordered = (actual.sort(dim=-1).values == candidates.sort(dim=-1).values).all(dim=-1).double()
    return float(correct.mean()), float(correct_unordered.mean())


def characteristics(data, permutation, chirality):
    phase, guard, t, radius_square = describe(data)
    a, b = phase.chunk(2, dim=-1)
    ga, gb = guard.chunk(2, dim=-1)
    ra, rb = radius_square.chunk(2, dim=-1)
    b = b.index_select(-1, permutation)
    gb, rb = gb.index_select(-1, permutation), rb.index_select(-1, permutation)
    first, second = a * a.roll(1, dims=-1).conj(), b * b.roll(1, dims=-1).conj()
    character = first * torch.where(chirality < 0, second.conj(), second)
    radius_energy = ra + rb
    envelope = (1 + CONFIG["damping"] * (radius_energy + radius_energy.roll(1, dims=-1))).rsqrt()
    product = ga * gb
    weights = product * product.roll(1, dims=-1) * envelope
    return character, weights, t


def fit_table(data, permutation, chirality, cuts):
    characters, weights, t = characteristics(data, permutation, chirality)
    codes = get_quadrants(t, cuts)
    table = torch.zeros(4, 2, dtype=characters.dtype)
    for level in range(4):
        selected = codes == level
        assert selected.any()
        for col, sign in enumerate((1, -1)):
            u = weights[selected][:, chirality == sign]
            p = characters[selected][:, chirality == sign]
            coefficient = (u * p).sum() / u.square().sum().clamp_min(1e-12)
            table[level, col] = coefficient * (0.95 / coefficient.abs().clamp_min(0.95))
    return table


def fit(data):
    start = time.perf_counter()
    _, _, t, _ = describe(data)
    cuts = t.median(dim=0).values
    scores, pooled, populations = score_contrasts(data, cuts)
    edges = infer_edges(scores)
    permutation, chirality = unwrap_matching(edges)
    if permutation is None:
        table = None
    else:
        table = fit_table(data, permutation, chirality, cuts)
    return {"scores": scores, "pooled": pooled, "edges": edges, "cuts": cuts, "populations": populations,
            "permutation": permutation, "chirality": chirality, "table": table, "elapsed": time.perf_counter() - start}


def fitted_log_density(observations, model):
    m = observations.shape[-2] // 2
    permutation = tiled_permutation(model["permutation"], m)
    chirality = model["chirality"].repeat(m // model["chirality"].numel())
    phase, guard, t = characteristics(observations, permutation, chirality)
    regime = get_quadrants(t, model["cuts"])
    coefficient = model["table"][regime][..., (chirality < 0).long()]
    amplitude = coefficient * guard
    scores = torch.log1p(-amplitude.abs().square()) - 2 * (1 - amplitude.conj() * phase).abs().log()
    return scores.sum(dim=-1).double(), permutation, chirality


def describe_fit(model, hidden, data):
    actual = canonical_reference(hidden)
    size = len(hidden)
    row = torch.arange(size)
    scores = model["scores"]
    directed, unordered = expected_rows(model["edges"], hidden)
    pooled_directed, _ = expected_rows(infer_edges(model["pooled"]), hidden)
    wrong = scores.clone()
    wrong[row, actual[:, 0], actual[:, 1]] = 0
    local_adjacent = torch.arange(size)
    previous = local_adjacent.roll(1)
    nuisance = torch.cat((wrong[:, local_adjacent, previous], wrong[:, previous, local_adjacent]), dim=-1)
    reversed_nuisance = wrong[row, actual[:, 1], actual[:, 0]]
    phase = describe(data)[0][:, size:]
    plain_pairwise = (phase.T @ phase.conj()).abs() / len(data)
    plain_pairwise.fill_diagonal_(0)
    return {"oriented_row_recall": directed, "unoriented_row_recall": unordered, "unstratified_oriented_row_recall": pooled_directed,
            "permutation_recovery": None if model["permutation"] is None else float((model["permutation"] == hidden).double().mean()),
            "inferred_permutation": None if model["permutation"] is None else model["permutation"].tolist(),
            "hidden_permutation": hidden.tolist(), "inferred_oriented_edges": model["edges"].tolist(),
            "inferred_chirality": None if model["chirality"] is None else model["chirality"].tolist(),
            "calibration_populations": model["populations"], "fitting_seconds": model["elapsed"],
            "weakest_true_score": float(scores[row, actual[:, 0], actual[:, 1]].min()),
            "strongest_nonrow_score": float(wrong.max()), "strongest_adjacent_nuisance_score": float(nuisance.max()),
            "strongest_reversed_chirality_nuisance_score": float(reversed_nuisance.max()),
            "strongest_pairwise_second_bank_nuisance": float(plain_pairwise.max())}


def evaluate(teacher, model, canonical, hidden):
    observed = set_layout(canonical, hidden)
    if model["permutation"] is None:
        return {"error": "could not construct a global permutation and alternating orientations"}
    model_score, permutation, chirality = fitted_log_density(observed, model)
    true_score = teacher.phase_log_prob(canonical).double()
    tokens = observed.shape[-2]
    gap = (true_score - model_score) / tokens
    expected_order = torch.stack((permutation, permutation.roll(1)), dim=-1)
    estimate = torch.where(chirality[:, None] > 0, expected_order, expected_order.flip(-1))
    actual_oriented, _ = expected_rows(estimate, hidden)
    return {"oriented_row_recall": actual_oriented, "active_permutation_recall": float((permutation == hidden).double().mean()),
            "teacher_gain_nats_per_plane": float(true_score.mean() / tokens), "fit_gain_nats_per_plane": float(model_score.mean() / tokens),
            "oracle_excess_nats_per_plane": float(gap.mean()), "excess_standard_error": float(gap.std() / math.sqrt(len(gap))),
            "recovered_character_support_count": len(permutation)}


def run_seed(seed):
    angles = np.random.default_rng(seed + 27401).uniform(-np.pi, np.pi, 2)
    teacher = ExtensivePhaseCycleTeacher(axes=angles.tolist(), local_axis_scale=CONFIG["local_axis_scale"])
    tokens = CONFIG["training_tokens"]
    count = CONFIG["calibration"]
    hidden = hidden_permutation(tokens // 2, seed + 5431)
    training = set_layout(teacher.sample(count, tokens, seed + 6343, dtype=torch.float32), hidden)
    model = fit(training)
    results = {"seed": seed, "axes": angles.tolist(), "train_only": describe_fit(model, hidden, training),
               "tiled_holds": {}}
    for length in (tokens, *CONFIG["tiled_lengths"]):
        held = teacher.sample(CONFIG["held"], length, seed + 8087 + length, dtype=torch.float32)
        hidden_hold = tiled_permutation(hidden, length // 2)
        results["tiled_holds"][str(length)] = evaluate(teacher, model, held, hidden_hold)
    new_length = CONFIG["fresh_tokens"]
    untouched = hidden_permutation(new_length // 2, seed + 9841)
    calibration = set_layout(teacher.sample(count, new_length, seed + 10197, dtype=torch.float32), untouched)
    calibrated_model = fit(calibration)
    fresh_test = teacher.sample(CONFIG["held"], new_length, seed + 13103, dtype=torch.float32)
    results["new_arrangement"] = {"tokens": new_length,
                                  "fresh_train_only": describe_fit(calibrated_model, untouched, calibration),
                                  "frozen_without_calibration": evaluate(teacher, model, fresh_test, untouched),
                                  "held_after_calibration": evaluate(teacher, calibrated_model, fresh_test, untouched)}
    return results


def main():
    torch.set_num_threads(2)
    rows = [run_seed(seed) for seed in CONFIG["seeds"]]
    result = {"config": CONFIG, "torch": str(torch.__version__), "device": "cpu", "rows": rows,
              "offline": {"arithmetic": "O(B m^3)", "peak_array_shape": "O(chunk*m^2 + m^3 + B*m)"}}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for row in rows:
        estimates = row["new_arrangement"]["fresh_train_only"]
        print(row["seed"], row["train_only"]["oriented_row_recall"], estimates["oriented_row_recall"],
              row["tiled_holds"]["96"].get("oracle_excess_nats_per_plane"),
              row["new_arrangement"]["held_after_calibration"].get("oracle_excess_nats_per_plane"), flush=True)


if __name__ == "__main__":
    main()
