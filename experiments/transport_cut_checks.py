import itertools
import json
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow

from src.candidates.singular_value import SingularValueTransport
from src.evaluators.mathematics import jacobian


ROOT = Path(__file__).parent / "results"


def cut_capacity(schedule, tokens, source_set, receiver_set):
    states = tokens * (len(schedule) + 1)
    graph = np.zeros((2 * states + 2, 2 * states + 2), dtype=np.int64)
    for register in range(states):
        graph[2 * register, 2 * register + 1] = 1
    for stage, matching in enumerate(schedule):
        for token in range(tokens):
            before = stage * tokens + token
            after = before + tokens
            graph[2 * before + 1, 2 * after] = tokens + 1
        for first, second in matching:
            graph[2 * (stage * tokens + first) + 1, 2 * ((stage + 1) * tokens + second)] = tokens + 1
            graph[2 * (stage * tokens + second) + 1, 2 * ((stage + 1) * tokens + first)] = tokens + 1
    source, receiver = 2 * states, 2 * states + 1
    graph[source, 2 * np.asarray(source_set)] = tokens + 1
    graph[2 * (states - tokens + np.asarray(receiver_set)) + 1, receiver] = tokens + 1
    return int(maximum_flow(csr_matrix(graph), source, receiver).flow_value)


def exhaustive_switches(schedule, tokens, source_set, receiver_set):
    flattened = tuple(pair for stage in schedule for pair in stage)
    best = 0
    for switch in itertools.product((False, True), repeat=len(flattened)):
        register = list(range(tokens))
        for active, (first, second) in zip(switch, flattened):
            if active:
                register[first], register[second] = register[second], register[first]
        paths = sum(register[token] in source_set for token in receiver_set)
        best = max(best, paths)
    return best


def schedule_cases():
    random = np.random.default_rng(11673)
    rows = []
    tokens = 6
    for _ in range(40):
        stages = [random.permutation(tokens).reshape(-1, 2).tolist() for _ in range(3)]
        source = random.choice(tokens, size=3, replace=False).tolist()
        receiver = [position for position in range(tokens) if position not in source]
        capacity = cut_capacity(stages, tokens, source, receiver)
        observed = exhaustive_switches(stages, tokens, source, receiver)
        assert capacity == observed
        rows.append({"stages": stages, "source": source, "receiver": receiver,
                     "cut_capacity": capacity, "exhaustive_maximum_rank": observed})
    return rows


def spectral_cases():
    records = []
    for features in (6, 8, 16):
        state = torch.zeros(2, features, dtype=torch.float64)
        state[0, 0] = state[1, 0] = state[1, 1] = 1
        left_gram = state @ state.mT
        eigenvalues, vectors = torch.linalg.eigh(left_gram)
        for backend in ("svd", "qr", "gram", "gram_rayleigh"):
            model = SingularValueTransport(initial_a=1.5, backend=backend).double()
            cross = jacobian(model, state)[:features, features:]
            coefficient = (model.log_bound * model.shape.tanh()).exp().detach()
            scalar = (coefficient + (1 - coefficient) / (1 + eigenvalues)).sqrt()
            matrix = (vectors * scalar) @ vectors.mT
            comparison = torch.eye(features - 2, dtype=state.dtype) * matrix[0, 1]
            error = float((cross[2:, 2:] - comparison).abs().max())
            rank = int(torch.linalg.matrix_rank(cross))
            assert rank == features and error < 1e-14
            records.append({"features": features, "backend": backend, "cross_rank": rank,
                            "left_gram_scalars": 3, "perpendicular_formula_error": error})
    return records


def main():
    torch.set_num_threads(2)
    schedules = schedule_cases()
    spectral = spectral_cases()
    report = {"switch_schedules": schedules, "spectral_wide_witnesses": spectral}
    (ROOT / "transport_cut_checks.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                                  encoding="utf-8")
    print({"matched_switch_schedules": len(schedules), "wide_cases": len(spectral),
           "max_formula_error": max(row["perpendicular_formula_error"] for row in spectral)})


if __name__ == "__main__":
    main()
