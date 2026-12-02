import json
import statistics
import time
from pathlib import Path

import torch
from torch import nn

from src.architectures.fit import FeatureTransport
from src.candidates.fibre import GramFibre
from src.candidates.lorentz import LorentzAttention
from src.candidates.seed import ExponentialSeed, GramCayley
from src.candidates.torus import TorusAttention
from src.evaluators.mathematics import examine


ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "experiments" / "results" / "discovery_v1"
FEATURES = 4
PRIMITIVES = {
    "seed": (lambda: ExponentialSeed(FEATURES, dense=True), "S1–S5"),
    "compact_exponential": (lambda: ExponentialSeed(FEATURES), "S1–S5"),
    "unbounded_cayley": (lambda: GramCayley(FEATURES, 2, bounded=False), "S6–S7/R1"),
    "adaptive_cayley": (lambda: GramCayley(FEATURES, 2), "S6–S7/R1"),
    "positional_fibre": (lambda: GramFibre(FEATURES, 2), "F1–F5"),
    "torus_softmax": (lambda: TorusAttention(FEATURES, 2, kernel="softmax"), "Torus"),
    "torus_linear": (lambda: TorusAttention(FEATURES, 2, kernel="linear"), "Torus"),
    "torus_elliptic": (lambda: TorusAttention(FEATURES, 2, kernel="linear", elliptic=True), "Torus"),
    "lorentz_linear": (lambda: LorentzAttention(FEATURES, 2, kernel="linear"), "R1/R3"),
    "lorentz_softmax": (lambda: LorentzAttention(FEATURES, 2, kernel="softmax"), "R1/R3"),
    "feature": (lambda: FeatureTransport(FEATURES), "E1 feature warp"),
}
MECHANISMS = ("adaptive_cayley", "positional_fibre", "torus_elliptic", "lorentz_linear")


class Composition(nn.Module):
    def __init__(self, expressions):
        super().__init__()
        self.layers = nn.ModuleList(PRIMITIVES[name][0]() for name in expressions)
        with torch.no_grad():
            for layer in self.layers:
                if isinstance(layer, FeatureTransport):
                    for parameter in layer.parameters():
                        parameter.normal_(0, 0.21)

    @staticmethod
    def _apply_layers(x, transforms):
        logdet = x.new_zeros(x.shape[:-2])
        for transform in transforms:
            x, increment = transform(x)
            logdet = logdet + increment
        return x, logdet

    def forward(self, x):
        return self._apply_layers(x, self.layers)

    def inverse(self, y):
        return self._apply_layers(y, (layer.inverse for layer in reversed(self.layers)))


@torch.no_grad()
def timing(model):
    x = torch.randn(4, 64, FEATURES, dtype=torch.float64)
    for _ in range(5):
        model.inverse(model(x)[0])
    measurements = []
    for _ in range(9):
        started = time.perf_counter_ns()
        for _ in range(8):
            model.inverse(model(x)[0])
        measurements.append((time.perf_counter_ns() - started) / 8000)
    return statistics.median(measurements)


def evaluate(expressions):
    errors = (
        "forward_logdet_error", "inverse_logdet_error", "inverse_jacobian_product_error",
        "inverse_forward_relative", "forward_inverse_independent_relative",
    )
    assembled = []
    times = []
    for seed in (17, 91):
        torch.manual_seed(seed)
        model = Composition(expressions).double()
        points = torch.randn(3, 5, FEATURES, dtype=torch.float64)
        points[1, 0] = points[1, 1]
        points[2] *= 8
        independent = torch.randn_like(points) * 1.7
        assembled.extend(examine(model, x, y) for x, y in zip(points, independent))
        times.append(timing(model))
    condition = max(case["condition"] for case in assembled)
    discrepancy = max(case[key] for case in assembled for key in errors)
    return {
        "gate": "passed_numerical_screen" if discrepancy < 1e-6 else "failed_numerical_screen",
        "worst_discrepancy": discrepancy,
        "worst_condition": condition,
        "max_tested_off_token_derivative_change": max(c["cross_token_change_first_from_last"] for c in assembled),
        "max_tested_span_drift": max(c["column_span_drift"] for c in assembled),
        "observed_volume_change": any(abs(c["forward_full_logdet"]) > 1e-7 for c in assembled),
        "cpu_roundtrip_median_microseconds": statistics.median(times),
        "seeds": [17, 91],
    }


def objectives(record):
    measured = record["evaluation"]
    return (
        measured["worst_condition"],
        measured["cpu_roundtrip_median_microseconds"],
        -int(measured["observed_volume_change"]),
        -int(measured["max_tested_span_drift"] > 1e-5),
        -int(measured["max_tested_off_token_derivative_change"] > 1e-5),
    )


def frontier(records):
    eligible = [r for r in records if r["evaluation"]["gate"] == "passed_numerical_screen"]
    nondominated = []
    for record in eligible:
        target = objectives(record)
        comparisons = [objectives(other) for other in eligible if other != record]
        if not any(all(a <= b for a, b in zip(source, target)) and source != target for source in comparisons):
            nondominated.append(record)
    return nondominated


def main():
    torch.set_num_threads(2)
    records = []
    seen = set()

    def add(expressions, generation, parent, mutation):
        if expressions in seen:
            return
        seen.add(expressions)
        record = {
            "id": "__".join(expressions), "generation": generation, "modules": list(expressions),
            "parent": parent, "mutation": mutation,
            "proof_dependencies": [PRIMITIVES[name][1] for name in expressions],
            "evaluation": evaluate(expressions),
        }
        records.append(record)
        print(record["id"], record["evaluation"]["gate"], flush=True)

    for name in ("seed", "positional_fibre", "torus_softmax", "lorentz_softmax"):
        add((name,), 0, None, "founder")
    for source, target, mutation in (
        ("seed", "compact_exponential", "feature_side_exponential"),
        ("seed", "unbounded_cayley", "rational_map_replacement"),
        ("unbounded_cayley", "adaptive_cayley", "normalize_generator_and_condition_heads"),
        ("torus_softmax", "torus_linear", "factor_associative_kernel"),
        ("torus_linear", "torus_elliptic", "conjugate_compact_action"),
        ("lorentz_softmax", "lorentz_linear", "factor_invariant_kernel"),
    ):
        add((target,), 1, source, mutation)
    elite = frontier(records)
    for record in elite:
        expressions = tuple(record["modules"])
        add(("feature", *expressions), 2, record["id"], "prepend_pointwise_transport")
        for mechanism in MECHANISMS:
            if mechanism not in expressions:
                add((*expressions, mechanism), 2, record["id"], "compose_complementary_invariants")
                break
    for mechanism in MECHANISMS:
        add(("feature", mechanism, "feature"), 2, mechanism, "place_between_feature_mixing")
    RESULTS.mkdir(parents=True, exist_ok=True)
    failed = [{
        "id": "average_opposing_seed_heads", "generation": 1, "parent": "seed",
        "mutation": "arithmetic_head_aggregation",
        "proof_obligation": "global injectivity",
        "failure_witness": "N=D=2, skew score yields opposing quarter turns at X=I; both I and 0 map to 0",
        "gate": "rejected_by_counterexample",
    }]
    (RESULTS / "population.json").write_text(json.dumps(records + failed, indent=2) + "\n", encoding="utf-8")
    selected = {
        "selection_rule": "Pareto with measured conditioning/time and binary tested capacity axes",
        "sample_scope": "fixed random weights and samples; proof obligations remain independent",
        "ids": [record["id"] for record in frontier(records)],
    }
    (RESULTS / "frontier.json").write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
