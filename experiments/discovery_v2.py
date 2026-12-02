import json
from pathlib import Path

import torch

from experiments.discovery import FEATURES, PRIMITIVES, evaluate, frontier
from src.candidates.edge import EdgeAttention
from src.candidates.projective_pair import ProjectivePairAttention
from src.candidates.radial_pair import RadialPairAttention


ROOT = Path(__file__).parent / "results"
OUTPUT = ROOT / "discovery_v2"
PRIMITIVES.update({
    "relative_phase": (lambda: EdgeAttention(FEATURES, width=4, kernel="linear", relative=True, balanced=True), "P1–P5"),
    "sorted_phase": (lambda: EdgeAttention(FEATURES, width=4, kernel="linear", relative=True, balanced=True,
                                          topology="sorted"), "P6–P7"),
    "complementary_radial": (lambda: RadialPairAttention(FEATURES, width=4, kernel="linear", group_size=2), "RadialPair"),
    "rank_one_projective": (lambda: ProjectivePairAttention(FEATURES, width=4, kernel="linear", group_size=2), "ProjectivePair"),
})


def main():
    torch.set_num_threads(2)
    previous = json.loads((ROOT / "discovery_v1" / "population.json").read_text(encoding="utf-8"))
    records = [row for row in previous if "evaluation" in row]
    new = []

    def add(expressions, generation, parent, mutation):
        record = {
            "id": "__".join(expressions), "generation": generation, "modules": list(expressions),
            "parent": parent, "mutation": mutation,
            "proof_dependencies": [PRIMITIVES[name][1] for name in expressions],
            "evaluation": evaluate(expressions),
        }
        new.append(record)
        print(record["id"], record["evaluation"]["gate"], flush=True)

    for candidate, parent, mutation in (
        ("relative_phase", "torus_elliptic", "act_on_two_endpoint_relative_phase"),
        ("sorted_phase", "relative_phase", "recompute_content_sort_with_smooth_gates"),
        ("complementary_radial", "relative_phase", "replace_preserved_individual_radii_with_total_energy"),
        ("rank_one_projective", "complementary_radial", "replace_diagonal_action_with_cross_endpoint_rank_one"),
    ):
        add((candidate,), 3, parent, mutation)
    for mechanism, neighbour in (
        ("relative_phase", "complementary_radial"),
        ("sorted_phase", "rank_one_projective"),
        ("rank_one_projective", "relative_phase"),
        ("complementary_radial", "adaptive_cayley"),
    ):
        add(("feature", mechanism, neighbour), 4, mechanism, "compose_alternating_fibres_and_feature_transport")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "population.json").write_text(json.dumps(new, indent=2) + "\n", encoding="utf-8")
    (OUTPUT / "frontier.json").write_text(json.dumps({
        "root_population": "experiments/results/discovery_v1/population.json",
        "selection_rule": "same FP64 gate and local Pareto as generation 1–2",
        "cross_run_latency": "CPU timings are exploratory, previous generations measured at a different time",
        "ids": [record["id"] for record in frontier(records + new)],
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
