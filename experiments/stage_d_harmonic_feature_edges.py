import torch

from experiments.benchmark_fused_knots import use_fused_knots
from experiments.stage_d_compact_radial import TIME_CONFIG as BASE_CONFIG
from experiments.stage_d_compact_radial import build_model as radial_reference
from experiments.stage_d_compact_radial import build_radial_primitive
from experiments.stage_d_feature_backend import use_fused_feature_evaluator
from experiments.stage_d_gram_lift import ROOT, run
from experiments.stage_d_grouped_fibre import LatticeGroupedFibre
from src.architectures.fit import SequenceFlow
from src.architectures.hybrid import Composition
from src.architectures.positional_spline import PositionalSplineFeatureTransport
from src.candidates.harmonic_feature_edges import HarmonicFeatureEdges


OUTPUT = ROOT / "stage_d_harmonic_feature_edges_time_v1"
CONFIG = {**BASE_CONFIG, "models": ["dense_fused", "pair_polar_reference", "radial_only", "harmonic_first",
                                   "harmonic_alternating", "harmonic_radial"],
          "seeds": [967, 971, 977], "edge_width": 12, "hybrid_edge_width": 7, "edge_schedule": [0, 0, 1, 1],
          "radial_levels": [0, 3]}


def build_model(name):
    if not name.startswith("harmonic"):
        return radial_reference(name)
    features = CONFIG["patch_size"]**2
    stages = iter(range(CONFIG["depth"]))
    hybrid = name == "harmonic_radial"
    width = CONFIG["hybrid_edge_width"] if hybrid else CONFIG["edge_width"]

    def mixer_factory():
        stage = next(stages)
        order = 1 if name == "harmonic_first" else 1 + stage % 2
        edge = HarmonicFeatureEdges(features, level=CONFIG["edge_schedule"][stage], width=width, order=order)
        if hybrid and stage in CONFIG["radial_levels"]:
            with torch.random.fork_rng(devices=[]):
                chart = build_radial_primitive(features, stage)
            edge = Composition([chart, edge])
        return LatticeGroupedFibre(edge, CONFIG["pair_lattice_size"], stage % 2 == 1)

    def spline_factory(width):
        return PositionalSplineFeatureTransport(width, bins=CONFIG["bins"], bound=CONFIG["bound"],
                                                reference_tokens=CONFIG["reference_tokens"])

    model = SequenceFlow(features, mixer_factory, CONFIG["depth"], feature_factory=spline_factory)
    return use_fused_feature_evaluator(use_fused_knots(model))


def main():
    for name in CONFIG["models"]:
        print(f"{name} {sum(parameter.numel() for parameter in build_model(name).parameters()):,} parameters", flush=True)
    run(CONFIG, OUTPUT, build_model)


if __name__ == "__main__":
    main()
