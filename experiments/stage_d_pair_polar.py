import torch

from experiments.benchmark_fused_knots import use_fused_knots
from experiments.stage_d_gram_lift import ROOT, run
from experiments.stage_d_grouped_fibre import LatticeGroupedFibre
from experiments.stage_d_positional_spline import CONFIG as BASE_CONFIG
from experiments.stage_d_positional_spline import build_model as positional_model
from src.architectures.fit import SequenceFlow
from src.architectures.hybrid import Composition
from src.architectures.positional_spline import PositionalSplineFeatureTransport
from src.architectures.spectral_torus import SpectralTorus
from src.candidates.pair_polar_transport import PairPolarTransport


OUTPUT = ROOT / "stage_d_pair_polar_v1"
WALL_OUTPUT = ROOT / "stage_d_pair_polar_wall_v1"
CONFIG = {
    **BASE_CONFIG,
    "models": ["position_coupling", "position_grouped_rqs", "position_pair_polar", "position_pair_polar_torus"],
    "pair_inner": [1.55, 1.55, 1.05],
    "pair_outer": [2.60, 2.60, 2.35],
    "pair_width": 10,
    "hybrid_pair_width": 5,
    "pair_positional": True,
    "pair_lattice_size": 7,
    "pair_bins": 6,
    "pair_max_deviation": 0.8,
    "spline_backend": "fused rational spline knots, native quadratic pair chart",
}
WALL_CONFIG = {**CONFIG, "steps": 10000, "wall_time_seconds": 15.0}


def build_model(name):
    if name in ("position_coupling", "position_grouped_rqs"):
        return use_fused_knots(positional_model(name))
    hybrid = name == "position_pair_polar_torus"
    features = CONFIG["patch_size"]**2
    stages = iter(range(CONFIG["depth"]))

    def mixer_factory():
        level = next(stages)
        width = CONFIG["hybrid_pair_width"] if hybrid else CONFIG["pair_width"]
        if hybrid:
            angular = SpectralTorus(features, rank=CONFIG["spectral_rank"], width=CONFIG["spectral_width"])
        with torch.random.fork_rng(devices=[]):
            primitive = PairPolarTransport(features, heads=2, width=width, bins=CONFIG["pair_bins"],
                                           inner=CONFIG["pair_inner"], outer=CONFIG["pair_outer"],
                                           max_deviation=CONFIG["pair_max_deviation"],
                                           positional=CONFIG["pair_positional"], shift=level // 2)
        pair = LatticeGroupedFibre(primitive, CONFIG["pair_lattice_size"], transpose_lattice=level % 2 == 1)
        return Composition([pair, angular]) if hybrid else pair

    def spline_factory(width):
        return PositionalSplineFeatureTransport(width, bins=CONFIG["bins"], bound=CONFIG["bound"],
                                                reference_tokens=CONFIG["reference_tokens"])

    return use_fused_knots(SequenceFlow(features, mixer_factory, CONFIG["depth"], feature_factory=spline_factory))


def main():
    for name in CONFIG["models"]:
        print(f"{name} {sum(p.numel() for p in build_model(name).parameters()):,} parameters", flush=True)
    run(CONFIG, OUTPUT, build_model)
    run(WALL_CONFIG, WALL_OUTPUT, build_model)


if __name__ == "__main__":
    main()
