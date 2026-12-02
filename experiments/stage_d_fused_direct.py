import torch

from experiments.benchmark_fused_knots import use_fused_knots
from experiments.stage_d_gram_lift import run
from experiments.stage_d_grouped_fibre import LatticeGroupedFibre
from experiments.stage_d_pair_polar import ROOT, WALL_CONFIG as BASE_CONFIG
from experiments.stage_d_pair_polar import build_model as base_model
from src.architectures.fit import SequenceFlow
from src.architectures.fused_quadratic_spline import fused_quadratic_spline
from src.architectures.hybrid import Composition
from src.architectures.positional_spline import PositionalSplineFeatureTransport
from src.architectures.spectral_torus import SpectralTorus
from src.candidates.pair_polar_transport import PairPolarTransport


OUTPUT = ROOT / "stage_d_fused_direct_v1"
CONFIG = {
    **BASE_CONFIG,
    "models": ["dense_coupling", "linear_coupling", "fused_four_torus", "fused_two_torus", "fused_no_torus"],
    "seeds": [503, 509, 521],
    "wall_time_seconds": 15.0,
    "spline_backend": "fused RQS knots and fused quadratic pair chart",
    "two_torus_blocks": [0, 3],
    "two_torus_pair_width": 8,
    "reference_fourier_basis": True,
}


def build_model(name):
    if name.endswith("_coupling"):
        model = base_model("position_coupling")
        if name == "linear_coupling":
            for block in model.layers:
                block.mixer.kernel = "linear"
        return model
    features = CONFIG["patch_size"]**2
    stages = iter(range(CONFIG["depth"]))

    def mixer_factory():
        level = next(stages)
        use_torus = name == "fused_four_torus" or (name == "fused_two_torus" and level in CONFIG["two_torus_blocks"])
        width = {"fused_four_torus": CONFIG["hybrid_pair_width"], "fused_two_torus": CONFIG["two_torus_pair_width"],
                 "fused_no_torus": CONFIG["pair_width"]}[name]
        if use_torus:
            angular = SpectralTorus(features, rank=CONFIG["spectral_rank"], width=CONFIG["spectral_width"],
                                    reference_tokens=CONFIG["reference_tokens"])
        with torch.random.fork_rng(devices=[]):
            primitive = PairPolarTransport(
                features, heads=2, width=width, bins=CONFIG["pair_bins"], inner=CONFIG["pair_inner"],
                outer=CONFIG["pair_outer"], max_deviation=CONFIG["pair_max_deviation"],
                positional=CONFIG["pair_positional"], shift=level // 2, spline_builder=fused_quadratic_spline,
            )
        pair = LatticeGroupedFibre(primitive, CONFIG["pair_lattice_size"], level % 2 == 1)
        return Composition([pair, angular]) if use_torus else pair

    def spline_factory(width):
        return PositionalSplineFeatureTransport(width, bins=CONFIG["bins"], bound=CONFIG["bound"],
                                                reference_tokens=CONFIG["reference_tokens"])

    return use_fused_knots(SequenceFlow(features, mixer_factory, CONFIG["depth"], feature_factory=spline_factory))


def main():
    for name in CONFIG["models"]:
        print(f"{name} {sum(p.numel() for p in build_model(name).parameters()):,} parameters", flush=True)
    run(CONFIG, OUTPUT, build_model)


if __name__ == "__main__":
    main()
