import math

import torch
from torch import nn

from experiments.benchmark_fused_knots import use_fused_knots
from experiments.stage_d_gram_lift import ROOT, run
from experiments.stage_d_grouped_fibre import LatticeGroupedFibre
from experiments.stage_d_pair_polar import CONFIG as BASE_CONFIG
from experiments.stage_d_pair_polar import build_model as base_model
from src.architectures.fit import SequenceFlow
from src.architectures.hybrid import Composition
from src.architectures.positional_spline import PositionalSplineFeatureTransport
from src.architectures.spectral_torus import SpectralTorus
from src.candidates.banded_pair_polar_transport import BandedPairPolarTransport


OUTPUT = ROOT / "stage_d_banded_pair_polar_v1"
BAND_COUNTS = {"position_band2": (2, 9), "position_band4": (4, 7), "position_band8": (8, 5),
               "position_band4_torus": (4, 4)}
CONFIG = {**BASE_CONFIG, "models": ["position_coupling", "position_pair_polar", "position_pair_polar_torus",
                                   *BAND_COUNTS],
          "bands_and_head_widths": {name: list(options) for name, options in BAND_COUNTS.items()},
          "band_guard_rescale": "sqrt(number of bands) conjugation in both directions"}


class RescaledBandChart(nn.Module):
    def __init__(self, fibre, bands):
        super().__init__()
        self.fibre = fibre
        self.factor = math.sqrt(bands)

    def forward(self, x):
        y, logdet = self.fibre(x * self.factor)
        return y / self.factor, logdet

    def inverse(self, y):
        x, logdet = self.fibre.inverse(y * self.factor)
        return x / self.factor, logdet


def build_model(name):
    if name not in BAND_COUNTS:
        return base_model(name)
    hybrid = name.endswith("torus")
    bands, width = BAND_COUNTS[name]
    features = CONFIG["patch_size"]**2
    stages = iter(range(CONFIG["depth"]))

    def mixer_factory():
        level = next(stages)
        if hybrid:
            angular = SpectralTorus(features, rank=CONFIG["spectral_rank"], width=CONFIG["spectral_width"])
        with torch.random.fork_rng(devices=[]):
            primitive = BandedPairPolarTransport(
                features, bands=bands, heads=2, width=width, bins=CONFIG["pair_bins"], inner=CONFIG["pair_inner"],
                outer=CONFIG["pair_outer"], max_deviation=CONFIG["pair_max_deviation"],
                positional=CONFIG["pair_positional"], shift=level // 2,
            )
        pair = LatticeGroupedFibre(RescaledBandChart(primitive, bands), CONFIG["pair_lattice_size"], level % 2 == 1)
        return Composition([pair, angular]) if hybrid else pair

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
