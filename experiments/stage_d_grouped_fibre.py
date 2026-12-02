import torch
from torch import nn

from experiments.stage_d_gram_lift import CONFIG as BASE_CONFIG
from experiments.stage_d_gram_lift import ROOT, run
from src.architectures.fit import SequenceFlow
from src.architectures.hybrid import Composition
from src.architectures.spectral_torus import SpectralTorus
from src.architectures.spline_transport import SplineFeatureTransport
from src.candidates.grouped_moving_fibre_spline import GroupedMovingFibreSpline
from src.candidates.grouped_quadratic_fibre import GroupedQuadraticFibre


OUTPUT = ROOT / "stage_d_grouped_fibre_v1"
CONFIG = {
    **BASE_CONFIG,
    "models": ["grouped_rqs", "grouped_quadratic_mean", "grouped_quadratic"],
    "fibre_group_size": 7,
    "fibre_heads": 2,
    "fibre_rqs_width": 3,
    "fibre_quadratic_width": 5,
    "fibre_max_slope_deviation": 0.8,
}


class LatticeGroupedFibre(nn.Module):
    def __init__(self, fibre, group_size, transpose_lattice):
        super().__init__()
        self.fibre = fibre
        self.group_size = group_size
        self.transpose_lattice = transpose_lattice

    def _chart(self, x):
        if not self.transpose_lattice or x.shape[-2] != self.group_size**2:
            return x
        matrix = x.unflatten(-2, (self.group_size, self.group_size))
        return matrix.transpose(-3, -2).flatten(-3, -2)

    def forward(self, x):
        y, det = self.fibre(self._chart(x))
        return self._chart(y), det

    def inverse(self, y):
        x, det = self.fibre.inverse(self._chart(y))
        return self._chart(x), det


def build_model(name):
    features = CONFIG["patch_size"]**2
    stages = iter(range(CONFIG["depth"]))
    group_size = CONFIG["fibre_group_size"]

    def fibre_factory():
        options = {"group_size": group_size, "heads": CONFIG["fibre_heads"],
                   "bins": CONFIG["bins"], "bound": CONFIG["bound"]}
        if name == "grouped_rqs":
            fibre = GroupedMovingFibreSpline(features, width=CONFIG["fibre_rqs_width"], **options)
        else:
            fibre = GroupedQuadraticFibre(features, width=CONFIG["fibre_quadratic_width"],
                                         mean_query=name == "grouped_quadratic_mean",
                                         max_deviation=CONFIG["fibre_max_slope_deviation"], **options)
        return LatticeGroupedFibre(fibre, group_size, transpose_lattice=next(stages) % 2 == 1)

    def mixer_factory():
        angular = SpectralTorus(features, rank=CONFIG["spectral_rank"], width=CONFIG["spectral_width"])
        with torch.random.fork_rng(devices=[]):
            fibre = fibre_factory()
        return Composition([fibre, angular])

    def spline_factory(width):
        return SplineFeatureTransport(width, bins=CONFIG["bins"], bound=CONFIG["bound"])

    return SequenceFlow(features, mixer_factory, CONFIG["depth"], feature_factory=spline_factory)


def main():
    run(CONFIG, OUTPUT, build_model)


if __name__ == "__main__":
    main()
