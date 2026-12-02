import torch

from experiments.stage_d_gram_lift import CONFIG as BASE_CONFIG
from experiments.stage_d_gram_lift import ROOT, run
from src.architectures.fit import SequenceFlow
from src.architectures.hybrid import Composition
from src.architectures.spectral_torus import SpectralTorus
from src.architectures.spline_transport import SplineFeatureTransport, SplineTransport
from src.candidates.directional_gram import DirectionalGramAttention
from src.candidates.gram_adaptive import GramAdaptive
from src.candidates.moving_fibre_spline import MovingFibreSpline
from src.candidates.singular_value import SingularValueTransport


OUTPUT = ROOT / "stage_d_gram_followup_v1"
CONFIG = {
    **BASE_CONFIG,
    "models": ["extra_pointwise_spline", "moving_fibre_spline", "weighted_two_probe", "directional_probe",
               "normalized_singular"],
    "residual_weight": 1 / 16,
    "directional_heads": 2,
    "directional_width": 6,
}


def build_model(name):
    features = CONFIG["patch_size"]**2

    def additional():
        if name == "extra_pointwise_spline":
            return SplineTransport(features, bins=CONFIG["bins"], bound=CONFIG["bound"])
        if name == "moving_fibre_spline":
            return MovingFibreSpline(features, bins=CONFIG["bins"], bound=CONFIG["bound"])
        if name == "weighted_two_probe":
            return Composition([GramAdaptive(features, strength=0, residual_weight=CONFIG["residual_weight"])
                                for _ in range(2)])
        if name == "directional_probe":
            return DirectionalGramAttention(
                features, width=CONFIG["directional_width"], heads=CONFIG["directional_heads"], kernel="linear",
                residual_weight=CONFIG["residual_weight"], positional=True,
            )
        if name == "normalized_singular":
            return SingularValueTransport(initial_a=1.0, backend="gram", normalize_by_size=True)
        raise ValueError(f"unknown follow-up model {name}")

    def mixer_factory():
        context = SpectralTorus(features, rank=CONFIG["spectral_rank"], width=CONFIG["spectral_width"])
        with torch.random.fork_rng(devices=[]):
            chart = additional()
        return Composition([chart, context])

    def spline_factory(width):
        return SplineFeatureTransport(width, bins=CONFIG["bins"], bound=CONFIG["bound"])

    return SequenceFlow(features, mixer_factory, CONFIG["depth"], feature_factory=spline_factory)


def main():
    run(CONFIG, OUTPUT, build_model)


if __name__ == "__main__":
    main()
