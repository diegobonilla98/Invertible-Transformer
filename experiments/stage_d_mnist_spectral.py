from pathlib import Path

from experiments.stage_d_mnist import CONFIG
from experiments.stage_d_mnist_extension import run
from src.architectures.fit import SequenceFlow
from src.architectures.hybrid import Composition
from src.architectures.spectral_torus import SpectralTorus, SpectralTransport
from src.baselines.coupling import AttentionCoupling


ROOT = Path(__file__).parent
OUTPUT = ROOT / "results" / "stage_d_mnist_spectral_v1"
PLOTS = ROOT / "plots" / "stage_d_mnist_spectral"
MODELS = ["spectral_static", "spectral_conjugated", "spectral_premix", "spectral_coupling"]
RANK = 25


def make_model(name):
    features = CONFIG["patch_size"]**2

    def factory():
        if name == "spectral_static":
            return SpectralTransport(features, rank=RANK)
        if name == "spectral_coupling":
            return Composition([SpectralTransport(features, rank=RANK),
                                AttentionCoupling(features, width=42, positional=True)])
        return SpectralTorus(features, rank=RANK, width=20, conjugate=(name == "spectral_conjugated"))

    return SequenceFlow(features, factory, CONFIG["depth"])


def main():
    run(MODELS, make_model, OUTPUT, PLOTS)


if __name__ == "__main__":
    main()
