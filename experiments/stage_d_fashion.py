from pathlib import Path

from experiments.stage_d_mnist import CONFIG, make_model as build_coupling
from experiments.stage_d_mnist_extension import run
from experiments.stage_d_mnist_spectral import RANK, make_model as build_fixed_spectral
from src.architectures.fit import SequenceFlow
from src.architectures.spectral_torus import SpectralTorus


ROOT = Path(__file__).parent
OUTPUT = ROOT / "results" / "stage_d_fashion_v1"
PLOTS = ROOT / "plots" / "stage_d_fashion"
CACHE = ROOT.parent / ".cache" / "fashion_mnist"
MIRROR = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
FILES = {
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
}
MODELS = ["matched_coupling", "spectral_conjugated", "learned_modes"]


def make_model(name):
    if name == "matched_coupling":
        return build_coupling(name)
    if name == "spectral_conjugated":
        return build_fixed_spectral(name)
    if name != "learned_modes":
        raise ValueError(f"unknown confirmatory model {name}")
    features = CONFIG["patch_size"]**2
    return SequenceFlow(
        features, lambda: SpectralTorus(features, rank=RANK, width=16, learned_modes=True), CONFIG["depth"]
    )


def main():
    run(MODELS, make_model, OUTPUT, PLOTS, cache=CACHE, mirror=MIRROR, files=FILES, dataset="Fashion-MNIST")


if __name__ == "__main__":
    main()
