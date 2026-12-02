import math

import torch

from experiments.stage_d_gram_lift import CONFIG as BASE_CONFIG
from experiments.stage_d_gram_lift import ROOT, run
from src.architectures.fit import SequenceFlow
from src.architectures.hybrid import Composition
from src.architectures.spectral_torus import SpectralTorus
from src.architectures.spline_transport import SplineFeatureTransport
from src.candidates.attention_kernel import bounded_attention
from src.candidates.paired_token_rotation import PairedTokenRotation


OUTPUT = ROOT / "stage_d_paired_exchange_v1"
CONFIG = {
    **BASE_CONFIG,
    "models": ["static_patch_pairs", "mean_query_patch_pairs", "linear_patch_pairs"],
    "pair_width": 3,
    "pair_heads": 2,
    "patch_lattice": 7,
    "pair_schedule": [[0, 0], [1, 0], [0, 1], [1, 1]],
}


def patch_pairing(size, axis, parity):
    lattice = torch.arange(size**2).reshape(size, size)
    if axis == 1:
        lattice = lattice.mT
    left = lattice[:, parity:-1:2]
    right = lattice[:, parity + 1::2]
    pairs = torch.stack((left, right), dim=-1).flatten()
    remaining = torch.ones(size**2, dtype=torch.bool)
    remaining[pairs] = False
    return torch.cat((pairs, torch.arange(size**2)[remaining])), left.numel()


class PatchPairRotation(PairedTokenRotation):
    def __init__(self, features, mode, stage):
        super().__init__(features, heads=CONFIG["pair_heads"], width=CONFIG["pair_width"], level=stage)
        self.mode = mode
        order, self.pair_count = patch_pairing(CONFIG["patch_lattice"], *CONFIG["pair_schedule"][stage])
        self.register_buffer("patch_order", order, persistent=False)
        if mode == "static_patch_pairs":
            del self.project
            del self.output

    def _pairing(self, positions):
        if positions.numel() == self.patch_order.numel():
            return self.patch_order, self.pair_count
        return super()._pairing(positions)

    def _angles(self, pair):
        if self.mode == "static_patch_pairs":
            return math.pi * self.base_angle.to(pair).tanh().expand(*pair.shape[:-2], -1)
        return super()._angles(pair)

    def _context(self, query, key, value):
        if self.mode == "mean_query_patch_pairs":
            mean_query = query.mean(dim=-2, keepdim=True).expand_as(query)
            return bounded_attention(mean_query, key, value, self.kernel)
        return super()._context(query, key, value)


def build_model(name):
    features = CONFIG["patch_size"]**2
    stages = iter(range(CONFIG["depth"]))

    def mixer_factory():
        angular = SpectralTorus(features, rank=CONFIG["spectral_rank"], width=CONFIG["spectral_width"])
        with torch.random.fork_rng(devices=[]):
            rotation = PatchPairRotation(features, name, next(stages))
        return Composition([rotation, angular])

    def spline_factory(width):
        return SplineFeatureTransport(width, bins=CONFIG["bins"], bound=CONFIG["bound"])

    return SequenceFlow(features, mixer_factory, CONFIG["depth"], feature_factory=spline_factory)


def main():
    run(CONFIG, OUTPUT, build_model)


if __name__ == "__main__":
    main()
