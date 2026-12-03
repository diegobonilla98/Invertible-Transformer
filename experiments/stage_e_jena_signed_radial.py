from pathlib import Path

from experiments import stage_e_jena_haar_residual as runner
from experiments.stage_d_feature_backend import use_fused_feature_evaluator
from src.architectures.fit import SequenceFlow
from src.architectures.spline_transport import SplineFeatureTransport
from src.candidates.compact_pair_radial import CompactPairRadialTransport


OUTPUT = Path(__file__).parent / "results" / "stage_e_jena_signed_radial_v1"
MODELS = ("signed_joint", "sign_blind", "signed_pool", "shared_linear_affine")
ACTIVE_SEED = None


class SignBlindRadial(CompactPairRadialTransport):
    def _tables(self, signature):
        even_signature = (signature.square() + 0.0001).sqrt() - 0.01
        return super()._tables(even_signature)


def build(name):
    if name == "shared_linear_affine":
        return runner.build(name)
    levels = iter(range(4))

    def mixer():
        kind = SignBlindRadial if name == "sign_blind" else CompactPairRadialTransport
        return kind(2, heads=2, width=7, bins=5, inner=(0.16, 4.2), outer=(0.08, 6.4),
                    positional=True, shift=next(levels) % 2, mean_query=name == "signed_pool", readout_scale=2.0)

    def features(width):
        return SplineFeatureTransport(width, bins=8, bound=4.0)

    return use_fused_feature_evaluator(SequenceFlow(2, mixer, 4, feature_factory=features))


def main():
    runner.main(factory=build, models=MODELS, output=OUTPUT, audit_names=("signed_joint", "sign_blind"),
                phase_probe=False, active_seed=ACTIVE_SEED)


if __name__ == "__main__":
    main()
