from experiments import stage_d_anchor_capacity_fit as anchors
from experiments import stage_d_companion_characters as characters
from experiments import stage_d_sparse_banded_fit as study
from src.candidates.companion_kernel import FusedBallCompanionTransport


OUTPUT = study.OUTPUT.parent / "stage_d_fused_companion_replay_v1"
PROTOCOL = study.ROOT / "research" / "fused_companion_image_protocol.md"
MODELS = ("anchor_full", "ball_angular", "ball_fused")
COMPARISONS = (("ball_fused", "ball_angular"), ("ball_fused", "anchor_full"), ("ball_angular", "anchor_full"))


def build(name, backend):
    model = characters.build("ball_angular" if name == "ball_fused" else name, backend)
    if name != "ball_fused" or backend != "fused":
        return model
    for block in model.layers:
        conjugate = block.mixer.fibre
        old = conjugate.fibre
        candidate = FusedBallCompanionTransport(
            old.features, bands=old.bands, heads=old.heads, width=old.width, bins=old.bins, radial=old.radial,
            companion=old.companion, max_deviation=old.max_deviation, positional=old.positional,
            shift=old.shift, spline_builder=old.spline_builder,
        )
        candidate.load_state_dict(old.state_dict())
        conjugate.fibre = candidate
    return model


def readiness():
    return anchors.readiness(build, ("ball_fused",))


def main():
    study.STEPS = characters.STEPS
    study.run(OUTPUT, PROTOCOL, MODELS, build, readiness, COMPARISONS)


if __name__ == "__main__":
    main()
