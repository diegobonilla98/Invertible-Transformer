from experiments import stage_d_anchor_capacity_fit as anchors
from experiments import stage_d_mnist_companion_frames as digits
from experiments import stage_d_sparse_banded_fit as study
from src.candidates.fused_contextual_frame import FusedContextualCompanionFrameTransport


OUTPUT = study.OUTPUT.parent / "stage_d_mnist_fused_contextual_frame_v1"
PROTOCOL = study.ROOT / "research" / "mnist_fused_contextual_frame_protocol.md"
MODELS = ("center_matched", "contextual_torus", "contextual_fused")
COMPARISONS = (("contextual_fused", "contextual_torus"), ("contextual_fused", "center_matched"),
               ("contextual_torus", "center_matched"))


def build(name, backend):
    base = digits.build("contextual_torus" if name == "contextual_fused" else name, backend)
    if name != "contextual_fused" or backend != "fused":
        return base
    conjugate = base.layers[0].mixer.fibre
    part = conjugate.fibre
    changed = FusedContextualCompanionFrameTransport(
        part.features, bands=part.bands, heads=part.heads, width=part.width, bins=part.bins, radial=part.radial,
        companion=part.companion, max_deviation=part.max_deviation, positional=part.positional, shift=part.shift,
        spline_builder=part.spline_builder, fused=True, geometry=part.geometry, order=part.order, learn_core=True,
        guard_inner=part.guard_inner, frame_cap=part.frame_cap,
    )
    changed.load_state_dict(part.state_dict())
    conjugate.fibre = changed
    return base


def readiness():
    return anchors.readiness(build, ("contextual_fused",))


def main():
    study.BUDGETS = ("wall_time",)
    digits.execute(OUTPUT, MODELS, build, readiness, COMPARISONS, PROTOCOL)


if __name__ == "__main__":
    main()
