from experiments import stage_d_anchor_capacity_fit as anchors
from experiments import stage_d_ball_companion_fit as balls
from experiments import stage_d_sparse_banded_fit as study
from experiments.stage_d_banded_pair_polar import RescaledBandChart
from src.candidates.fourth_norm_companion import FourthNormCompanionTransport


OUTPUT = study.OUTPUT.parent / "stage_d_fourth_norm_companion_fit_v1"
PROTOCOL = study.ROOT / "research" / "fourth_norm_image_protocol_as_registered.md"
MODELS = ("anchor_full", "ball_angular", "fourth_norm")
COMPARISONS = (("fourth_norm", "ball_angular"), ("fourth_norm", "anchor_full"), ("ball_angular", "anchor_full"))


def build(name, backend):
    if name != "fourth_norm":
        return balls.build(name, backend)
    model = balls.build("ball_angular", backend)
    for block in model.layers:
        old = block.mixer.fibre.fibre
        primitive = FourthNormCompanionTransport(
            old.features, bands=old.bands, heads=old.heads, width=old.width, bins=old.bins, radial=old.radial,
            companion=old.companion, max_deviation=old.max_deviation, positional=old.positional,
            shift=old.shift, spline_builder=old.spline_builder,
        )
        primitive.load_state_dict(old.state_dict())
        block.mixer.fibre = RescaledBandChart(primitive, 1)
    return model


def readiness():
    return anchors.readiness(build, ("fourth_norm",))


def main():
    study.run(OUTPUT, PROTOCOL, MODELS, build, readiness, COMPARISONS)


if __name__ == "__main__":
    main()
