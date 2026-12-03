from experiments import stage_d_anchor_capacity_fit as anchors
from experiments import stage_d_sparse_banded_fit as study
from experiments.stage_d_banded_pair_polar import RescaledBandChart
from src.candidates.ball_companion_transport import BallCompanionTransport


OUTPUT = study.OUTPUT.parent / "stage_d_ball_companion_fit_v1"
PROTOCOL = study.ROOT / "research" / "ball_companion_image_protocol.md"
MODES = {"ball_angular": "angular", "ball_rotation": "rotation", "extra_coordinate": "coordinate"}
CANDIDATES = tuple(MODES)
MODELS = ("anchor_full", *CANDIDATES, "dense_coupling")
COMPARISONS = (("ball_angular", "anchor_full"), ("ball_angular", "ball_rotation"),
               ("ball_angular", "extra_coordinate"), ("ball_angular", "dense_coupling"),
               ("ball_rotation", "anchor_full"), ("extra_coordinate", "anchor_full"))


def build(name, backend):
    if name not in MODES:
        return anchors.build(name, backend)
    model = anchors.build("anchor_full", backend)
    for block in model.layers:
        old = block.mixer.fibre.fibre
        primitive = BallCompanionTransport(
            old.features, mode=MODES[name], bands=old.bands, heads=old.heads, width=old.width,
            bins=old.bins, radial=old.radial, companion=old.companion, max_deviation=old.max_deviation,
            positional=old.positional, shift=old.shift, spline_builder=old.spline_builder,
        )
        block.mixer.fibre = RescaledBandChart(primitive, 1)
    return model


def readiness():
    return anchors.readiness(build, CANDIDATES)


def main():
    study.run(OUTPUT, PROTOCOL, MODELS, build, readiness, COMPARISONS)


if __name__ == "__main__":
    main()
