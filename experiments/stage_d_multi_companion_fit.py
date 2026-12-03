from experiments import stage_d_anchor_capacity_fit as pairs
from experiments import stage_d_sparse_banded_fit as study
from experiments.stage_d_banded_pair_polar import RescaledBandChart
from src.architectures.fused_quadratic_spline import fused_quadratic_spline
from src.candidates.multi_companion_anchor import MultiCompanionAnchorTransport


OUTPUT = study.OUTPUT.parent / "stage_d_multi_companion_fit_v1"
PROTOCOL = study.ROOT / "research" / "multi_companion_image_protocol.md"
CONTROLS = ("anchor_full", "dense_coupling")
CANDIDATES = ("group_ten_masked", "group_full")
MODELS = (CONTROLS[0], *CANDIDATES, CONTROLS[1])
COMPARISONS = (("group_full", "group_ten_masked"), ("group_full", "anchor_full"),
               ("group_full", "dense_coupling"), ("group_ten_masked", "anchor_full"))


def build(name, backend):
    if name in CONTROLS:
        return pairs.build(name, backend)
    if name not in CANDIDATES:
        raise ValueError(f"unknown multi-companion arm {name}")
    model = pairs.build("anchor_full", backend)
    for block in model.layers:
        old = block.mixer.fibre.fibre
        primitive = MultiCompanionAnchorTransport(
            old.features, bands=old.bands, heads=2, width=3, bins=5, radial=old.radial, companion=old.companion,
            positional=old.positional, shift=old.shift, companion_coordinates=4 if name == "group_full" else 3,
        )
        if backend == "fused":
            primitive.spline_builder = fused_quadratic_spline
        block.mixer.fibre = RescaledBandChart(primitive, 1)
    return model


def readiness():
    return pairs.readiness(build, CANDIDATES)


def main():
    study.run(OUTPUT, PROTOCOL, MODELS, build, readiness, COMPARISONS)


if __name__ == "__main__":
    main()
