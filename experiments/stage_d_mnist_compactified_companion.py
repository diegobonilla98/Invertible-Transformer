import torch

from experiments import stage_d_anchor_capacity_fit as anchors
from experiments import stage_d_mnist_companion_frames as digits
from experiments import stage_d_sparse_banded_fit as study
from src.candidates.ball_companion_transport import BallCompanionTransport
from src.candidates.compactified_context import CompactifiedContextTransport
from src.candidates.radial_companion_control import RadialCompanionControl


OUTPUT = study.OUTPUT.parent / "stage_d_mnist_compactified_companion_v1"
PROTOCOL = study.ROOT / "research" / "mnist_compactified_companion_protocol.md"
NAMES = {"radial": RadialCompanionControl, "coordinate": BallCompanionTransport,
         "compactified": CompactifiedContextTransport}
MODELS = ("anchor_full", *NAMES)
COMPARISONS = (("compactified", "radial"), ("compactified", "coordinate"),
               ("compactified", "anchor_full"), ("radial", "anchor_full"), ("coordinate", "anchor_full"))


def build(name, backend):
    base = digits.build("anchor_full", backend)
    if name not in NAMES:
        return base
    conjugate = base.layers[0].mixer.fibre
    old = conjugate.fibre
    extra = {"mode": "coordinate"} if name == "coordinate" else {}
    part = NAMES[name](
        old.features, bands=old.bands, heads=old.heads, width=old.width, bins=old.bins, radial=old.radial,
        companion=old.companion, max_deviation=old.max_deviation, positional=old.positional,
        shift=old.shift, spline_builder=old.spline_builder, **extra,
    )
    part.projection.load_state_dict(old.projection.state_dict())
    with torch.no_grad():
        part.base_table.copy_(old.base_table)
        expanded = part.readout.weight.reshape(old.bands, -1, old.readout.in_features)
        expanded[:, :part.scalar_channels].copy_(old.readout.weight.reshape(old.bands, -1, old.readout.in_features))
    conjugate.fibre = part
    return base


def readiness():
    return anchors.readiness(build, tuple(NAMES))


def main():
    digits.execute(OUTPUT, MODELS, build, readiness, COMPARISONS, PROTOCOL)


if __name__ == "__main__":
    main()
