from experiments import stage_d_anchor_capacity_fit as anchors
from experiments import stage_d_companion_characters as characters
from experiments import stage_d_sparse_banded_fit as study
from src.candidates.companion_kernel_character import FusedCompanionCharacterTransport


OUTPUT = study.OUTPUT.parent / "stage_d_fused_companion_characters_v1"
PROTOCOL = study.ROOT / "research" / "fused_character_image_protocol.md"
NAMES = {"mixed_fused": "mixed_harmonic", "independent_fused": "independent_harmonic"}
MODELS = ("anchor_full", *NAMES)
COMPARISONS = (("mixed_fused", "independent_fused"), ("mixed_fused", "anchor_full"),
               ("independent_fused", "anchor_full"))


def build(name, backend):
    model = characters.build(NAMES.get(name, name), backend)
    if name not in NAMES or backend != "fused":
        return model
    for block in model.layers:
        conjugate = block.mixer.fibre
        old = conjugate.fibre
        candidate = FusedCompanionCharacterTransport(
            old.features, bands=old.bands, heads=old.heads, width=old.width, bins=old.bins, radial=old.radial,
            companion=old.companion, max_deviation=old.max_deviation, positional=old.positional,
            shift=old.shift, spline_builder=old.spline_builder, geometry=old.geometry, order=old.order,
        )
        candidate.load_state_dict(old.state_dict())
        conjugate.fibre = candidate
    return model


def readiness():
    return anchors.readiness(build, tuple(NAMES))


def main():
    study.BUDGETS = ("wall_time",)
    study.STEPS = characters.STEPS
    study.run(OUTPUT, PROTOCOL, MODELS, build, readiness, COMPARISONS)


if __name__ == "__main__":
    main()
