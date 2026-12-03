from experiments import stage_d_anchor_capacity_fit as anchors
from experiments import stage_d_companion_characters as characters
from experiments import stage_d_sparse_banded_fit as study
from experiments.companion_character_image_diagnostics import run as diagnose
from src.candidates.mixed_companion_harmonic import MixedCompanionHarmonicTransport


OUTPUT = study.OUTPUT.parent / "stage_d_equal_angle_companion_v1"
PROTOCOL = study.ROOT / "research" / "equal_angle_companion_image_protocol.md"
HARMONICS = {"equal_angle": "interference", "independent_quotients": "independent"}
MODELS = ("anchor_full", *HARMONICS)
COMPARISONS = (("equal_angle", "independent_quotients"), ("equal_angle", "anchor_full"),
               ("independent_quotients", "anchor_full"))


def build(name, backend):
    model = characters.build("ball_angular" if name in HARMONICS else name, backend)
    if name not in HARMONICS:
        return model
    for block in model.layers:
        conjugate = block.mixer.fibre
        old = conjugate.fibre
        candidate = MixedCompanionHarmonicTransport(
            old.features, bands=old.bands, heads=old.heads, width=old.width, bins=old.bins, radial=old.radial,
            companion=old.companion, max_deviation=old.max_deviation, positional=old.positional,
            shift=old.shift, spline_builder=old.spline_builder, harmonic_mode=HARMONICS[name],
        )
        candidate.load_state_dict(old.state_dict())
        conjugate.fibre = candidate
    return model


def readiness():
    return anchors.readiness(build, tuple(HARMONICS))


def main():
    study.STEPS = characters.STEPS
    study.run(OUTPUT, PROTOCOL, MODELS, build, readiness, COMPARISONS)
    if (OUTPUT / "summary.json").exists():
        diagnose(OUTPUT, tuple(HARMONICS), build)


if __name__ == "__main__":
    main()
