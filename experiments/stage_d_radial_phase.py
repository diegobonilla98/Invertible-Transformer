from functools import partial

import torch

from experiments.stage_d_compact_radial import TIME_CONFIG as BASE_CONFIG
from experiments.stage_d_compact_radial import build_model as radial_model
from experiments.stage_d_gram_lift import ROOT, run
from src.architectures.fused_quadratic_spline import fused_quadratic_spline
from src.candidates.radial_phase_transport import RadialPhaseTransport


OUTPUT = ROOT / "stage_d_radial_phase_time_v1"
CONFIG = {**BASE_CONFIG, "models": ["dense_fused", "pair_polar_reference", "radial_only",
                                   "phase_rotation", "phase_mobius"], "seeds": [829, 839, 853],
          "initial_phase": 0.35, "wall_time_seconds": 15.0}


def radial_phase(features, level, mode):
    return RadialPhaseTransport(
        features, heads=2, width=CONFIG["radial_width"], bins=CONFIG["pair_bins"], inner=CONFIG["radial_inner"],
        outer=CONFIG["radial_outer"], max_deviation=CONFIG["pair_max_deviation"], positional=CONFIG["pair_positional"],
        shift=level // 2, readout_scale=CONFIG["radial_readout_scale"], spline_builder=fused_quadratic_spline,
        phase_mode=mode, initial_phase=CONFIG["initial_phase"],
    )


def build_model(name):
    if not name.startswith("phase_"):
        return radial_model(name)
    return radial_model("radial_only", radial_factory=partial(radial_phase, mode=name.removeprefix("phase_")))


def main():
    torch.set_num_threads(2)
    for name in CONFIG["models"]:
        print(f"{name} {sum(p.numel() for p in build_model(name).parameters()):,} parameters", flush=True)
    run(CONFIG, OUTPUT, build_model)


if __name__ == "__main__":
    main()
