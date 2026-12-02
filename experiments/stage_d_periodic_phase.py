import torch

from experiments.stage_d_compact_radial import TIME_CONFIG as BASE_CONFIG
from experiments.stage_d_compact_radial import build_model as radial_model
from experiments.stage_d_gram_lift import ROOT, run
from experiments.stage_d_grouped_fibre import LatticeGroupedFibre
from src.architectures.hybrid import Composition
from src.candidates.periodic_mobius import PeriodicMobius


OUTPUT = ROOT / "stage_d_periodic_phase_time_v1"
CONFIG = {**BASE_CONFIG, "models": ["dense_fused", "pair_polar_reference", "radial_only",
                                   "periodic_first", "periodic_mixed"], "seeds": [919, 929, 937],
          "periodic_blocks": [0, 3], "periodic_context_width": 5, "periodic_readout_scale": 4.0}


def build_model(name):
    if not name.startswith("periodic"):
        return radial_model(name)
    model = radial_model("radial_only")
    orders = (1, 2) if name == "periodic_mixed" else (1, 1)
    for level in CONFIG["periodic_blocks"]:
        with torch.random.fork_rng(devices=[]):
            phase = PeriodicMobius(CONFIG["patch_size"]**2, orders=orders, heads=2,
                                   width=CONFIG["periodic_context_width"], positional=True,
                                   shift=level // 2, readout_scale=CONFIG["periodic_readout_scale"])
        phase = LatticeGroupedFibre(phase, CONFIG["pair_lattice_size"], level % 2 == 1)
        block = model.layers[level]
        block.mixer = Composition([block.mixer, phase])
    return model


def main():
    for name in CONFIG["models"]:
        print(f"{name} {sum(p.numel() for p in build_model(name).parameters()):,} parameters", flush=True)
    run(CONFIG, OUTPUT, build_model)


if __name__ == "__main__":
    main()
