import json

import torch

from experiments.benchmark_fused_knots import use_fused_knots
from experiments.stage_d_feature_backend import use_fused_feature_evaluator
from experiments.stage_d_fused_direct import CONFIG as BASE_CONFIG
from experiments.stage_d_fused_direct import build_model as reference_model
from experiments.stage_d_gram_lift import ROOT, load_split, run
from experiments.stage_d_grouped_fibre import LatticeGroupedFibre
from experiments.stage_d_mnist import preprocess
from src.architectures.fit import SequenceFlow
from src.architectures.fused_quadratic_spline import fused_quadratic_spline
from src.architectures.hybrid import Composition
from src.architectures.positional_spline import PositionalSplineFeatureTransport
from src.architectures.spectral_torus import SpectralTorus
from src.candidates.compact_pair_radial import CompactPairRadialTransport
from src.candidates.paired_token_rotation import PairedTokenRotation


UPDATE_OUTPUT = ROOT / "stage_d_compact_radial_update_v1"
TIME_OUTPUT = ROOT / "stage_d_compact_radial_time_v1"
OCCUPANCY_OUTPUT = ROOT / "stage_d_compact_radial_occupancy_v1.json"
TIME_CONFIG = {**BASE_CONFIG, "models": ["dense_fused", "linear_fused", "pair_polar_reference",
                                        "radial_only", "radial_spectral", "radial_rotary"],
               "seeds": [797, 809, 821], "alternate_model_order": True, "radial_inner": [0.25, 3.0],
               "radial_outer": [0.125, 4.0], "radial_width": 4, "radial_readout_scale": 4.0,
               "radial_directional_blocks": [0, 3], "spline_backend": "fused feature and fused quadratic"}
UPDATE_CONFIG = {key: value for key, value in TIME_CONFIG.items() if key != "wall_time_seconds"} | {"steps": 500}
REFERENCES = {"dense_fused": "dense_coupling", "linear_fused": "linear_coupling",
              "pair_polar_reference": "fused_two_torus"}


def build_radial_primitive(features, level, *, chart=CompactPairRadialTransport, mean_query=False):
    return chart(
        features, heads=2, width=TIME_CONFIG["radial_width"], bins=TIME_CONFIG["pair_bins"],
        inner=TIME_CONFIG["radial_inner"], outer=TIME_CONFIG["radial_outer"],
        max_deviation=TIME_CONFIG["pair_max_deviation"], positional=TIME_CONFIG["pair_positional"],
        mean_query=mean_query, shift=level // 2, readout_scale=TIME_CONFIG["radial_readout_scale"],
        spline_builder=fused_quadratic_spline,
    )


def build_model(name, radial_factory=build_radial_primitive):
    if name in REFERENCES:
        return use_fused_feature_evaluator(reference_model(REFERENCES[name]))
    features = TIME_CONFIG["patch_size"]**2
    stages = iter(range(TIME_CONFIG["depth"]))

    def mixer_factory():
        level = next(stages)
        with torch.random.fork_rng(devices=[]):
            radial = radial_factory(features, level)
        radial = LatticeGroupedFibre(radial, TIME_CONFIG["pair_lattice_size"], level % 2 == 1)
        if level not in TIME_CONFIG["radial_directional_blocks"] or name == "radial_only":
            return radial
        if name == "radial_spectral":
            directional = SpectralTorus(features, rank=TIME_CONFIG["spectral_rank"],
                                        width=TIME_CONFIG["spectral_width"],
                                        reference_tokens=TIME_CONFIG["reference_tokens"])
        else:
            with torch.random.fork_rng(devices=[]):
                directional = PairedTokenRotation(features, heads=2, width=8, level=level)
        return Composition([radial, directional])

    def spline_factory(width):
        return PositionalSplineFeatureTransport(width, bins=TIME_CONFIG["bins"], bound=TIME_CONFIG["bound"],
                                                reference_tokens=TIME_CONFIG["reference_tokens"])

    model = SequenceFlow(features, mixer_factory, TIME_CONFIG["depth"], feature_factory=spline_factory)
    return use_fused_feature_evaluator(use_fused_knots(model))


@torch.no_grad()
def record_occupancy():
    train, _, split_hash = load_split("cpu")
    random = torch.Generator().manual_seed(TIME_CONFIG["normalization_seed"])
    calibration = preprocess(train[:2048], random)
    mean, standard = calibration.mean(dim=(0, 1)), calibration.std(dim=(0, 1))
    example, _ = preprocess(train[2048:2560], random, mean, standard)
    rows = []
    for level in range(TIME_CONFIG["depth"]):
        primitive = build_radial_primitive(example.shape[-1], level)
        wrapper = LatticeGroupedFibre(primitive, TIME_CONFIG["pair_lattice_size"], level % 2 == 1)
        guard, active = primitive.pair_guards(wrapper._chart(example))
        rows.append({"level": level, "radial_active_fraction": active.float().mean().item(),
                     "tapered_source_fraction": ((guard > 0) & (guard < 1)).float().mean().item(),
                     "disabled_source_fraction": (guard == 0).float().mean().item()})
    OCCUPANCY_OUTPUT.write_text(json.dumps({"split_sha256": split_hash, "images": len(example),
                                           "stages": rows}, indent=2) + "\n", encoding="utf-8")


def main():
    torch.set_num_threads(2)
    for name in TIME_CONFIG["models"]:
        print(f"{name} {sum(p.numel() for p in build_model(name).parameters()):,} parameters", flush=True)
    record_occupancy()
    run(UPDATE_CONFIG, UPDATE_OUTPUT, build_model)
    run(TIME_CONFIG, TIME_OUTPUT, build_model)


if __name__ == "__main__":
    main()
