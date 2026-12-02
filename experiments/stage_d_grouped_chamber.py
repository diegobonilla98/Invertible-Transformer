import json

import torch

from experiments.benchmark_fused_knots import use_fused_knots
from experiments.stage_d_fused_direct import CONFIG as BASE_CONFIG
from experiments.stage_d_fused_direct import build_model as optimized_model
from experiments.stage_d_gram_lift import ROOT, load_split, run
from experiments.stage_d_grouped_fibre import LatticeGroupedFibre
from experiments.stage_d_mnist import preprocess
from src.architectures.fit import SequenceFlow
from src.architectures.positional_spline import PositionalSplineFeatureTransport
from src.baselines.coupling import IdentityMixer
from src.candidates.grouped_chamber import GroupedChamberTransport


UPDATE_OUTPUT = ROOT / "stage_d_grouped_chamber_update_v1"
TIME_OUTPUT = ROOT / "stage_d_grouped_chamber_time_v1"
OCCUPANCY = ROOT / "grouped_chamber_image_occupancy.json"
TIME_CONFIG = {**BASE_CONFIG, "models": ["dense_coupling", "fused_two_torus", "spatial_shell", "chamber_static", "chamber_sign"],
               "seeds": [607, 619, 641], "group_size": 3, "inner": 52.0, "outer": 100.0, "angle_width": 18,
               "projection_coordinates": [0, 5, 10, 15], "group_shift": [0, 1, 2, 0], "attention_kind": "signed"}
UPDATE_CONFIG = {key: value for key, value in TIME_CONFIG.items() if key != "wall_time_seconds"} | {"steps": 500}


def build_model(name):
    if name in ("dense_coupling", "fused_two_torus"):
        return optimized_model(name)
    c = TIME_CONFIG
    stages = iter(range(c["depth"]))
    features = c["patch_size"]**2

    def mixer_factory():
        i = next(stages)
        if name == "spatial_shell":
            return IdentityMixer()
        primitive = GroupedChamberTransport(
            features, group_size=c["group_size"], inner=c["inner"], outer=c["outer"], shift=c["group_shift"][i],
            width=c["angle_width"], heads=2, coordinate=c["projection_coordinates"][i], learned_projection=True,
            matching="static" if name == "chamber_static" else "sign", positional=True, initial_angle=0.0,
            context_limit=0.85, local_limit=0.60, attention_kind=c["attention_kind"],
        )
        return LatticeGroupedFibre(primitive, c["pair_lattice_size"], i % 2 == 1)

    def feature_factory(width):
        return PositionalSplineFeatureTransport(width, bins=c["bins"], bound=c["bound"], reference_tokens=c["reference_tokens"])

    return use_fused_knots(SequenceFlow(features, mixer_factory, c["depth"], feature_factory=feature_factory))


@torch.no_grad()
def initial_angle_occupancy():
    train, _, split_hash = load_split("cpu")
    chart = preprocess(train[:2048], torch.Generator().manual_seed(TIME_CONFIG["normalization_seed"]))
    normalized = (chart[:512] - chart.mean(dim=(0, 1))) / chart.std(dim=(0, 1))
    rows = []
    for model_name in ("chamber_static", "chamber_sign"):
        state = normalized
        for i, stage in enumerate(build_model(model_name).layers):
            state = stage.features(state)[0]
            z = stage.mixer._chart(state)
            _, inside = stage.mixer.fibre.routing(z)
            next_state, ld = stage.mixer(state)
            assert torch.equal(state, next_state) and torch.count_nonzero(ld) == 0
            rows.append({"model": model_name, "block": i, "active_token_fraction": float(inside.float().mean())})
    payload = {"split_sha256": split_hash, "examples": len(normalized), "rows": rows}
    OCCUPANCY.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    assert min(row["active_token_fraction"] for row in rows) > 0.30, rows


def main():
    torch.set_num_threads(2)
    for name in TIME_CONFIG["models"]:
        print(f"{name} {sum(p.numel() for p in build_model(name).parameters()):,} parameters", flush=True)
    initial_angle_occupancy()
    run(UPDATE_CONFIG, UPDATE_OUTPUT, build_model)
    run(TIME_CONFIG, TIME_OUTPUT, build_model)


if __name__ == "__main__":
    main()
