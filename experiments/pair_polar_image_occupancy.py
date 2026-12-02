import json
from pathlib import Path

import torch

from experiments.stage_d_gram_lift import CONFIG as BASE, load_split
from experiments.stage_d_mnist import preprocess
from experiments.stage_d_positional_spline import OUTPUT, build_model
from src.candidates.pair_polar_transport import PairPolarTransport


ROOT = Path(__file__).parent / "results"
WINDOWS = (
    ("source_prototype", (0.65, 0.65, 0.6), (1.5, 1.5, 1.5)),
    ("image_radial", (1.4, 1.4, 0.6), (2.4, 2.4, 1.5)),
    ("image_wide", (1.55, 1.55, 1.05), (2.6, 2.6, 2.35)),
)


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    train, _, split_hash = load_split("cpu")
    normalizer = torch.Generator(device="cpu").manual_seed(BASE["normalization_seed"])
    chart = preprocess(train[:2048], normalizer)
    mean, standard = chart.mean(dim=(0, 1)), chart.std(dim=(0, 1))
    generator = torch.Generator(device="cpu").manual_seed(9602)
    state, _ = preprocess(train[2048:2304], generator, mean, standard)
    model = build_model("position_grouped_rqs")
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        weights = torch.load(OUTPUT / "position_grouped_rqs_227.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(weights["model"])
    rows = []
    for level, block in enumerate(model.layers):
        state = block.features(state)[0]
        for name, inner, outer in WINDOWS:
            probe = PairPolarTransport(16, inner=inner, outer=outer, shift=level // 2)
            lattice = state if level % 2 == 0 else state.unflatten(-2, (7, 7)).transpose(-3, -2).flatten(-3, -2)
            guard, active = probe.pair_guards(lattice)
            rows.append({"study": name, "layer": level, "inner": inner, "outer": outer,
                         "nonzero_guard_fraction": float((guard > 0).float().mean()),
                         "mean_guard": float(guard.mean()),
                         "active_coordinate_fractions": active.float().mean(dim=(0, 1)).tolist()})
        state = block.mixer(state)[0]
    path = ROOT / "pair_polar_image_occupancy.json"
    payload = {"split_sha256": split_hash, "training_examples": 256, "reference_seed": 227,
               "conditioning": "activations before the paired chart would run, from a position-grouped checkpoint",
               "values": rows}
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for row in rows:
        print(row["layer"], row["study"], round(row["nonzero_guard_fraction"], 4),
              [round(value, 4) for value in row["active_coordinate_fractions"]], flush=True)


if __name__ == "__main__":
    main()
