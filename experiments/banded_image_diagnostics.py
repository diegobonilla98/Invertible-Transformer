import json
from pathlib import Path

import torch

from experiments.stage_d_banded_pair_polar import BAND_COUNTS, OUTPUT as STUDY, RescaledBandChart, build_model
from experiments.stage_d_gram_lift import load_split
from experiments.stage_d_grouped_fibre import LatticeGroupedFibre
from experiments.stage_d_mnist import preprocess
from src.architectures.hybrid import Composition


OUTPUT = Path(__file__).parent / "results" / "banded_image_diagnostics.json"
CONFIG = {"device": "cpu", "threads": 2, "samples": 256, "image_selection_seed": 9602, "dequantization_seed": 9603,
          "models": ["position_pair_polar", "position_band2", "position_band4", "position_band8",
                     "position_pair_polar_torus", "position_band4_torus"]}


def pair_guards(pair, state):
    chart = pair._chart(state)
    primitive = pair.fibre
    if isinstance(primitive, RescaledBandChart):
        guard, active = primitive.fibre.pair_guards(chart * primitive.factor)
    else:
        guard, active = primitive.pair_guards(chart)
        guard = guard.unsqueeze(-1)
        active = active.unsqueeze(-2)
    return guard, active


def trace(model, initial):
    state = initial
    measures = []
    for level, block in enumerate(model.layers):
        state, _ = block.features(state)
        local = block.mixer.layers if isinstance(block.mixer, Composition) else (block.mixer,)
        pair = local[0]
        assert isinstance(pair, LatticeGroupedFibre)
        guard, active = pair_guards(pair, state)
        mapped, ld = pair(state)
        measures.append({
            "layer": level,
            "inner_coordinate_occupancy": active.float().mean(dim=(0, 1, 2)).tolist(),
            "bandwise_occupancy": active.float().mean(dim=(0, 1)).tolist(),
            "mean_guard": float(guard.mean()), "nonzero_guard_fraction": float((guard > 0).float().mean()),
            "pair_relative_displacement": float((mapped - state).norm() / state.norm()),
            "mean_abs_pair_logdet_per_coordinate": float(ld.abs().mean() / state[0].numel()),
            "mean_signed_pair_logdet_per_coordinate": float(ld.mean() / state[0].numel()),
        })
        state = mapped
        for mixer in local[1:]:
            state, _ = mixer(state)
    reference, _ = model(initial)
    assert torch.equal(state, reference)
    return measures


@torch.no_grad()
def main():
    torch.set_num_threads(CONFIG["threads"])
    settings = json.loads((STUDY / "config.json").read_text(encoding="utf-8"))
    fitted = [json.loads(line) for line in (STUDY / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
    complete = {(row["seed"], row["model"]) for row in fitted}
    expected = {(seed, name) for seed in settings["seeds"] for name in CONFIG["models"]}
    available = expected & complete
    _, dev, split_hash = load_split(CONFIG["device"])
    assert split_hash == settings["split_sha256"]
    index_generator = torch.Generator(device="cpu").manual_seed(CONFIG["image_selection_seed"])
    indices = torch.randperm(len(dev), generator=index_generator)[:CONFIG["samples"]]
    data = dev[indices]
    rows = []
    for seed, name in sorted(available):
        checkpoint = STUDY / f"{name}_{seed}.pt"
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert weights["seed"] == seed and weights["name"] == name
        model = build_model(name).to(CONFIG["device"]).eval()
        model.load_state_dict(weights["model"])
        generator = torch.Generator(device="cpu").manual_seed(CONFIG["dequantization_seed"])
        state, _ = preprocess(data, generator, weights["logit_mean"], weights["logit_std"])
        layers = trace(model, state)
        bands = BAND_COUNTS[name][0] if name in BAND_COUNTS else 1
        rows.append({"seed": seed, "model": name, "bands": bands, "checkpoint": checkpoint.name, "layers": layers})
        print(seed, name, [round(k["pair_relative_displacement"], 4) for k in layers], flush=True)
    missing = [{"seed": seed, "model": name} for seed, name in sorted(expected - available)]
    payload = {"configuration": CONFIG, "dataset": settings["dataset"], "split_sha256": split_hash,
               "indices_in_development_partition": indices.tolist(), "torch": torch.__version__, "dtype": "float32",
               "scope": "After each block's feature shell, before its pair primitive and optional spectral mixer. Full preceding blocks use their trained outputs.",
               "normalization": "Stored checkpoint moments and common seeded CPU dequantization.",
               "occupancy_coordinates": ["first log row norm", "second log row norm", "Fisher correlation"],
               "metric_normalization": "Frobenius displacement divided by input Frobenius norm. Mean absolute per-image primitive logdet divided by 49x16 ambient state coordinates.",
               "missing_checkpoint_runs": missing, "rows": rows}
    OUTPUT.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
