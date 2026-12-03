import json
import math

import torch

from experiments import stage_d_anchor_capacity_fit as pairs
from experiments import stage_d_anchor_motion_fit as motion
from experiments import stage_d_multi_companion_fit as groups
from experiments import stage_d_sparse_banded_fit as study
from experiments.stage_d_gram_lift import load_split
from experiments.stage_d_mnist import preprocess
from src.candidates.multi_companion_anchor import MultiCompanionAnchorTransport
from src.candidates.orthogonal_anchor_transport import OrthogonalAnchorTransport
from src.evaluators.synthetic import gaussian_log_density


COUNT = 256
INDEX_SEED = 94193
NOISE_SEED = 94201
OUTPUT_NAME = "local_movement.json"


def describe(mixer, input_state):
    lattice_state = mixer._chart(input_state)
    conjugate = mixer.fibre
    chart = conjugate.fibre
    state = lattice_state * conjugate.factor
    if isinstance(chart, OrthogonalAnchorTransport):
        _, packed = chart._layout(state)
        coordinates, gates = chart._chart(packed)[2:4]
        if not isinstance(chart, MultiCompanionAnchorTransport):
            gates = gates[..., None].expand_as(coordinates)
        coordinates = coordinates[..., :chart.table_width]
        gates = gates[..., :chart.table_width]
        active = (gates > 0) & (coordinates.abs() < 1) & chart.active_axes.bool()
        potential = active[0].numel() // chart.table_width * int(chart.active_axes.sum())
    else:
        guard, active = chart.pair_guards(state)
        gates = guard[..., None].expand_as(active)
        active = (gates > 0) & active
        potential = active[0].numel()
    ambient = input_state[0].numel()
    active_count = active.sum() / input_state.shape[0]
    return {"potential_scalar_axes_per_example": potential,
            "mean_active_axes_per_example": float(active_count), "mean_active_ambient_fraction": float(active_count / ambient),
            "positive_gate_fraction": float((gates > 0).double().mean()), "mean_gate": float(gates.mean())}


def bits_per_dimension(state, logdet):
    return -(gaussian_log_density(state) + logdet).mean() / (study.DIMENSION * math.log(2))


@torch.no_grad()
def trace(model, data, direct):
    state = data
    change = data.new_zeros(len(data))
    records = []
    for level, block in enumerate(model.layers):
        conditioned, delta = block.features(state)
        before_mixer = change + delta
        state, delta = block.mixer(conditioned)
        change = before_mixer + delta
        bypass, bypass_delta = conditioned, before_mixer
        for later in model.layers[level + 1:]:
            bypass, increment = later(bypass)
            bypass_delta = bypass_delta + increment
        record = {"level": level, "relative_rms_movement": float((state - conditioned).norm() / conditioned.norm()),
                  "mean_mixer_logdet": float(delta.mean()), "bypass_score": float(bits_per_dimension(bypass, bypass_delta))}
        if direct:
            record.update(describe(block.mixer, conditioned))
        records.append(record)
    score = float(bits_per_dimension(state, change))
    for record in records:
        record["bypass_minus_full_bpd"] = record.pop("bypass_score") - score
    return records


def audit(fit, training, digest):
    config = json.loads((fit.OUTPUT / "config.json").read_text(encoding="utf-8"))
    assert digest == config["split_sha256"]
    seeds = config["seeds"]
    rng = torch.Generator(device="cpu").manual_seed(INDEX_SEED)
    selected = torch.randperm(len(training), generator=rng)[:COUNT]
    items = training[selected]
    rows = []
    for name in fit.MODELS:
        for seed in seeds:
            checkpoint = fit.OUTPUT / f"wall_time_{name}_{seed}.pt"
            weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model = fit.build(name, "native").double().eval()
            model.load_state_dict(weights["model"])
            generator = torch.Generator(device="cpu").manual_seed(NOISE_SEED)
            example = preprocess(items, generator, weights["logit_mean"], weights["logit_std"])[0].double()
            records = trace(model, example, name != "dense_coupling")
            rows.append({"name": name, "seed": seed, "layers": records})
    result = {"scope": "same 256 original training images, fixed per-fit FP64 replay, optimizer wall-time checkpoints",
              "selected_indices": selected.tolist(), "index_seed": INDEX_SEED, "noise_seed": NOISE_SEED, "rows": rows}
    study.write(fit.OUTPUT / OUTPUT_NAME, result)


def main():
    torch.set_num_threads(2)
    train, _, digest = load_split("cpu")
    for fit in (pairs, groups, motion):
        if (fit.OUTPUT / "summary.json").is_file() and not (fit.OUTPUT / OUTPUT_NAME).exists():
            audit(fit, train, digest)


if __name__ == "__main__":
    main()
