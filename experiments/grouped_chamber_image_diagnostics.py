import json
import statistics
from pathlib import Path

import torch

from experiments.stage_d_gram_lift import load_split
from experiments.stage_d_grouped_chamber import TIME_OUTPUT, UPDATE_OUTPUT, build_model
from experiments.stage_d_grouped_fibre import LatticeGroupedFibre
from experiments.stage_d_mnist import preprocess


OUTPUT = Path(__file__).parent / "results" / "grouped_chamber_image_diagnostics.json"
STUDIES = {"equal_time": TIME_OUTPUT, "equal_updates": UPDATE_OUTPUT}
CONFIG = {"device": "cpu", "threads": 2, "samples": 256, "image_selection_seed": 9602, "dequantization_seed": 9603,
          "models": ["chamber_static", "chamber_sign"]}


def mean(mask):
    return float(mask.float().mean())


def fraction(numerator, denominator):
    return float(numerator.sum() / denominator.sum().clamp_min(1))


def relative_change(reference, output):
    return float((output - reference).norm() / reference.norm())


def projection_axis(primitive, reference):
    frame = primitive._coordinate_chart(torch.eye(primitive.features, dtype=reference.dtype, device=reference.device), 1)
    return frame[:, 0]


def donor_distances(primitive, lattice_size, partners):
    n = partners.shape[-1]
    indices = torch.arange(n, device=partners.device)
    shifted_indices = (indices - primitive.shift).remainder(n)
    shifted_partners = (partners - primitive.shift).remainder(n)
    traversal = (shifted_partners - shifted_indices).abs()
    grid = (partners // lattice_size - indices // lattice_size).abs() + (partners % lattice_size - indices % lattice_size).abs()
    return traversal, grid


def trace(model, initial):
    state = initial
    measures = []
    cumulative = initial.new_zeros(initial.shape[:-2])
    for level, block in enumerate(model.layers):
        state, feature_logdet = block.features(state)
        mixer = block.mixer
        assert isinstance(mixer, LatticeGroupedFibre)
        primitive = mixer.fibre
        chart = mixer._chart(state)
        axis = projection_axis(primitive, initial)
        baseline_axis = torch.zeros_like(axis)
        baseline_axis[primitive.coordinate] = 1
        axis_cosine = axis.dot(baseline_axis)
        axis_sine = (axis - axis_cosine * baseline_axis).norm()
        angle = torch.atan2(axis_sine, axis_cosine).rad2deg()
        partners, active = primitive.routing(chart)
        distance, lattice_distance = donor_distances(primitive, mixer.group_size, partners)
        groups, _, valid = primitive._groups(chart)
        _, _, _, collar = primitive._chart(groups, valid)
        mapped, logdet = mixer(state)
        probe = primitive.probe.detach().clone()
        primitive.probe.zero_()
        reset_partner, reset_active = primitive.routing(chart)
        reset_output, reset_logdet = mixer(state)
        primitive.probe.copy_(probe)
        assert torch.equal(projection_axis(primitive, initial), axis)
        shared_active = active & reset_active
        route_change = (active != reset_active) | (shared_active & (partners != reset_partner))
        projected_signs = chart @ axis > 0
        baseline_signs = chart[..., primitive.coordinate] > 0
        coordinates = state[0].numel()
        measures.append({
            "layer": level, "initialized_feature": primitive.coordinate, "shift": primitive.shift,
            "transpose_lattice": mixer.transpose_lattice, "projection_axis": axis.tolist(),
            "projection_angle_from_initial_degrees": float(angle),
            "sign_disagreement_with_initial_projection": mean(projected_signs != baseline_signs),
            "active_token_fraction": mean(active), "mean_group_collar": float(collar.mean()),
            "nonadjacent_traversal_donors_among_active": fraction(active & (distance > 1), active),
            "nonadjacent_traversal_donors_among_all_tokens": mean(active & (distance > 1)),
            "nonadjacent_lattice_donors_among_active": fraction(active & (lattice_distance > 1), active),
            "chamber_relative_displacement": relative_change(state, mapped),
            "mean_abs_chamber_logdet_per_coordinate": float(logdet.abs().mean() / coordinates),
            "mean_signed_chamber_logdet_per_coordinate": float(logdet.mean() / coordinates),
            "reset_projection_active_token_fraction": mean(reset_active),
            "reset_projection_nonadjacent_traversal_donors_among_active": fraction(reset_active & (donor_distances(primitive, mixer.group_size, reset_partner)[0] > 1), reset_active),
            "reset_projection_changed_active_status_fraction": mean(active != reset_active),
            "reset_projection_changed_effective_route_fraction": mean(route_change),
            "reset_projection_changed_donor_among_common_active": fraction(shared_active & (partners != reset_partner), shared_active),
            "reset_projection_relative_output_change": relative_change(mapped, reset_output),
            "reset_projection_relative_displacement": relative_change(state, reset_output),
            "reset_projection_mean_abs_chamber_logdet_per_coordinate": float(reset_logdet.abs().mean() / coordinates),
        })
        state = mapped
        cumulative += feature_logdet + logdet
    reference, reference_ld = model(initial)
    assert torch.equal(state, reference) and torch.equal(cumulative, reference_ld)
    return measures


@torch.no_grad()
def main():
    torch.set_num_threads(CONFIG["threads"])
    _, dev, split_hash = load_split(CONFIG["device"])
    index_generator = torch.Generator(device="cpu").manual_seed(CONFIG["image_selection_seed"])
    indices = torch.randperm(len(dev), generator=index_generator)[:CONFIG["samples"]]
    data = dev[indices]
    rows = []
    missing = []
    for regime, directory in STUDIES.items():
        settings = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        assert settings["split_sha256"] == split_hash
        fitted = [json.loads(line) for line in (directory / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
        completed = {(row["seed"], row["model"]): row for row in fitted}
        for seed in settings["seeds"]:
            for name in CONFIG["models"]:
                checkpoint = directory / f"{name}_{seed}.pt"
                if (seed, name) not in completed or not checkpoint.is_file():
                    missing.append({"regime": regime, "seed": seed, "model": name})
                    continue
                with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
                    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
                assert weights["seed"] == seed and weights["name"] == name
                model = build_model(name).to(CONFIG["device"]).eval()
                model.load_state_dict(weights["model"])
                generator = torch.Generator(device="cpu").manual_seed(CONFIG["dequantization_seed"])
                state, _ = preprocess(data, generator, weights["logit_mean"], weights["logit_std"])
                layers = trace(model, state)
                rows.append({"regime": regime, "seed": seed, "model": name,
                             "checkpoint": f"{directory.name}/{checkpoint.name}",
                             "completed_optimizer_updates": completed[(seed, name)].get("completed_updates", settings["steps"]),
                             "layers": layers})
                fields = ["projection_angle_from_initial_degrees", "active_token_fraction", "nonadjacent_traversal_donors_among_active",
                          "chamber_relative_displacement", "mean_abs_chamber_logdet_per_coordinate", "reset_projection_changed_effective_route_fraction"]
                print(regime, name, seed, [round(statistics.mean(layer[key] for layer in layers), 5) for key in fields], flush=True)
    payload = {"configuration": CONFIG, "dataset": settings["dataset"], "split_sha256": split_hash,
               "indices_in_development_partition": indices.tolist(), "torch": torch.__version__, "dtype": "float32",
               "scope": "After the trained feature shell of each block. All earlier blocks use their trained outputs. The projection reset is local to each chamber on identical input activations.",
               "normalization": "Stored checkpoint moments and common seeded CPU dequantization.",
               "projection_angle": "Angle between the learned unit covector and its signed initialization axis.",
               "activity": "Tokens with a selected donor and a strictly positive collar. Percentages use real tokens only.",
               "donor_distance": "Difference in slots after the prescribed cyclic shift, or original 2D lattice Manhattan distance, both counted on tokens with active donors.",
               "state_metrics": "Displacement uses whole-batch Frobenius norm. Mean absolute logdet takes absolute value of each image's chamber sum, averaged and divided by 49x16 ambient coordinates.",
               "missing_checkpoint_runs": missing, "rows": rows}
    OUTPUT.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
