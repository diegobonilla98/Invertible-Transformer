import json
import time
from pathlib import Path

import torch

from experiments.stage_e_phase_moment_routing import CONFIG as MOMENT_CONFIG
from experiments.stage_e_phase_moment_routing import (
    DEVICE,
    TEACHER_KEY,
    LikelihoodProbe,
    alignment,
    choose_key,
    create_samples,
    fit,
    key_angle,
    make_model,
    phase_and_powers,
    refine_candidates,
    route_metrics,
    unit_key,
)
from experiments.summarize import describe, group_rows


CONFIG = {
    **MOMENT_CONFIG, "seeds": [613, 733, 857],
    "models": ["exact_oracle", "known_key", "random_refined", "moment_refined", "cubic_refined", "contrast_refined"],
    "contrast_width": 0.16, "contrast_steps": 10, "contrast_line_search": [0.5, 0.25, 0.125, 0.0625, 0.03125],
}
OUTPUT = Path(__file__).parent / "results" / "stage_e_phase_contrast_routing_v1"


def cubic_phase_data(x):
    observed, powers = phase_and_powers(x)
    first, second = torch.triu_indices(x.shape[-2], x.shape[-2], offset=1)
    cosine = (observed[:, first] * observed[:, second]).sum(dim=-1) / powers.shape[-1]
    weights = cosine.pow(3).flatten()
    differences = (powers[:, first] - powers[:, second]).flatten(0, 1)
    return differences, weights


def projection_contrast(differences, weights, axis):
    width = CONFIG["contrast_width"]
    radii = width * differences.new_tensor(CONFIG["contrast_line_search"])
    cosine = radii.cos()
    sine = radii.sin()
    scores = []
    for _ in range(CONFIG["contrast_steps"]):
        projection = differences @ axis
        kernel = (-0.5 * (projection / width).square()).exp()
        objective = (weights * kernel).mean()
        if not scores:
            scores.append(objective.item())
        derivative = differences.mT @ ((-weights * kernel * projection) / (width * width))
        directional = derivative - (derivative @ axis) * axis
        if directional.norm().item() <= 1e-12:
            break
        directional = unit_key(directional)
        perturbed = projection[:, None] * cosine + (differences @ directional)[:, None] * sine
        values = (weights[:, None] * (-0.5 * (perturbed / width).square()).exp()).mean(0)
        best = values.argmax()
        if values[best] <= objective:
            break
        axis = unit_key(cosine[best] * axis + sine[best] * directional)
        scores.append(values[best].item())
    return axis, scores


@torch.no_grad()
def choose_contrast_key(name, model, train, seed):
    if name not in ("cubic_refined", "contrast_refined"):
        return choose_key(name, model, train, seed)
    started = time.perf_counter()
    selection = train[:CONFIG["selection_samples"]].double()
    differences, weights = cubic_phase_data(selection)
    matrix = differences.mT @ (differences * weights[:, None])
    matrix = 0.5 * (matrix + matrix.mT)
    _, vectors = torch.linalg.eigh(matrix)
    direction = vectors[:, 0]
    cubic_axis = direction.tolist()
    diagnostics = []
    if name == "contrast_refined":
        direction, diagnostics = projection_contrast(differences, weights, direction)
    generator = torch.Generator(device=DEVICE).manual_seed(seed + 50001)
    probe = LikelihoodProbe(selection)
    candidates = torch.stack((direction, -direction))
    losses = probe.score(candidates)
    before_refine = candidates[losses.argmin()].tolist()
    stages = [{"radius_radians": None, "directions": len(candidates), "best_nll": losses.min().item()}]
    candidates, losses, refinement_stages = refine_candidates(probe, candidates, losses, generator)
    stages.extend(refinement_stages)
    model.routing_weights.copy_(candidates[losses.argmin()])
    return {
        "initial_routing_weights": model.routing_weights.detach().tolist(), "direction_before_refinement": before_refine,
        "cubic_initial_axis": cubic_axis, "projection_contrast_path": diagnostics,
        "selection_candidates": len(candidates), "selection_samples": len(selection),
        "selection_wall_seconds": time.perf_counter() - started, "selection_stages": stages,
    }


def write_summary(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    by_seed = {(row["seed"], row["model"]): row for row in rows}
    expected = {(seed, name) for seed in CONFIG["seeds"] for name in CONFIG["models"]}
    assert len(rows) == len(by_seed) and set(by_seed) == expected
    summary = group_rows(rows, ["model"], None)
    for report in summary:
        model = report["model"]
        group = [by_seed[(seed, model)] for seed in CONFIG["seeds"]]
        fields = ("test_routing", "double_length_routing")
        report["routing"] = {
            field: {metric: describe([row[field][metric] for row in group]) for metric in group[0][field]}
            for field in fields
        }
        report["selection"] = {
            field: describe([row[field] for row in group]) for field in (
                "selection_candidates", "selection_samples", "selection_wall_seconds",
                "pre_refinement_key_error_degrees", "pre_contrast_projective_key_error_degrees",
            ) if field in group[0]
        }
        report["paired_excess_vs_baseline"] = {
            baseline: {
                split: describe([
                    row[split]["excess_nats_per_coordinate"]
                    - by_seed[(row["seed"], baseline)][split]["excess_nats_per_coordinate"]
                    for row in group
                ]) for split in ("test", "double_length")
            } for baseline in ("random_refined", "moment_refined", "cubic_refined")
        }
    (path.parent / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    torch.set_num_threads(CONFIG["threads"])
    torch.set_num_interop_threads(1)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    metadata = {**CONFIG, "torch": torch.__version__, "device": DEVICE}
    config = OUTPUT / "config.json"
    if config.exists():
        assert json.loads(config.read_text(encoding="utf-8")) == metadata
    else:
        config.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    path = OUTPUT / "runs.jsonl"
    existing = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    completed = {(row["model"], row["seed"]) for row in existing}
    with path.open("a", encoding="utf-8", buffering=1) as log:
        for seed in CONFIG["seeds"]:
            tokens = CONFIG["tokens"]
            training = create_samples(CONFIG["train_size"], tokens, seed + 10000)
            test = create_samples(CONFIG["test_size"], tokens, seed + 20000)
            longer = create_samples(CONFIG["test_size"], 2 * tokens, seed + 30000)
            for name in CONFIG["models"]:
                if (name, seed) in completed:
                    continue
                result = fit(name, seed, training, test, longer, DEVICE, model_factory=make_model,
                             sequence_alignment=alignment, settings=CONFIG,
                             prefit=lambda selected, model, train: choose_contrast_key(selected, model, train, seed))
                initial = result["initial_routing_weights"]
                result["test_routing"] = route_metrics(test[0], initial)
                result["double_length_routing"] = route_metrics(longer[0], initial)
                if "direction_before_refinement" in result:
                    axis_before = torch.tensor(result["direction_before_refinement"], dtype=torch.float64)
                    result["pre_refinement_key_error_degrees"] = key_angle(axis_before, axis_before.new_tensor(TEACHER_KEY))
                if "cubic_initial_axis" in result:
                    axis_before = torch.tensor(result["cubic_initial_axis"], dtype=torch.float64)
                    result["pre_contrast_projective_key_error_degrees"] = key_angle(
                        axis_before, axis_before.new_tensor(TEACHER_KEY), oriented=False
                    )
                log.write(json.dumps(result, allow_nan=False) + "\n")
                gap = result["test"]["excess_nats_per_coordinate"]
                route = result["test_routing"]
                print(f"{name} {seed} nats {gap:.6f} angle {route['oriented_key_error_degrees']:.3f}"
                      f" recall {route['active_directed_recall']:.3f}", flush=True)
    write_summary(path)


if __name__ == "__main__":
    main()
