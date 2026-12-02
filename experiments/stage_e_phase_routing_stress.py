import json
import statistics
from pathlib import Path

import torch

from experiments.stage_e_phase_contrast_routing import choose_contrast_key
from experiments.stage_e_phase_moment_routing import CONFIG as BASE_CONFIG
from experiments.stage_e_phase_moment_routing import key_angle, make_model, partner_hits, phase_and_powers, unit_key
from src.candidates.routing import sorted_routing
from src.evaluators.mixed_routing_teacher import mixed_teacher_forward, mixed_teacher_routing


ROOT = Path(__file__).parent / "results"
OUTPUT = ROOT / "stage_e_phase_routing_stress_v1"
CONFIG = {
    "seeds": [383, 503, 607, 797],
    "teacher_gains": [0.6, 1.15, 1.65],
    "tokens": 24,
    "longer_tokens": 48,
    "features": BASE_CONFIG["features"],
    "route_cutoff": BASE_CONFIG["route_cutoff"],
    "selection_samples": BASE_CONFIG["selection_samples"],
    "test_samples": 1024,
    "models": ["random_refined", "moment_refined", "contrast_refined"],
    "probe_budget": BASE_CONFIG["probe_budget"],
    "threads": 2,
}


def warped_data(key, tokens, seed, gain, count):
    random = torch.Generator().manual_seed(seed)
    state = torch.randn(count, tokens, CONFIG["features"], generator=random, dtype=torch.float64)
    return mixed_teacher_forward(state, tuple(key.tolist()), gain, CONFIG["route_cutoff"])[0]


def recall(state, true, predicted):
    keys, gates = mixed_teacher_routing(state, tuple(true.tolist()), CONFIG["route_cutoff"])
    _, radii = phase_and_powers(state)
    proposal = sorted_routing(radii @ predicted, CONFIG["route_cutoff"] / state.shape[-2])
    target_active = gates > BASE_CONFIG["activity_threshold"]
    predicted_active = proposal.gate > BASE_CONFIG["activity_threshold"]
    correct = partner_hits(keys, proposal.order, predicted_active, directed=True) & target_active
    return {"directed_recall": float(correct.sum() / target_active.sum()),
            "teacher_active_pairs": int(target_active.sum())}


def summarize(rows):
    reports = []
    for gain in CONFIG["teacher_gains"]:
        for model in CONFIG["models"]:
            group = [row for row in rows if row["gain"] == gain and row["model"] == model]
            row = {"gain": gain, "model": model, "seeds": len(group)}
            for scope in ("test", "double_length"):
                values = [item[scope]["directed_recall"] for item in group]
                row[scope] = {"recall_mean": statistics.mean(values), "recall_sd": statistics.stdev(values)}
            row["key_angle_degrees_mean"] = statistics.mean(item["oriented_key_error_degrees"] for item in group)
            row["key_projective_degrees_mean"] = statistics.mean(
                min(item["oriented_key_error_degrees"], 180 - item["oriented_key_error_degrees"]) for item in group
            )
            row["orientation_failures"] = sum(item["oriented_key_error_degrees"] > 90 for item in group)
            reports.append(row)
    return reports


def main():
    torch.set_num_threads(CONFIG["threads"])
    torch.set_num_interop_threads(1)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    settings = {**CONFIG, "torch": str(torch.__version__), "device": "cpu"}
    metadata = OUTPUT / "config.json"
    if metadata.exists():
        assert json.loads(metadata.read_text(encoding="utf-8")) == settings
    else:
        metadata.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    path = OUTPUT / "runs.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    completed = {(row["seed"], row["gain"], row["model"]) for row in rows}
    with path.open("a", encoding="utf-8", buffering=1) as stream:
        for seed in CONFIG["seeds"]:
            generator = torch.Generator().manual_seed(41500 + seed)
            true = unit_key(torch.randn(CONFIG["features"] // 2, generator=generator, dtype=torch.float64))
            for gain in CONFIG["teacher_gains"]:
                train = warped_data(true, CONFIG["tokens"], 7000 + seed, gain, CONFIG["selection_samples"])
                test = warped_data(true, CONFIG["tokens"], 9000 + seed, gain, CONFIG["test_samples"])
                longer = warped_data(true, CONFIG["longer_tokens"], 11000 + seed, gain, CONFIG["test_samples"])
                for name in CONFIG["models"]:
                    if (seed, gain, name) in completed:
                        continue
                    model = make_model(name).double()
                    result = choose_contrast_key(name, model, train, seed)
                    assert result["selection_candidates"] == CONFIG["probe_budget"]
                    found = model.routing_weights.detach().reshape(-1)
                    entry = {"gain": gain, "seed": seed, "model": name, "actual_key": true.tolist(),
                             "selected_key": found.tolist(), "selection_candidates": result["selection_candidates"],
                             "selection_wall_seconds": result["selection_wall_seconds"],
                             "oriented_key_error_degrees": key_angle(found, true), "test": recall(test, true, found),
                             "double_length": recall(longer, true, found)}
                    stream.write(json.dumps(entry, allow_nan=False) + "\n")
                    rows.append(entry)
                    print(seed, gain, name, round(entry["test"]["directed_recall"], 3),
                          round(entry["double_length"]["directed_recall"], 3), flush=True)
    assert len(rows) == len(CONFIG["seeds"]) * len(CONFIG["teacher_gains"]) * len(CONFIG["models"])
    (OUTPUT / "summary.json").write_text(json.dumps(summarize(rows), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
