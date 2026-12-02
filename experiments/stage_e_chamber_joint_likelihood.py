import json
import statistics
from pathlib import Path

import torch

from experiments.stage_e_grouped_chamber import CONFIG as BASE_CONFIG
from experiments.stage_e_grouped_chamber import canonical, dataset, fit, intervention
from src.evaluators.grouped_chamber_teacher import IndependentChamberTeacher


OUTPUT = Path(__file__).parent / "results" / "stage_e_chamber_joint_likelihood_v1"
CONFIG = {**BASE_CONFIG, "models": ["known_attention", "known_pooled", "random_search"], "tasks": ["density"],
          "attention_kind": "signed", "evaluated_same_weights_with_mean_queries": True}


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    settings = {**CONFIG, "device": "cpu", "torch": torch.__version__}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    config_path = OUTPUT / "config.json"
    if config_path.exists():
        assert json.loads(config_path.read_text(encoding="utf-8")) == settings
    else:
        config_path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    ledger = OUTPUT / "runs.jsonl"
    rows = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()] if ledger.exists() else []
    done = {(row["model"], row["seed"]) for row in rows}
    with ledger.open("a", encoding="utf-8", buffering=1) as stream:
        for seed in CONFIG["seeds"]:
            if all((name, seed) in done for name in CONFIG["models"]):
                continue
            random = torch.Generator().manual_seed(seed + 530911)
            truth = canonical(torch.randn(CONFIG["features"], generator=random, dtype=torch.float64))
            teacher = IndependentChamberTeacher(
                CONFIG["features"], CONFIG["group_size"], CONFIG["inner"], CONFIG["outer"], key=truth,
                base_angle=CONFIG["teacher_angle"], deviation=CONFIG["teacher_local"], global_deviation=CONFIG["teacher_global"],
            )
            train = dataset(teacher, CONFIG["train_examples"], CONFIG["tokens"], seed + 10129)
            heldout = dataset(teacher, CONFIG["heldout_examples"], CONFIG["tokens"], seed + 21219)
            transfer = dataset(teacher, CONFIG["transfer_examples"], CONFIG["transfer_tokens"], seed + 30599)
            do = intervention(teacher, seed + 47281)
            for name in CONFIG["models"]:
                if (name, seed) in done:
                    continue
                row = fit(name, "density", seed, truth, train, heldout, transfer, do,
                          attention_kind="signed", query_ablation=True)
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                rows.append(row)
                print(seed, name, row["test"]["donor_recall"], row["test"]["excess_nats_per_coordinate"],
                      row["intervention"]["remote_only_relative_mse"], row["intervention_mean_query"]["remote_only_relative_mse"],
                      flush=True)
                summary = {}
                for model in CONFIG["models"]:
                    items = [item for item in rows if item["model"] == model]
                    if items:
                        summary[model] = {scope: {metric: statistics.mean(item[scope][metric] for item in items)
                                                  for metric in items[0][scope]}
                                          for scope in ("test", "longer", "intervention", "test_mean_query",
                                                        "longer_mean_query", "intervention_mean_query")}
                (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
