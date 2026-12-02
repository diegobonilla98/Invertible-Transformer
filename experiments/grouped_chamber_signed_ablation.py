import hashlib
import json

import torch

from experiments.stage_e_grouped_chamber_intervention import CONFIG, OUTPUT, evaluate, fit, held_out_datasets, paired_target, summarize


DESTINATION = OUTPUT.parent / "grouped_chamber_signed_ablation.json"
ORIGINAL_FILES = ("config.json", "checks.json", "runs.jsonl", "summary.json")
REPLAY_TOLERANCE = 2e-6


def original_hashes():
    return {name: hashlib.sha256((OUTPUT / name).read_bytes()).hexdigest() for name in ORIGINAL_FILES}


def scores(model, datasets):
    return {label: evaluate(model, data, label.endswith("inverse")) for label, data in datasets.items()}


def main():
    torch.set_num_threads(CONFIG["threads"])
    hashes = original_hashes()
    original_rows = [json.loads(line) for line in (OUTPUT / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
    original_signed = {row["seed"]: row for row in original_rows if row["model"] == "signed_full"}
    assert set(original_signed) == set(CONFIG["seeds"])
    rows = []
    for seed in CONFIG["seeds"]:
        training = paired_target(CONFIG["train_examples"], CONFIG["tokens"], seed + 10000)
        tests = held_out_datasets(seed)
        pooled, pooled_seconds = fit("signed_pooled", seed, training)
        full, replay_seconds = fit("signed_full", seed, training)
        pooled_parameters = sum(parameter.numel() for parameter in pooled.parameters() if parameter.requires_grad)
        full_parameters = sum(parameter.numel() for parameter in full.parameters() if parameter.requires_grad)
        assert pooled_parameters == full_parameters == original_signed[seed]["trainable_parameters"]
        full_scores = scores(full, tests)
        replay_max_error = max(abs(value - original_signed[seed][dataset][metric])
                               for dataset, metrics in full_scores.items() for metric, value in metrics.items())
        assert replay_max_error <= REPLAY_TOLERANCE, (seed, replay_max_error)
        full.context = "pooled"
        assert full.attention_kind == "signed"
        row = {"seed": seed, "trainable_parameters": full_parameters, "trained_pooled_seconds": pooled_seconds,
               "signed_full_replay_seconds": replay_seconds, "original_replay_max_metric_error": replay_max_error,
               "signed_pooled": scores(pooled, tests), "signed_full": full_scores,
               "signed_full_evaluation_mean_query": scores(full, tests)}
        rows.append(row)
        risk = "receiver_phase_risk_relative_zero_response"
        print(seed, replay_max_error, *(row[arm]["test_forward"][risk] for arm in
                                       ("signed_pooled", "signed_full", "signed_full_evaluation_mean_query")), flush=True)
    assert original_hashes() == hashes
    arms = ("signed_pooled", "signed_full", "signed_full_evaluation_mean_query")
    summary = {arm: summarize([row[arm] for row in rows]) for arm in arms}
    result = {"config": CONFIG, "device": "cpu", "torch": torch.__version__, "primary_sha256": hashes,
              "replay_tolerance": REPLAY_TOLERANCE, "rows": rows, "summary": summary}
    DESTINATION.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
