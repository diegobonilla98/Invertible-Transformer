import json

import torch

from experiments.stage_e_joint_mixed_keys import CONFIG, OUTPUT, RouteProbe, evaluate, make_heads, sample, transform


def calibrate_paired(probe, initial):
    result = []
    diagnostics = []
    strengths = torch.linspace(0.16, 1.92, 12, dtype=probe.powers.dtype)
    for key, planes, prior_gain in initial:
        sign = 1 if prior_gain >= 0 else -1
        bank = torch.stack((key, -key))
        offsets = probe.offsets(bank)[..., list(planes)]
        candidates = sign * strengths
        scores = probe.increments(offsets[:, None], candidates[None, :, None, None, None]).sum(dim=(-2, -1)).mean(-1)
        choice = int(scores.argmax())
        orientation, position = divmod(choice, len(strengths))
        winner = float(scores[orientation, position])
        gain = float(candidates[position]) if winner > 0 else 0.0
        result.append((bank[orientation], planes, gain))
        diagnostics.append({"flipped": bool(orientation), "log_density_margin_per_sequence": float(scores[0].max() - scores[1].max()),
                            "calibration_candidates": 2 * len(strengths) + 1})
    return result, diagnostics


def main():
    torch.set_num_threads(CONFIG["threads"])
    rows = [json.loads(line) for line in (OUTPUT / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
    output = []
    for row in rows:
        seed, regime = row["seed"], row["regime"]
        true = make_heads(CONFIG["regimes"][regime])
        training_base = sample(CONFIG["selection_samples"], CONFIG["tokens"], seed + 10000)
        training, _ = transform(training_base, true, 1)
        current = [(torch.tensor(head["key"], dtype=training.dtype), head["planes"], head["gain"]) for head in row["heads"]]
        refit, checks = calibrate_paired(RouteProbe(training), current)
        revised = {"seed": seed, "regime": regime, "method": row["method"], "head_diagnostics": checks}
        for split, tokens in (("test", CONFIG["tokens"]), ("double_length", CONFIG["transfer_tokens"])):
            base = sample(CONFIG["test_samples"], tokens, seed + 20000 + tokens)
            independent = sample(CONFIG["test_samples"], tokens, seed + 40000 + tokens)
            data, logdet = transform(base, true, 1)
            revised[split] = evaluate(data, -logdet, independent, refit, true)
        output.append(revised)
        print(regime, seed, row["method"], [(d["flipped"], round(d["log_density_margin_per_sequence"], 6))
                                            for d in checks], revised["test"]["head_1"]["directed_recall"], flush=True)
    (OUTPUT / "orientation_audit.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
