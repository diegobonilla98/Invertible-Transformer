import json
import statistics
from pathlib import Path

import torch

from experiments.stage_e_mixed_routing import LikelihoodProbe
from experiments.stage_e_phase_moment_routing import key_angle
from experiments.stage_e_phase_routing_stress import CONFIG, OUTPUT, recall, warped_data


ROOT = Path(__file__).parent / "results"
GAINS = (0.25, 0.4, 0.55, 0.7, 0.9, 1.15, 1.35, 1.6, 1.8)
CALIBRATION_SAMPLES = 1024


def main():
    torch.set_num_threads(2)
    original = [json.loads(line) for line in (OUTPUT / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
    reports = []
    for row in original:
        if row["model"] != "contrast_refined":
            continue
        true = torch.tensor(row["actual_key"], dtype=torch.float64)
        fitted = torch.tensor(row["selected_key"], dtype=torch.float64)
        directions = torch.stack((fitted, -fitted))
        seed, gain = row["seed"], row["gain"]
        calibration = warped_data(true, CONFIG["tokens"], 13700 + seed, gain, CALIBRATION_SAMPLES)
        scored = LikelihoodProbe(calibration)
        losses = torch.stack([scored.score(directions, strength=assumed) for assumed in GAINS])
        axis = int(losses.argmin())
        strength, proposed = GAINS[axis // 2], directions[axis % 2]
        fixed = directions[losses[GAINS.index(1.35)].argmin()]
        held = warped_data(true, CONFIG["tokens"], 9000 + seed, gain, CONFIG["test_samples"])
        longer = warped_data(true, CONFIG["longer_tokens"], 11000 + seed, gain, CONFIG["test_samples"])
        record = {"seed": seed, "teacher_gain": gain, "calibration_selected_gain": strength,
                  "calibration_probe_losses": losses.tolist()}
        for label, direction in (("original", fitted), ("fixed_recheck", fixed), ("profiled", proposed)):
            record[label] = {"oriented_angle_degrees": key_angle(direction, true),
                             "test_recall": recall(held, true, direction)["directed_recall"],
                             "longer_recall": recall(longer, true, direction)["directed_recall"]}
        reports.append(record)
    summary = {}
    for gain in CONFIG["teacher_gains"]:
        items = [row for row in reports if row["teacher_gain"] == gain]
        summary[str(gain)] = {
            label: {
                **{scope: statistics.mean(row[label][scope] for row in items) for scope in ("test_recall", "longer_recall")},
                "orientation_failures": sum(row[label]["oriented_angle_degrees"] > 90 for row in items),
            }
            for label in ("original", "fixed_recheck", "profiled")
        }
    data = {"calibration_samples": CALIBRATION_SAMPLES, "assumed_gains": GAINS, "runs": reports, "summary": summary}
    (ROOT / "phase_routing_calibration.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n",
                                                        encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
