import json

import numpy as np
import torch

from experiments import stage_d_mnist_companion_frames as digits
from experiments import stage_d_mnist_fused_contextual_frame as fit
from experiments import stage_d_sparse_banded_fit as study


NAMES = ("contextual_torus", "contextual_fused")


def main():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    _, state, corrections, _, _, split = digits.prepare()
    config = json.loads((fit.OUTPUT / "config.json").read_bytes())
    assert split == config["split_sha256"]
    fits = [json.loads(line) for line in (fit.OUTPUT / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
    records = []
    for row in fits:
        if row["name"] not in NAMES:
            continue
        checkpoint = torch.load(fit.OUTPUT / row["checkpoint"], map_location="cpu", weights_only=True)
        outcomes = {}
        scores = {}
        for arm in NAMES:
            model = fit.build(arm, "fused").cuda().eval()
            model.load_state_dict(checkpoint["model"])
            outcome = study.measure(model, state, corrections)
            scores[arm] = np.asarray(outcome.pop("per_image_bpd"))
            outcomes[arm] = outcome
        paired = scores["contextual_fused"] - scores["contextual_torus"]
        replay = scores[row["name"]] - np.asarray(row["per_image_bpd"])
        maximum = float(np.abs(paired).max())
        replay_gap = float(np.abs(replay).max())
        assert maximum < 3e-5 and replay_gap < 3e-5
        records.append({"checkpoint": row["checkpoint"], "seed": row["seed"], "training_action": row["name"],
                        "mean_paired_bpd": float(paired.mean()), "max_abs_paired_bpd": maximum,
                        "max_own_replay_bpd": replay_gap, "scorers": outcomes})
    assert len(records) == 6
    result = {"scope": "all 6000 development images at unchanged fitted weights, same split and uniform noise",
              "split_sha256": split, "rows": records}
    study.write(fit.OUTPUT / "fitted_checkpoint_parity.json", result)


if __name__ == "__main__":
    main()
