import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from experiments import stage_d_anchor_capacity_fit as study
from experiments.stage_d_gram_lift import load_split
from experiments.stage_d_mnist import preprocess


OUTPUT = Path(__file__).with_name("image_cut.json")
SAMPLES = (31, 470, 1603, 4778)
DONORS = torch.tensor([2, 8, 14])
RECIPIENT = 31
SEEDS = (8123, 8147, 8161)
ARMS = ("anchor_full", "dense_coupling")


def cut(action, point):
    def apply(block):
        state = point.index_copy(0, DONORS, block)
        return action(state)[0][RECIPIENT]

    jacobian = torch.autograd.functional.jacobian(apply, point[DONORS], vectorize=True)
    singulars = torch.linalg.svdvals(jacobian.flatten(1))
    peak = float(singulars[0])
    norm = float(singulars.norm())
    return {"singulars": singulars.tolist(), "operator": peak, "frobenius": norm,
            "stable_rank": (norm / peak) ** 2 if peak else 0., "relative_rank": int((singulars > .001 * peak).sum())}


def summarize(rows):
    return {key: float(np.median([row[key] for row in rows])) for key in ("operator", "frobenius", "stable_rank", "relative_rank")}


def main():
    torch.set_num_threads(2)
    _, images, split = load_split("cpu")
    rows = []
    with sdpa_kernel(SDPBackend.MATH):
        for arm in ARMS:
            for seed in SEEDS:
                weights = torch.load(study.OUTPUT / f"updates_{arm}_{seed}.pt", map_location="cpu", weights_only=True)
                model = study.build(arm, "native").double().eval()
                model.load_state_dict(weights["model"])
                states = preprocess(images[list(SAMPLES)], torch.Generator().manual_seed(83317),
                                    weights["logit_mean"], weights["logit_std"])[0].double()
                for sample, point in zip(SAMPLES, states, strict=True):
                    base = {"arm": arm, "seed": seed, "development_row": sample}
                    rows.append(base | {"stage": "end_to_end"} | cut(model, point))
                    for index, layer in enumerate(model.layers):
                        with torch.no_grad():
                            point = layer.features(point)[0]
                        if index in (0, 3):
                            rows.append(base | {"stage": f"mixer_{index + 1}"} | cut(layer.mixer, point))
                        with torch.no_grad():
                            point = layer.mixer(point)[0]
                print(arm, seed, flush=True)
    aggregate = {arm: {stage: summarize([row for row in rows if row["stage"] == stage and row["arm"] == arm])
                       for stage in ("mixer_1", "mixer_4", "end_to_end")} for arm in ARMS}
    result = {"split_sha256": split, "donors": DONORS.tolist(), "recipient": RECIPIENT,
              "cut_shape": [16, 48], "medians": aggregate, "rows": rows}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
