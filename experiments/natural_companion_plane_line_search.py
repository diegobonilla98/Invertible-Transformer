import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from experiments import natural_companion_plane_probe as prior
from experiments import stage_d_sparse_banded_fit as study
from experiments.stage_d_gram_lift import load_split
from src.candidates.calibrated_terminal_character import CalibratedCompanionReadout


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "experiments" / "results" / "natural_companion_plane_line_search_v1"
PROTOCOL = ROOT / "research" / "natural_companion_plane_line_protocol.md"
COARSE = (0, 0.125, 0.25, 0.5, 0.75, 1, 1.5)
TANGENT = (0, 0.00625, 0.0125, 0.025, 0.05, 0.1, 0.2, 0.4)
CLUSTER_BATCH = 192
NORMALIZATION = study.DIMENSION * math.log(2)


def slices(data):
    return torch.arange(len(data.values), device=prior.DEVICE).split(CLUSTER_BATCH)


def normalized_digest(path):
    payload = path.read_bytes()
    if path.suffix in (".json", ".md"):
        payload = payload.replace(bytes((13, 10)), bytes((10,)))
    return hashlib.sha256(payload).hexdigest()


def register(split):
    dependencies = [prior.OUTPUT / f"seed_{seed}.json" for seed in prior.SEEDS]
    dependencies.extend(prior.OUTPUT / f"{seed}_{arm}.pt" for seed in prior.SEEDS for arm in prior.ARMS)
    config = {"protocol_sha256": normalized_digest(PROTOCOL), "split_sha256": split,
              "steps_adam": list(COARSE), "steps_tangent": list(TANGENT),
              "input_sha256": {path.name: normalized_digest(path) for path in dependencies}}
    path = OUTPUT / "config.json"
    if path.exists():
        if json.loads(path.read_bytes()) != config:
            raise ValueError("the existing line calibration uses different archived weights or settings")
    else:
        study.write(path, config)


def identity_direction(reader, data):
    gradient = torch.zeros_like(reader.weights)
    for section in slices(data):
        score = prior.gains(reader, data.select(section)).sum() / len(data.values)
        gradient = gradient + torch.autograd.grad(score, reader.weights)[0]
    return gradient / gradient.abs().max().clamp_min(1e-8), float(gradient.norm())


@torch.no_grad()
def average_gain(reader, data):
    return sum(float(prior.gains(reader, data.select(section)).double().sum()) for section in slices(data)) / len(data.values)


@torch.no_grad()
def ray(reader, direction, steps, calibration, held):
    training = []
    for step in steps:
        reader.weights.copy_(step * direction)
        training.append(average_gain(reader, calibration) / NORMALIZATION)
    selected_index = max(range(len(steps)), key=training.__getitem__)
    reader.weights.copy_(steps[selected_index] * direction)
    held_gain = torch.cat([prior.gains(reader, held.select(section)).double() for section in slices(held)])
    held_gain = held_gain.cpu().numpy() / NORMALIZATION
    return {"steps": steps, "calibration_bpd_gains": training, "selected_step": steps[selected_index],
            "calibration_bpd_gain": training[selected_index], "development_bpd_gain": float(held_gain.mean()),
            "by_image_gain_bpd": held_gain.tolist(), "normal_95_halfwidth": float(1.96 * held_gain.std(ddof=1) / math.sqrt(len(held_gain)))}


def main():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    training, development, digest = load_split(prior.DEVICE)
    config = json.loads((prior.OUTPUT / "config.json").read_bytes())
    assert digest == config["split_sha256"]
    train_order = torch.randperm(len(training), generator=torch.Generator().manual_seed(prior.DATA_SEED))
    training = training[train_order[:prior.CALIBRATION + prior.OPTIMIZATION].to(prior.DEVICE)]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    register(digest)
    grouped = []
    for seed in prior.SEEDS:
        destination = OUTPUT / f"seed_{seed}.json"
        if destination.exists():
            grouped.extend(json.loads(destination.read_bytes()))
            continue
        base, mean, scale, checksum = prior.load_anchor(seed)
        archived = json.loads((prior.OUTPUT / f"seed_{seed}.json").read_bytes())
        assert checksum == archived["scalar_checkpoint_sha256"]
        features = prior.extract(base, training, mean, scale, prior.NOISE_SEED)
        held = prior.extract(base, development, mean, scale, prior.DEVELOPMENT_NOISE)
        partition = prior.CALIBRATION + prior.OPTIMIZATION // 2
        design = features.select(slice(prior.CALIBRATION, partition))
        calibration = features.select(slice(partition, None))
        records = []
        for arm in prior.ARMS:
            path = prior.OUTPUT / f"{seed}_{arm}.pt"
            previous = torch.load(path, weights_only=True)["weights"]
            fixed_frame = torch.tensor(next(row["calibrated_frame"] for row in archived["rows"] if row["arm"] == arm),
                                       dtype=held.values.dtype, device=prior.DEVICE)
            reader = CalibratedCompanionReadout(fixed_frame, local_only=arm == "spectral_local")
            derivative, size = identity_direction(reader, design)
            tangent = ray(reader, derivative, TANGENT, calibration, held)
            learned = ray(reader, previous["weights"].to(reader.weights), COARSE, calibration, held)
            records.append({"seed": seed, "arm": arm, "identity_gradient_norm": size,
                            "tangent": tangent, "adam": learned})
            print(seed, arm, f"{tangent['development_bpd_gain']:.6f}", f"{learned['development_bpd_gain']:.6f}", flush=True)
        study.write(destination, records)
        grouped.extend(records)
    summary = {}
    for arm in prior.ARMS:
        summary[arm] = {mode: float(np.mean([row[mode]["development_bpd_gain"] for row in grouped if row["arm"] == arm]))
                        for mode in ("tangent", "adam")}
    study.write(OUTPUT / "summary.json", summary)


if __name__ == "__main__":
    main()
