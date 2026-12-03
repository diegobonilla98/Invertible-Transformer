import gc
import hashlib
import json

import torch

from experiments import stage_d_anchor_capacity_fit as anchors
from experiments import stage_d_companion_characters as backbone
from experiments import stage_d_sparse_banded_fit as study
from experiments.stage_d_contextual_companion_planes import MatchedCenterControl
from experiments.stage_d_mnist import FILES, load_images, preprocess
from src.candidates.contextual_companion_frame import ContextualCompanionFrameTransport
from src.candidates.learned_companion_frame import LearnedFrameCharacterTransport


ROOT = study.ROOT
OUTPUT = study.OUTPUT.parent / "stage_d_mnist_companion_frames_v1"
PROTOCOL = ROOT / "research" / "mnist_companion_frames_protocol.md"
SOURCE = "train-images-idx3-ubyte.gz"
SEEDS = (8753, 8779, 8831)
SPLIT_SEED = 88001
NORMALIZATION_SEED = 88007
DEQUANTIZATION_SEED = 88019
STEPS = 1200
SECONDS = 10.0
MODELS = ("anchor_full", "adaptive_torus", "center_matched", "contextual_torus", "dense_coupling")
CANDIDATES = ("adaptive_torus", "center_matched", "contextual_torus")
COMPARISONS = (("contextual_torus", "center_matched"), ("contextual_torus", "adaptive_torus"),
               ("contextual_torus", "anchor_full"), ("contextual_torus", "dense_coupling"),
               ("adaptive_torus", "anchor_full"), ("center_matched", "anchor_full"))
ARCHITECTURE = {"adaptive_torus": LearnedFrameCharacterTransport, "center_matched": MatchedCenterControl,
                "contextual_torus": ContextualCompanionFrameTransport}


def build(name, backend):
    base = backbone.build(name if name in ("anchor_full", "dense_coupling") else "anchor_full", backend)
    if name not in ARCHITECTURE:
        return base
    conjugate = base.layers[0].mixer.fibre
    old = conjugate.fibre
    settings = {"placement": "angular", "angular_guard": "torus"} if name == "adaptive_torus" else {"learn_core": True}
    part = ARCHITECTURE[name](
        old.features, bands=old.bands, heads=old.heads, width=old.width, bins=old.bins, radial=old.radial,
        companion=old.companion, max_deviation=old.max_deviation, positional=old.positional,
        shift=old.shift, spline_builder=old.spline_builder, fused=backend == "fused",
        geometry="mixed", order=1, **settings,
    )
    part.projection.load_state_dict(old.projection.state_dict())
    with torch.no_grad():
        part.base_table.copy_(old.base_table)
        rows = part.readout.weight.reshape(old.bands, -1, old.readout.in_features)
        rows[:, :part.scalar_channels].copy_(old.readout.weight.reshape(old.bands, -1, old.readout.in_features))
    conjugate.fibre = part
    return base


def split_images():
    images = load_images(SOURCE, FILES[SOURCE])
    permutation = torch.randperm(len(images), generator=torch.Generator().manual_seed(SPLIT_SEED))
    digest = hashlib.sha256(permutation.numpy().tobytes()).hexdigest()
    return images[permutation[6000:]], images[permutation[:6000]], digest


def prepare():
    train, development, digest = split_images()
    train, development = train.to(study.DEVICE), development.to(study.DEVICE)
    rng = torch.Generator(device=study.DEVICE).manual_seed(NORMALIZATION_SEED)
    window = preprocess(train[:2048], rng)
    mean, scale = window.mean(dim=(0, 1)), window.std(dim=(0, 1))
    rng = torch.Generator(device=study.DEVICE).manual_seed(DEQUANTIZATION_SEED)
    parts = [preprocess(batch, rng, mean, scale) for batch in development.split(192)]
    states, ld = (torch.cat(part) for part in zip(*parts, strict=True))
    return train, states, ld, mean, scale, digest


def register(config_path, split, train_count, development_count, models, backend, protocol):
    config = {"protocol_sha256": study.file_sha256(protocol), "source_md5": FILES[SOURCE], "split_sha256": split,
              "split_seed": SPLIT_SEED, "normalization_seed": NORMALIZATION_SEED, "dequantization_seed": DEQUANTIZATION_SEED,
              "models": list(models), "seeds": list(SEEDS), "budgets": list(study.BUDGETS), "steps": STEPS,
              "seconds": SECONDS, "batch": study.BATCH_SIZE, "learning_rate": 0.0025, "weight_decay": 0.0001,
              "train_count": train_count, "development_count": development_count, "backend": backend,
              "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__)}
    if config_path.exists():
        if json.loads(config_path.read_bytes()) != config:
            raise ValueError("the archived MNIST experiment uses a different design")
    else:
        study.write(config_path, config)


def execute(output, models, factory, readiness, comparisons, protocol=PROTOCOL):
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    study.STEPS, study.SECONDS = STEPS, SECONDS
    output.mkdir(parents=True, exist_ok=True)
    parity = output / "backend_parity.json"
    if not parity.exists():
        study.write(parity, readiness())
    backend = json.loads(parity.read_bytes())["selected_pair_backend"]
    train, states, changes, mean, scale, digest = prepare()
    register(output / "config.json", digest, len(train), len(states), models, backend, protocol)
    audit = output / "capture_audit.json"
    if not audit.exists():
        study.write(audit, {name: study.capture_audit(name, backend, train, mean, scale, factory) for name in models})
    ledger = output / "runs.jsonl"
    rows = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()] if ledger.exists() else []
    seen = {(row["seed"], row["budget"], row["name"]) for row in rows}
    expected = {(seed, budget, name) for seed in SEEDS for budget in study.BUDGETS for name in models}
    if not seen <= expected or len(rows) != len(seen):
        raise ValueError("unexpected MNIST result rows")
    for seed in SEEDS:
        offset = seed % len(models)
        for budget in study.BUDGETS:
            for name in models[offset:] + models[:offset]:
                if (seed, budget, name) in seen:
                    continue
                result = study.fit(name, budget, seed, backend, train, states, changes, mean, scale, factory, output)
                with ledger.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(result, allow_nan=False) + chr(10))
                rows.append(result)
                print(seed, budget, name, f"{result['development_bpd']:.6f}", result["completed_updates"], flush=True)
                gc.collect()
                torch.cuda.empty_cache()
    if len(rows) == len(expected):
        study.write(output / "summary.json", study.summarize(rows, models, comparisons))


def readiness():
    return anchors.readiness(build, CANDIDATES)


def main():
    execute(OUTPUT, MODELS, build, readiness, COMPARISONS)


if __name__ == "__main__":
    main()
