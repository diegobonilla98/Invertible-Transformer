import gzip
import hashlib
import json
import math
import struct
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from experiments.captured_flow_update import CapturedFlowUpdate, apply_training_update
from src.architectures.fit import SequenceFlow
from src.architectures.hybrid import MixedTorus
from src.baselines.coupling import AttentionCoupling, IdentityMixer
from src.candidates.edge import EdgeAttention
from src.evaluators.synthetic import gaussian_log_density


ROOT = Path(__file__).parent.parent
CACHE = ROOT / ".cache" / "mnist"
OUTPUT = ROOT / "experiments" / "results" / "stage_d_mnist_v1"
MIRROR = "https://ossci-datasets.s3.amazonaws.com/mnist/"
FILES = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
}
CONFIG = {
    "patch_size": 4, "depth": 4, "batch_size": 64, "steps": 500, "learning_rate": 0.0025,
    "seeds": [113, 227, 349],
    "models": ["balanced_edge", "mixed_torus", "feature_only", "matched_coupling"],
    "normalization_seed": 35100, "dequantization_seed": 111007,
}


def load_images(name, expected_hash, cache=CACHE, mirror=MIRROR):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / name
    content = path.read_bytes() if path.exists() else None
    if content is None or hashlib.md5(content).hexdigest() != expected_hash:
        with urllib.request.urlopen(mirror + name, timeout=40) as response:
            content = response.read()
        if hashlib.md5(content).hexdigest() != expected_hash:
            raise RuntimeError(f"MNIST checksum mismatch for {name}")
        temporary = path.with_suffix(".partial")
        temporary.write_bytes(content)
        temporary.replace(path)
    raw = gzip.decompress(content)
    magic, count, rows, columns = struct.unpack(">4I", raw[:16])
    assert (magic, rows, columns) == (2051, 28, 28)
    assert count in (10000, 60000) and len(raw) == 16 + count * rows * columns
    return torch.from_numpy(np.frombuffer(raw, dtype=np.uint8, offset=16).copy().reshape(count, rows, columns))


def patchify(x):
    return x.reshape(len(x), 7, 4, 7, 4).permute(0, 1, 3, 2, 4).reshape(len(x), 49, 16)


def unpatch(x):
    return x.reshape(len(x), 7, 7, 4, 4).permute(0, 1, 3, 2, 4).reshape(len(x), 28, 28)


def preprocess(images, random, mean=None, standard=None):
    raw = patchify(images)
    noise = torch.rand(raw.shape, device=raw.device, dtype=torch.float64, generator=random)
    unit = ((raw + noise) / 256).clamp(min=1e-14, max=1 - 1e-14)
    logit = torch.logit(unit).float()
    if mean is None:
        return logit
    preprocessing_ld = -(unit.log() + torch.log1p(-unit)).sum(dim=(-2, -1)).float()
    return (logit - mean) / standard, preprocessing_ld - logit.shape[-2] * standard.log().sum()


def make_model(name):
    features = CONFIG["patch_size"]**2
    steps = iter(range(CONFIG["depth"]))

    def factory():
        layer = next(steps)
        if name == "balanced_edge":
            return EdgeAttention(features, heads=2, width=16, kernel="linear", relative=True, balanced=True,
                                 shift=(0, 1, 6, 8)[layer], topology=("adjacent", "bipartite")[layer % 2],
                                 partner_feature_shift=layer % 2)
        if name == "mixed_torus":
            return MixedTorus(features, width=24, kernel="linear")
        if name == "matched_coupling":
            return AttentionCoupling(features, width=48, positional=True)
        return IdentityMixer()

    return SequenceFlow(features, factory, CONFIG["depth"])


@torch.no_grad()
def measure(model, test, mean, standard, device, split="official_test", settings=CONFIG):
    random = torch.Generator(device=device).manual_seed(settings["dequantization_seed"])
    bpd_total = 0.0
    bpd_squared = 0.0
    logdet_error = 0.0
    forward_error = 0.0
    inverse_error = 0.0
    for batch in test.split(192):
        x, preprocessing_ld = preprocess(batch, random, mean, standard)
        z, logdet = model(x)
        likelihood = gaussian_log_density(z) + logdet + preprocessing_ld
        bpd = 8 - likelihood / (784 * math.log(2))
        bpd_total += float(bpd.sum())
        bpd_squared += float(bpd.square().sum())
        recovered, inverse_ld = model.inverse(z)
        forward_error = max(forward_error, float((recovered - x).norm() / x.norm()))
        logdet_error = max(logdet_error, float((logdet + inverse_ld).abs().max()))
        base = torch.randn(z.shape, device=device, generator=random)
        recovered_base = model(model.inverse(base)[0])[0]
        inverse_error = max(inverse_error, float((recovered_base - base).norm() / base.norm()))
    avg = bpd_total / len(test)
    return {
        "uniform_dequantization_upper_bound_bpd": avg,
        "image_standard_error_bpd": math.sqrt(max(0, bpd_squared / len(test) - avg**2) / len(test)),
        f"{split}_images": len(test),
        "max_test_batch_forward_inverse_relative": forward_error,
        "max_test_batch_inverse_forward_relative": inverse_error,
        "max_per_image_logdet_closure": logdet_error,
    }


@torch.no_grad()
def sample_preview(model, mean, standard, device, model_name, seed, plot_folder=None):
    random = torch.Generator(device=device).manual_seed(75111)
    z = torch.randn(36, 49, 16, device=device, generator=random)
    x, _ = model.inverse(z)
    unit = unpatch((x * standard + mean).sigmoid())
    pixels = (unit * 256).floor().clamp(0, 255).byte().cpu().numpy()
    grid = np.full((6 * 30 + 2, 6 * 30 + 2), 255, dtype=np.uint8)
    for index, image in enumerate(pixels):
        row, column = (index // 6) * 30 + 2, (index % 6) * 30 + 2
        grid[row:row + 28, column:column + 28] = image
    folder = ROOT / "experiments" / "plots" / "stage_d_mnist" if plot_folder is None else plot_folder
    folder.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(grid)
    image.resize((3 * grid.shape[1], 3 * grid.shape[0]), resample=Image.Resampling.NEAREST).save(
        folder / f"{model_name}_{seed}.png"
    )


def fit(name, seed, train, test, mean, standard, device, model_factory=make_model,
        results_folder=OUTPUT, plot_folder=None, evaluation_split="official_test", settings=CONFIG,
        save_samples=True):
    torch.manual_seed(seed)
    model = model_factory(name).to(device)
    random = torch.Generator(device=device).manual_seed(seed + 50055)
    if settings.get("captured_training"):
        template_rng = torch.Generator(device=device).manual_seed(seed + 3007)
        template, _ = preprocess(train[:settings["batch_size"]], template_rng, mean, standard)
        update = CapturedFlowUpdate(model, template, lr=settings["learning_rate"], weight_decay=1e-4, dimension=784)
    else:
        update = None
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=1e-4)
    if device == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    losses = []
    wall_time = settings.get("wall_time_seconds")
    for step in range(settings["steps"]):
        indices = torch.randint(len(train), (settings["batch_size"],), generator=random, device=device)
        x, preprocessing_ld = preprocess(train[indices], random, mean, standard)
        if update is None:
            optimizer.zero_grad(set_to_none=True)
            loss = apply_training_update(model, optimizer, x, 784)
        else:
            loss = update(x)
        if step % 50 == 49:
            bpd = 8 + (loss.detach() - preprocessing_ld.mean() / 784) / math.log(2)
            losses.append(float(bpd))
        if wall_time is not None and (step + 1) % 10 == 0:
            if device == "cuda":
                torch.cuda.synchronize()
            if time.perf_counter() - started >= wall_time:
                break
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    measurement = measure(model, test, mean, standard, device, evaluation_split, settings)
    if save_samples:
        sample_preview(model, mean, standard, device, name, seed, plot_folder)
    checkpoint = results_folder / f"{name}_{seed}.pt"
    torch.save({"model": model.state_dict(), "logit_mean": mean.cpu(), "logit_std": standard.cpu(),
                "config": settings, "seed": seed, "name": name}, checkpoint)
    result = {
        "model": name, "seed": seed, "training_seconds": elapsed,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "batch_bpd_every_50_steps": losses, "test": measurement,
    }
    if wall_time is not None:
        result["completed_updates"] = step + 1
    if update is not None:
        result["cuda_capture_setup_seconds"] = update.setup_seconds
    return result


def main():
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, test = [load_images(name, checksum).to(device) for name, checksum in FILES.items()]
    assert len(train) == 60000 and len(test) == 10000 and torch.equal(unpatch(patchify(test[:8])), test[:8])
    random = torch.Generator(device=device).manual_seed(CONFIG["normalization_seed"])
    chart = preprocess(train[:2048], random)
    mean = chart.mean(dim=(0, 1))
    standard = chart.std(dim=(0, 1))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    metadata = {**CONFIG, "mnist_source": MIRROR, "image_hashes_md5": FILES, "torch": torch.__version__,
                "device": device, "gpu": torch.cuda.get_device_name() if device == "cuda" else None}
    meta = OUTPUT / "config.json"
    if meta.exists():
        assert json.loads(meta.read_text(encoding="utf-8")) == metadata
    else:
        meta.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    results = OUTPUT / "runs.jsonl"
    existing = [json.loads(line) for line in results.read_text(encoding="utf-8").splitlines()] if results.exists() else []
    complete = {(r["model"], r["seed"]) for r in existing}
    with results.open("a", encoding="utf-8", buffering=1) as log:
        for seed in CONFIG["seeds"]:
            for name in CONFIG["models"]:
                if (name, seed) not in complete:
                    result = fit(name, seed, train, test, mean, standard, device)
                    log.write(json.dumps(result, allow_nan=False) + "\n")
                    gap = result["test"]["uniform_dequantization_upper_bound_bpd"]
                    print(f"{name} {seed} {gap:.6f} [{result['training_seconds']:.2f}s]", flush=True)


if __name__ == "__main__":
    main()
