import json
import math
import time
from pathlib import Path

import torch
from torch import nn

from src.architectures.fit import SequenceFlow
from src.baselines.coupling import AttentionCoupling, IdentityMixer
from src.candidates.fibre import GramFibre
from src.candidates.seed import GramCayley
from src.evaluators.synthetic import create_samples, gaussian_log_density


CONFIG = {
    "features": 6,
    "tokens": 12,
    "depth": 3,
    "batch_size": 96,
    "train_size": 4096,
    "test_size": 1024,
    "steps": 240,
    "learning_rate": 0.003,
    "seeds": [113, 227, 349],
    "models": ["gram_fit", "fibre_fit", "feature_only", "coupling_matched", "coupling_wide"],
    "tasks": [
        "score_rotation", "positional_rotation", "relational_recovery",
        "relational_density", "mixture_density",
    ],
}
OUTPUT = Path(__file__).parent / "results" / "stage_bc_pilot_v1"


class PositionGauge(nn.Module):
    def __init__(self, features, mixer):
        super().__init__()
        self.mixer = mixer
        self.position_weights = nn.Parameter(torch.randn(4, features) * 0.05)

    def _offset(self, x):
        positions = (torch.arange(x.shape[-2], device=x.device, dtype=x.dtype) + 0.5) / x.shape[-2]
        phase = 2 * math.pi * positions
        dictionary = torch.stack((phase.sin(), phase.cos(), (2 * phase).sin(), (2 * phase).cos()), dim=-1)
        return dictionary @ self.position_weights

    def forward(self, x):
        offset = self._offset(x)
        y, logdet = self.mixer(x + offset)
        return y - offset, logdet

    def inverse(self, y):
        offset = self._offset(y)
        x, logdet = self.mixer.inverse(y + offset)
        return x - offset, logdet


def make_model(name, task):
    features = CONFIG["features"]
    factories = {
        "gram_fit": lambda: GramCayley(features, 2),
        "fibre_fit": lambda: GramFibre(features, 2),
        "feature_only": IdentityMixer,
        "coupling_matched": lambda: AttentionCoupling(features, 2),
        "coupling_wide": lambda: AttentionCoupling(features, 8),
    }

    def factory():
        mixer = factories[name]()
        needs_positions = task.startswith(("positional", "relational"))
        if needs_positions and name != "feature_only":
            mixer = PositionGauge(features, mixer)
        return mixer

    return SequenceFlow(features, factory, CONFIG["depth"])


def _nmse(actual, target):
    return (actual - target).square().sum() / target.square().sum()


@torch.no_grad()
def measure(model, data, density):
    x, expected = data
    forward, logdet = model(x)
    reconstructed, inverse_logdet = model.inverse(forward)
    independent = torch.randn_like(x)
    reverse, _ = model.inverse(independent)
    audit = {
        "roundtrip_relative_l2": float(_nmse(reconstructed, x).sqrt()),
        "independent_roundtrip_relative_l2": float(_nmse(model(reverse)[0], independent).sqrt()),
        "mean_abs_logdet_closure": float((logdet + inverse_logdet).abs().mean()),
    }
    if density:
        nats = -(gaussian_log_density(forward) + logdet) / x[0].numel()
        oracle = -expected / x[0].numel()
        return {
            **audit, "nats_per_coordinate": float(nats.mean()),
            "oracle_nats_per_coordinate": float(oracle.mean()),
            "excess_nats_per_coordinate": float((nats - oracle).mean()),
            "gaussian_nats_per_coordinate": float((-gaussian_log_density(x) / x[0].numel()).mean()),
        }
    return {
        **audit, "forward_nmse": float(_nmse(forward, expected)),
        "inverse_nmse": float(_nmse(model.inverse(expected)[0], x)),
        "identity_forward_nmse": float(_nmse(x, expected)),
    }


def fit(task, name, seed, training, test, longer, device):
    torch.manual_seed(seed)
    model = make_model(name, task).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["learning_rate"], weight_decay=1e-4)
    density = task.endswith("_density")
    generator = torch.Generator(device=device).manual_seed(seed + 50000)
    indices = torch.randint(
        CONFIG["train_size"], (CONFIG["steps"], CONFIG["batch_size"]), generator=generator, device=device
    )
    initial = measure(model, test, density)
    if device == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    loss_history = []
    for index, batch in enumerate(indices):
        features, target = (value[batch] for value in training)
        optimizer.zero_grad(set_to_none=True)
        mapped, logdet = model(features)
        if density:
            loss = -(gaussian_log_density(mapped) + logdet).mean() / features[0].numel()
        else:
            loss = (mapped - target).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
        if index % 20 == 19:
            loss_history.append(float(loss.detach()))
    if device == "cuda":
        torch.cuda.synchronize()
    duration = time.perf_counter() - started
    result = {
        "task": task, "model": name, "seed": seed,
        "parameters": sum(p.numel() for p in model.parameters()),
        "training_seconds": duration, "training_loss_every_20_steps": loss_history,
        "initial": initial, "test": measure(model, test, density),
        "double_length": measure(model, longer, density),
    }
    return result


def main():
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    metadata = {**CONFIG, "torch": torch.__version__, "device": device,
                "gpu": torch.cuda.get_device_name() if device == "cuda" else None}
    meta = OUTPUT / "config.json"
    if meta.exists():
        assert json.loads(meta.read_text(encoding="utf-8")) == metadata
    else:
        meta.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    results = OUTPUT / "runs.jsonl"
    existing = [json.loads(line) for line in results.read_text(encoding="utf-8").splitlines()] if results.exists() else []
    complete = {(r["task"], r["model"], r["seed"]) for r in existing}
    with results.open("a", encoding="utf-8", buffering=1) as log:
        for task in CONFIG["tasks"]:
            for seed in CONFIG["seeds"]:
                missing = [name for name in CONFIG["models"] if (task, name, seed) not in complete]
                if not missing:
                    continue
                n, d = CONFIG["tokens"], CONFIG["features"]
                training = create_samples(task, CONFIG["train_size"], n, d, seed + 10000, device)
                test = create_samples(task, CONFIG["test_size"], n, d, seed + 20000, device)
                longer = create_samples(task, CONFIG["test_size"], 2 * n, d, seed + 30000, device)
                for name in missing:
                    result = fit(task, name, seed, training, test, longer, device)
                    line = json.dumps(result, allow_nan=False)
                    log.write(line + "\n")
                    metrics = result["test"]
                    score = metrics.get("excess_nats_per_coordinate", metrics.get("forward_nmse"))
                    print(f"{task} {name} {seed} {score:.6f} [{result['training_seconds']:.2f}s]", flush=True)


if __name__ == "__main__":
    main()
