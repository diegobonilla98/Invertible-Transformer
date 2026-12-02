import json
import time
from pathlib import Path

import torch

from experiments.stage_bc import PositionGauge, measure
from src.architectures.fit import SequenceFlow
from src.architectures.hybrid import Composition, MixedTorus
from src.baselines.coupling import AttentionCoupling
from src.candidates.lorentz import LorentzAttention
from src.candidates.seed import GramCayley
from src.candidates.torus import TorusAttention
from src.evaluators.phase_teacher import phase_forward
from src.evaluators.synthetic import gaussian_log_density


CONFIG = {
    "tokens": 12, "features": 6, "depth": 3, "train_size": 4096, "test_size": 2048,
    "batch_size": 128, "steps": 320, "learning_rate": 0.003, "seeds": [113, 227, 349],
    "models": ["fixed_torus", "rotated_torus", "mixed_torus", "hybrid", "lorentz",
               "coupling_positional", "coupling_wide"],
}
OUTPUT = Path(__file__).parent / "results" / "stage_e_phase_v1"


def make_model(name):
    d, depth = CONFIG["features"], CONFIG["depth"]
    def angular():
        return TorusAttention(d, width=4, kernel="linear", elliptic=True, positional=True)

    if name == "fixed_torus":
        return Composition(angular() for _ in range(depth))
    factories = {
        "rotated_torus": angular,
        "mixed_torus": lambda: MixedTorus(d, width=4),
        "hybrid": lambda: Composition([PositionGauge(d, GramCayley(d, 2)), angular()]),
        "lorentz": lambda: PositionGauge(d, LorentzAttention(d, 2, "linear")),
        "coupling_positional": lambda: AttentionCoupling(d, width=8, positional=True),
        "coupling_wide": lambda: AttentionCoupling(d, width=20, positional=True),
    }
    return SequenceFlow(d, factories[name], depth)


def data(size, tokens, seed, device):
    random = torch.Generator(device=device).manual_seed(seed)
    z = torch.randn(size, tokens, CONFIG["features"], device=device, generator=random)
    sample, logdet = phase_forward(z)
    return sample, gaussian_log_density(z) - logdet


def phase_alignment(x):
    n = x.shape[-2]
    split = (n + 1) // 2
    condition = x[:, :n - split].unflatten(-1, (-1, 2)).roll(shifts=1, dims=-2)
    active = x[:, split:].unflatten(-1, (-1, 2))
    cosine = (condition * active).sum(-1) / (condition.norm(dim=-1) * active.norm(dim=-1)).clamp_min(1e-10)
    return cosine.mean()


def fit(name, seed, training, test, longer, device):
    torch.manual_seed(seed)
    model = make_model(name).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["learning_rate"], weight_decay=1e-4)
    generator = torch.Generator(device=device).manual_seed(seed + 50000)
    batches = torch.randint(
        CONFIG["train_size"], (CONFIG["steps"], CONFIG["batch_size"]), generator=generator, device=device
    )
    initial = measure(model, test, True)
    if device == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    history = []
    for step, indices in enumerate(batches):
        x = training[0][indices]
        optimizer.zero_grad(set_to_none=True)
        z, logdet = model(x)
        loss = -(gaussian_log_density(z) + logdet).mean() / x[0].numel()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
        if step % 40 == 39:
            history.append(float(loss.detach()))
    if device == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    with torch.no_grad():
        torch.manual_seed(seed + 66331)
        samples, _ = model.inverse(torch.randn_like(test[0]))
        alignment = float(phase_alignment(samples))
        target_alignment = float(phase_alignment(test[0]))
    return {
        "model": name, "seed": seed, "parameters": sum(p.numel() for p in model.parameters()),
        "training_seconds": seconds, "history": history, "initial": initial,
        "test": measure(model, test, True), "double_length": measure(model, longer, True),
        "generated_phase_alignment": alignment, "test_phase_alignment": target_alignment,
    }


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
    complete = {(r["model"], r["seed"]) for r in existing}
    with results.open("a", encoding="utf-8", buffering=1) as log:
        for seed in CONFIG["seeds"]:
            n = CONFIG["tokens"]
            training = data(CONFIG["train_size"], n, seed + 10000, device)
            test = data(CONFIG["test_size"], n, seed + 20000, device)
            longer = data(CONFIG["test_size"], 2 * n, seed + 30000, device)
            for name in CONFIG["models"]:
                if (name, seed) not in complete:
                    result = fit(name, seed, training, test, longer, device)
                    log.write(json.dumps(result, allow_nan=False) + "\n")
                    gap = result["test"]["excess_nats_per_coordinate"]
                    print(f"{name} {seed} {gap:.6f}: alignment {result['generated_phase_alignment']:.4f}", flush=True)


if __name__ == "__main__":
    main()
