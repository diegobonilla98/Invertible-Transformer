import json
import time
from pathlib import Path

import torch
from torch import nn

from experiments.stage_bc import measure
from experiments.stage_e_phase import data, phase_alignment
from src.candidates.edge import EdgeAttention, RelativePhaseOracle
from src.evaluators.synthetic import gaussian_log_density


CONFIG = {
    "tokens": 12, "features": 6, "train_size": 4096, "test_size": 2048,
    "batch_size": 128, "steps": 280, "learning_rate": 0.008, "seeds": [113, 227, 349],
    "models": ["balanced_matched", "balanced_wrong_route", "balanced_wrong_head", "graph_affine", "exact_oracle"],
}
OUTPUT = Path(__file__).parent / "results" / "stage_e_relative_v1"


class GraphAffine(nn.Module):
    def __init__(self, features, width=20):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(features, width), nn.SiLU(), nn.Linear(width, 2 * features))
        nn.init.normal_(self.net[-1].weight, std=0.05)
        nn.init.zeros_(self.net[-1].bias)

    def _transform(self, x, direction):
        n = x.shape[-2]
        split = (n + 1) // 2
        frozen, active = x[..., :split, :], x[..., split:, :]
        linked = frozen[..., :n - split, :].unflatten(-1, (-1, 2)).roll(shifts=1, dims=-2).flatten(-2)
        shift, logscale = self.net(linked).chunk(2, dim=-1)
        logscale = 0.85 * logscale.tanh()
        if direction == 1:
            mapped = active * logscale.exp() + shift
        else:
            mapped = (active - shift) * (-logscale).exp()
        return torch.cat((frozen, mapped), dim=-2), direction * logscale.sum(dim=(-2, -1))

    def forward(self, x):
        return self._transform(x, 1)

    def inverse(self, y):
        return self._transform(y, -1)


def make_model(name):
    d = CONFIG["features"]
    if name == "graph_affine":
        return GraphAffine(d)
    if name == "exact_oracle":
        return RelativePhaseOracle(d, strength=-1.65, balanced=True)
    topology = "adjacent" if name == "balanced_wrong_route" else "bipartite"
    shift = 0 if name == "balanced_wrong_head" else 1
    return EdgeAttention(d, heads=1, width=8, kernel="linear", relative=True, balanced=True,
                         topology=topology, partner_feature_shift=shift, limit=1.95)


def fit(name, seed, training, test, longer, device, model_factory=make_model,
        sequence_alignment=phase_alignment, settings=CONFIG, prefit=None):
    torch.manual_seed(seed)
    model = model_factory(name).to(device)
    if prefit is not None:
        setup = prefit(name, model, training[0])
    else:
        setup = {}
    parameters = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    batches = None
    if parameters:
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=1e-4)
        generator = torch.Generator(device=device).manual_seed(seed + 50000)
        batches = torch.randint(
            settings["train_size"], (settings["steps"], settings["batch_size"]), generator=generator, device=device
        )
    initial = measure(model, test, True)
    if device == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    history = []
    if batches is not None:
        for step, indices in enumerate(batches):
            x = training[0][indices]
            optimizer.zero_grad(set_to_none=True)
            mapped, logdet = model(x)
            loss = -(gaussian_log_density(mapped) + logdet).mean() / x[0].numel()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            if step % 40 == 39:
                history.append(float(loss.detach()))
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    with torch.no_grad():
        torch.manual_seed(seed + 66331)
        synthetic = model.inverse(torch.randn_like(test[0]))[0]
        alignment = float(sequence_alignment(synthetic))
    routing = getattr(model, "routing_weights", None)
    if routing is not None:
        setup["final_routing_weights"] = routing.detach().cpu().tolist()
    return {
        "model": name, "seed": seed, "parameters": parameters, "training_seconds": elapsed,
        "training_loss_every_40_steps": history, "initial": initial, "test": measure(model, test, True),
        "double_length": measure(model, longer, True), "generated_phase_alignment": alignment,
        "test_phase_alignment": float(sequence_alignment(test[0])), **setup,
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
