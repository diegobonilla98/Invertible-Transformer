import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.architectures.fit import FeatureTransport, SequenceFlow
from src.baselines.coupling import AttentionCoupling
from src.candidates.overlap_cycle_phase import OverlapCyclePhase
from src.evaluators.extensive_phase_cycle_teacher import ExtensivePhaseCycleTeacher


OUTPUT = Path(__file__).parent / "results" / "stage_e_extensive_phase_cycle_v1"
CONFIG = {"seeds": [2131, 2137, 2141], "train_tokens": 32, "held_tokens": [32, 128, 512],
          "train_examples": 12288, "held_examples": 3072, "steps": 650, "batch": 96,
          "lr": 0.012, "cpu_threads": 3, "teacher_local_axis_scale": 0.35,
          "width": 12, "dense_width": 6, "dense_layers": 4, "limit": 0.9,
          "matched_seconds": 12.0, "budgets": ["updates", "wall_time"]}
MODELS = ("banked_factored", "banked_mean", "banked_local", "adjacent_factored", "independent_banks", "dense_coupling")


class IndependentBankFlow(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = OverlapCyclePhase(width=CONFIG["width"], limit=CONFIG["limit"], geometry="adjacent")

    def _apply_banks(self, x, operation):
        half = x.shape[-2] // 2
        banks = x.reshape(*x.shape[:-2], 2, half, 2)
        out, ld = operation(banks)
        return out.reshape_as(x), ld.sum(dim=-1)

    def forward(self, x):
        return self._apply_banks(x, self.layer)

    def inverse(self, y):
        return self._apply_banks(y, self.layer.inverse)


def build_model(name):
    if name == "dense_coupling":
        return SequenceFlow(2, lambda: AttentionCoupling(2, CONFIG["dense_width"], positional=True),
                            CONFIG["dense_layers"], feature_factory=FeatureTransport)
    if name == "independent_banks":
        return IndependentBankFlow()
    geometry, context = name.split("_")
    return OverlapCyclePhase(width=CONFIG["width"], limit=CONFIG["limit"], geometry=geometry, context=context)


def batch_score(name, model, teacher, x):
    latent, ld = model.inverse(x)
    if name == "dense_coupling":
        return teacher.base_log_prob(latent) + ld
    return ld


@torch.no_grad()
def heldout_score(name, model, teacher, observations, latent):
    length = observations.shape[-2]
    batch_size = min(256, max(24, 8192 // length))
    score = torch.cat([batch_score(name, model, teacher, batch).double()
                       for batch in observations.split(batch_size)])
    if name == "dense_coupling":
        score -= teacher.base_log_prob(observations).double()
    target = teacher.phase_log_prob(observations).double()
    excess = (target - score) / length
    generated = torch.cat([model(batch)[0] for batch in latent.split(batch_size)])
    center = teacher.amplitudes(latent)
    align = center / center.abs().clamp_min(1e-8)
    aligned_moment = (teacher.characters(generated) * align.conj()).real
    z, inverse = model.inverse(observations[:32])
    recovered, forward = model(z)
    y, direct = model(latent[:32])
    restored, reverse = model.inverse(y)

    def mean_per_plane(value):
        return float(torch.as_tensor(value).double().mean() / length)

    return {"excess_nats_per_plane": float(excess.mean()),
            "excess_standard_error": float(excess.std() / math.sqrt(len(excess))),
            "gain_over_base_nats_per_plane": mean_per_plane(score),
            "teacher_gain_nats_per_plane": mean_per_plane(target),
            "product_baseline_analytic_floor": mean_per_plane(teacher.analytic_product_kl(observations)),
            "independent_banks_analytic_floor": mean_per_plane(teacher.analytic_independent_banks_kl(observations)),
            "aligned_generated_moment": float(aligned_moment.double().mean()),
            "aligned_teacher_moment": float(center.abs().double().mean()),
            "forward_inverse_max": float((restored - latent[:32]).abs().max()),
            "independent_inverse_forward_max": float((recovered - observations[:32]).abs().max()),
            "logdet_closure_max": max(float((inverse + forward).abs().max()), float((direct + reverse).abs().max()))}


def train_model(name, budget, seed, teacher, observations, random, heldout):
    torch.manual_seed(seed)
    model = build_model(name)
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["lr"])
    generator = torch.Generator().manual_seed(random)
    started = time.perf_counter()
    elapsed = 0.0
    step = 0
    decreased = False
    while True:
        fraction = step / CONFIG["steps"] if budget == "updates" else elapsed / CONFIG["matched_seconds"]
        if fraction >= 1:
            break
        if not decreased and fraction >= 0.75:
            for group in optimizer.param_groups:
                group["lr"] *= 0.3
            decreased = True
        indices = torch.randint(len(observations), (CONFIG["batch"],), generator=generator)
        x = observations[indices]
        loss = -batch_score(name, model, teacher, x).mean() / x.shape[-2]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        step += 1
        elapsed = time.perf_counter() - started
    return {"name": name, "budget": budget, "seed": seed, "updates": step, "train_seconds": elapsed,
            "parameters": sum(p.numel() for p in model.parameters()),
            "heldout": {str(length): heldout_score(name, model, teacher, *held) for length, held in heldout.items()}}


def summarize(rows):
    result = {}
    for budget in CONFIG["budgets"]:
        result[budget] = {}
        for name in MODELS:
            selected = [row for row in rows if row["budget"] == budget and row["name"] == name]
            if not selected:
                continue
            scores = [row["heldout"][str(CONFIG["held_tokens"][-1])]["excess_nats_per_plane"] for row in selected]
            result[budget][name] = {"mean_512_excess_nats_per_plane": float(np.mean(scores)),
                                    "seed_sd": float(np.std(scores, ddof=1)) if len(scores) >= 2 else None,
                                    "mean_updates": float(np.mean([row["updates"] for row in selected])),
                                    "mean_train_seconds": float(np.mean([row["train_seconds"] for row in selected]))}
    return result


def main():
    torch.set_num_threads(CONFIG["cpu_threads"])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    config_path = OUTPUT / "config.json"
    config = {"config": CONFIG, "models": list(MODELS), "torch": torch.__version__, "numpy": np.__version__}
    if config_path.is_file():
        assert json.loads(config_path.read_text(encoding="utf-8")) == config
    else:
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    rows_path = OUTPUT / "runs.jsonl"
    rows = [json.loads(row) for row in rows_path.read_text(encoding="utf-8").splitlines()] if rows_path.exists() else []
    completed = {(row["seed"], row["name"], row["budget"]) for row in rows}
    with rows_path.open("a", encoding="utf-8", buffering=1) as stream:
        for seed in CONFIG["seeds"]:
            axes = np.random.default_rng(seed + 5003).uniform(-np.pi, np.pi, 2).tolist()
            teacher = ExtensivePhaseCycleTeacher(axes=axes, local_axis_scale=CONFIG["teacher_local_axis_scale"])
            observations = teacher.sample(CONFIG["train_examples"], CONFIG["train_tokens"], seed + 3013, dtype=torch.float32)
            heldout = {length: (teacher.sample(CONFIG["held_examples"], length, seed + 7013 + length, dtype=torch.float32),
                                teacher.sample_base(CONFIG["held_examples"], length, seed + 9001 + length, dtype=torch.float32))
                       for length in CONFIG["held_tokens"]}
            shift = seed % len(MODELS)
            order = MODELS[shift:] + MODELS[:shift]
            for budget in CONFIG["budgets"]:
                for name in order:
                    if (seed, name, budget) in completed:
                        continue
                    row = train_model(name, budget, seed, teacher, observations, seed + 8011, heldout)
                    row["teacher_axes"] = axes
                    rows.append(row)
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    gap = row["heldout"][str(CONFIG["held_tokens"][-1])]["excess_nats_per_plane"]
                    print(seed, budget, name, f"512-plane gap {gap:.6f}", row["updates"],
                          f"{row['train_seconds']:.2f}s", flush=True)
    (OUTPUT / "summary.json").write_text(json.dumps(summarize(rows), indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
