import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from src.architectures.hybrid import Composition
from src.candidates.adaptive_hadamard_hyperedge import AdaptiveHadamardHyperedge
from src.candidates.adaptive_hyperedge_phase import AdaptiveHyperedgePhase


ROOT = Path(__file__).parent / "results"
OUTPUT = ROOT / "stage_e_overlapping_phase_heads_v1.json"
CONFIG = {"seeds": [1009, 1013, 1019], "train_tokens": 32, "transfer_tokens": [96, 256],
          "train_examples": 10240, "held_examples": 4096, "batch": 96, "steps": 500, "lr": 0.015,
          "damping": 0.15, "limit": 0.87, "strength": [0.73, 0.67], "scales": [0.55, 1.65],
          "models": ["joint_hadamard", "one_global", "serial_two"]}


class PositiveHyperedge(AdaptiveHyperedgePhase):
    def _layout(self, x):
        state, valid, signs, count = super()._layout(x)
        return state, valid, torch.ones_like(signs), count


def build_model(name):
    settings = {"damping": CONFIG["damping"], "limit": CONFIG["limit"],
                "heads": 2, "width": 8, "readout_scale": 6.0}
    if name == "joint_hadamard":
        return AdaptiveHadamardHyperedge(**settings)
    if name == "one_global":
        return AdaptiveHyperedgePhase(**settings)
    return Composition([AdaptiveHyperedgePhase(**settings), PositiveHyperedge(**settings)])


def quotient(angles):
    even = angles[..., ::2].sum(axis=-1)
    odd = angles[..., 1::2].sum(axis=-1)
    return np.stack((even - odd, even + odd), axis=-1)


def sample(count, tokens, axes, seed, observed):
    rng = np.random.default_rng(seed)
    modes = rng.integers(0, 2, size=(count, 2))
    radius = rng.rayleigh(size=(count, tokens))
    for role in (0, 1):
        radius[:, role::2] *= np.asarray(CONFIG["scales"])[modes[:, role], None]
    theta = rng.uniform(-np.pi, np.pi, size=(count, tokens))
    energy = radius**2 / (1 + radius**2)
    grouped = np.stack((energy[:, ::2].mean(axis=-1), energy[:, 1::2].mean(axis=-1)), axis=-1)
    score = np.tanh(7 * (grouped - 0.42))
    mass = np.stack(((1 / radius[:, ::2]**2).sum(axis=-1), (1 / radius[:, 1::2]**2).sum(axis=-1)), axis=-1)
    guard = 1 / (1 + CONFIG["damping"] * (1 / radius + radius**2).mean(axis=-1))
    guard *= 2 / np.sqrt(mass.sum(axis=-1) * (1 / mass).sum(axis=-1))
    center = np.asarray(CONFIG["strength"]) * guard[:, None] * score * np.exp(1j * axes)
    if observed:
        delta = -2 * np.angle(1 + center.conj() * np.exp(1j * quotient(theta)))
        theta[:, 0] += 0.5 * (delta[:, 0] + delta[:, 1])
        theta[:, 1] += 0.5 * (delta[:, 1] - delta[:, 0])
    state = torch.from_numpy(np.stack((radius * np.cos(theta), radius * np.sin(theta)), axis=-1)).float()
    base_score = np.log1p(-abs(center)**2)
    density = base_score - 2 * np.log(abs(1 - center.conj() * np.exp(1j * quotient(theta))))
    return {"state": state, "exact": torch.from_numpy(density.sum(axis=-1)), "score_sign": torch.from_numpy(np.sign(score)),
            "per_head_expected_gain": (-base_score.mean(axis=0)).tolist(), "moment": abs(center).mean(axis=0).tolist(),
            "common_guard_mean": float(guard.mean())}


@torch.no_grad()
def measure(model, test, base, axes):
    fitted_score = torch.cat([model.inverse(x)[1] for x in test["state"].split(256)]).double()
    excess = test["exact"] - fitted_score
    states = torch.cat([model(x)[0] for x in base["state"].split(256)])
    theta = torch.atan2(states[..., 1], states[..., 0]).double().numpy()
    projected = torch.from_numpy(np.cos(quotient(theta) - axes))
    signed_moments = projected.T @ base["score_sign"] / len(states)
    x, y = base["state"][:32], test["state"][:32]
    z, ld = model(x)
    reconstructed, il = model.inverse(z)
    latent, first = model.inverse(y)
    closure, second = model(latent)
    return {"oracle_excess_nats_per_sequence": float(excess.mean()), "excess_standard_error": float(excess.std() / math.sqrt(len(excess))),
            "teacher_gain_nats_per_sequence": float(test["exact"].mean()), "fit_gain_nats_per_sequence": float(fitted_score.mean()),
            "per_head_expected_gain": test["per_head_expected_gain"], "analytic_signed_moments": base["moment"],
            "sampled_signed_moment_matrix": signed_moments.tolist(), "common_guard_mean": test["common_guard_mean"],
            "forward_inverse_max": float((reconstructed - x).abs().max()),
            "independent_inverse_forward_max": float((closure - y).abs().max()),
            "logdet_closure_max": max(float((ld + il).abs().max()), float((first + second).abs().max()))}


def run(seed):
    axes = np.random.default_rng(seed + 5003).uniform(-np.pi, np.pi, 2)
    train = sample(CONFIG["train_examples"], CONFIG["train_tokens"], axes, seed + 4013, observed=True)["state"]
    random = torch.Generator().manual_seed(seed + 1701)
    batches = torch.randint(len(train), (CONFIG["steps"], CONFIG["batch"]), generator=random)
    sizes = [CONFIG["train_tokens"], *CONFIG["transfer_tokens"]]
    heldout = {tokens: (sample(CONFIG["held_examples"], tokens, axes, seed + 8001 + tokens, observed=True),
                        sample(CONFIG["held_examples"], tokens, axes, seed + 10009 + tokens, observed=False))
               for tokens in sizes}
    rows = []
    for name in CONFIG["models"]:
        torch.manual_seed(seed)
        model = build_model(name)
        optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["lr"])
        start = time.perf_counter()
        for step, indices in enumerate(batches):
            if step == 3 * len(batches) // 4:
                optimizer.param_groups[0]["lr"] *= 0.3
            loss = -model.inverse(train[indices])[1].mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        elapsed = time.perf_counter() - start
        results = {str(n): measure(model, *data, axes) for n, data in heldout.items()}
        row = {"seed": seed, "model": name, "phase_axes": axes.tolist(), "parameters": sum(p.numel() for p in model.parameters()),
               "seconds": elapsed, "heldout": results}
        rows.append(row)
        print(seed, name, [round(r["oracle_excess_nats_per_sequence"], 6) for r in results.values()],
              f"{elapsed:.2f}s", flush=True)
    return rows


def main():
    torch.set_num_threads(2)
    rows = [row for seed in CONFIG["seeds"] for row in run(seed)]
    result = {"config": CONFIG, "torch": torch.__version__, "numpy": np.__version__, "rows": rows}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
