import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from src.candidates.adaptive_hyperedge_phase import AdaptiveHyperedgePhase


ROOT = Path(__file__).parent / "results"
OUTPUT = ROOT / "stage_e_adaptive_hyperedge_v1.json"
CONFIG = {"seeds": [983, 991, 997], "train_tokens": 24, "transfer_tokens": [96, 256],
          "train_examples": 10240, "held_examples": 3072, "batch": 96, "steps": 500, "lr": 0.015,
          "damping": 0.15, "limit": 0.87, "strength": 0.74, "scales": [0.55, 1.65], "group_size": 8}
MODELS = {"adaptive": None, "small_groups": 8}


def signed_phases(angles):
    return angles[..., ::2].sum(axis=-1) - angles[..., 1::2].sum(axis=-1)


def sample(count, tokens, phase_axis, seed, observed):
    random = np.random.default_rng(seed)
    modes = random.integers(0, 2, count)
    radius = np.asarray(CONFIG["scales"])[modes, None] * random.rayleigh(size=(count, tokens))
    angle = random.uniform(-np.pi, np.pi, size=(count, tokens))
    energy = radius**2 / (1 + radius**2)
    score = np.tanh(7 * (energy.mean(axis=-1) - 0.42))
    guard = 1 / (1 + CONFIG["damping"] * (1 / radius + radius**2).mean(axis=-1))
    signed_center = CONFIG["strength"] * score * guard
    axis = np.exp(1j * phase_axis)
    center = signed_center * axis
    if observed:
        angle[:, 0] += -2 * np.angle(1 + center.conj() * np.exp(1j * signed_phases(angle)))
    state = torch.from_numpy(np.stack((radius * np.cos(angle), radius * np.sin(angle)), axis=-1)).float()
    exact = np.log1p(-abs(center)**2) - 2 * np.log(abs(1 - center.conj() * np.exp(1j * signed_phases(angle))))
    product_radius_guard = (4 * energy * (1 - energy)).prod(axis=-1)
    clipped = axis * np.sign(signed_center) * np.minimum(abs(signed_center), CONFIG["limit"] * product_radius_guard)
    floor = -np.log1p(-abs(center)**2)
    product_guard_floor = floor - np.log1p(-abs(clipped)**2) + 2 * np.log(abs(1 - clipped.conj() * center))
    return {"state": state, "exact": torch.from_numpy(exact), "score": torch.from_numpy(score),
            "true_moment": float(abs(center).mean()), "theoretical_gap": float(floor.mean()),
            "optimal_product_guard_gap": float(product_guard_floor.mean()), "guard_mean": float(guard.mean()),
            "product_guard_median": float(np.median(product_radius_guard))}


def model_factory(name):
    return AdaptiveHyperedgePhase(group_size=MODELS[name], damping=CONFIG["damping"], limit=CONFIG["limit"],
                                  heads=2, width=6, readout_scale=5.0)


@torch.no_grad()
def evaluate(model, observations, base, phase_axis):
    density = torch.cat([model.inverse(x)[1] for x in observations["state"].split(256)]).double()
    excess = observations["exact"] - density
    sample_data = torch.cat([model(x)[0] for x in base["state"].split(256)])
    angle = torch.atan2(sample_data[..., 1], sample_data[..., 0]).double()
    statistic = (angle[..., ::2].sum(dim=-1) - angle[..., 1::2].sum(dim=-1) - phase_axis).cos()
    sample_moment = (statistic * base["score"].sign()).mean().item()
    primary = base["state"][:32]
    independent = observations["state"][:32]
    y, ld = model(primary)
    x, inverse_ld = model.inverse(y)
    latent, il = model.inverse(independent)
    reconstruction, fl = model(latent)
    return {"oracle_excess_nats_per_sequence": float(excess.mean()), "standard_error": float(excess.std() / math.sqrt(len(excess))),
            "teacher_gain_nats_per_sequence": float(observations["exact"].mean()),
            "fit_gain_nats_per_sequence": float(density.mean()), "sampled_signed_moment": sample_moment,
            "true_moment": base["true_moment"], "proper_scope_floor": observations["theoretical_gap"],
            "optimal_product_guard_gap": observations["optimal_product_guard_gap"], "guard_mean": observations["guard_mean"],
            "product_guard_median": observations["product_guard_median"],
            "forward_inverse_max": float((x - primary).abs().max()),
            "independent_inverse_forward_max": float((reconstruction - independent).abs().max()),
            "logdet_closure_max": max(float((ld + inverse_ld).abs().max()), float((il + fl).abs().max()))}


def run(seed):
    rng = np.random.default_rng(seed + 5003)
    axis = float(rng.uniform(-np.pi, np.pi))
    train = sample(CONFIG["train_examples"], CONFIG["train_tokens"], axis, seed + 4013, observed=True)["state"]
    random = torch.Generator().manual_seed(seed + 1701)
    batches = torch.randint(len(train), (CONFIG["steps"], CONFIG["batch"]), generator=random)
    sizes = [CONFIG["train_tokens"], *CONFIG["transfer_tokens"]]
    heldout = {tokens: (sample(CONFIG["held_examples"], tokens, axis, seed + 8001 + tokens, observed=True),
                        sample(CONFIG["held_examples"], tokens, axis, seed + 10009 + tokens, observed=False))
               for tokens in sizes}
    rows = []
    for name in MODELS:
        torch.manual_seed(seed)
        model = model_factory(name)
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
        results = {str(n): evaluate(model, *data, axis) for n, data in heldout.items()}
        row = {"seed": seed, "model": name, "axis": axis, "parameters": sum(p.numel() for p in model.parameters()),
               "seconds": elapsed, "heldout": results}
        rows.append(row)
        print(seed, name, [round(r["oracle_excess_nats_per_sequence"], 6) for r in results.values()],
              f"{elapsed:.2f}s", flush=True)
    return rows


def main():
    torch.set_num_threads(1)
    rows = [row for seed in CONFIG["seeds"] for row in run(seed)]
    result = {"config": CONFIG, "torch": torch.__version__, "numpy": np.__version__, "rows": rows}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
