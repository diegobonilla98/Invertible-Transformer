import json
import time
from pathlib import Path

import numpy as np
import torch

from src.candidates.periodic_mobius import PeriodicMobius


OUTPUT = Path(__file__).parent / "results" / "stage_e_periodic_phase_v1.json"
CONFIG = {"seeds": [887, 907, 911], "features": 3, "train_tokens": 16, "transfer_tokens": 64,
          "train_examples": 8192, "held_examples": 4096, "batch": 96, "steps": 400, "learning_rate": 0.012,
          "context_limit": 0.85, "teacher_amplitude": 0.75, "base_scales": [0.39, 1.85],
          "score_center": 0.43, "score_gain": 7.0, "attention_heads": 2, "attention_width": 5}
MODELS = {"first_only": (1, 1), "mixed": (1, 2), "static_mixed": (1, 2)}


def teacher_draw(count, tokens, axes, seed):
    random = np.random.default_rng(seed)
    modes = random.integers(0, 2, size=count)
    scale = np.asarray(CONFIG["base_scales"])[modes, None, None]
    shape = (count, tokens // 2, CONFIG["features"])
    radius = scale * random.rayleigh(size=shape)
    angle = random.uniform(-np.pi, np.pi, size=shape)
    original = np.exp(1j * angle)
    energy = radius**2 / (1 + radius**2)
    recipient = 4 * energy * (1 - energy)
    score = np.tanh(CONFIG["score_gain"] * (energy.mean(axis=(1, 2)) - CONFIG["score_center"]))
    amplitude = CONFIG["teacher_amplitude"] * recipient * score[:, None, None] * axes
    change = 1 + np.conj(amplitude) * original**2
    phase = original * np.conj(change) / abs(change)
    state = radius * phase
    data = np.stack((state.real, state.imag), axis=2).reshape(count, tokens, CONFIG["features"])
    likelihood_gain = np.log1p(-abs(amplitude)**2) - 2 * np.log(abs(1 - np.conj(amplitude) * phase**2))
    expected_gap = -np.log1p(-abs(amplitude)**2)
    return (torch.from_numpy(data), torch.from_numpy(likelihood_gain.mean(axis=(1, 2))),
            float(expected_gap.mean()), torch.from_numpy(modes))


def make_model(name):
    static = name == "static_mixed"
    model = PeriodicMobius(CONFIG["features"], orders=MODELS[name], heads=CONFIG["attention_heads"],
                          width=CONFIG["attention_width"], limit=CONFIG["context_limit"],
                          readout_scale=0 if static else 1)
    if static:
        model.project.requires_grad_(False)
        model.readout.requires_grad_(False)
    return model


@torch.no_grad()
def evaluate(model, held):
    data, exact, bound, modes = held
    dimensions = data.shape[-2] * data.shape[-1] // 2
    estimated = torch.cat([model.inverse(batch.float())[1].double() for batch in data.split(256)]) / dimensions
    gap = exact - estimated
    independent = data[:32].float()
    latent, inverse_ld = model.inverse(independent)
    recovered, forward_ld = model(latent)
    model_output, ld = model(independent)
    recovered_input, il = model.inverse(model_output)
    return {"teacher_gap_nats_per_plane": float(gap.mean()), "teacher_gap_standard_error": float(gap.std() / gap.numel()**0.5),
            "frozen_first_only_floor_nats_per_plane": bound, "teacher_gain_nats_per_plane": float(exact.mean()),
            "fit_gain_nats_per_plane": float(estimated.mean()),
            "regime_gain_nats_per_plane": [float(estimated[modes == i].mean()) for i in (0, 1)],
            "independent_inverse_forward_max": float((recovered - independent).abs().max()),
            "forward_inverse_max": float((recovered_input - independent).abs().max()),
            "logdet_closure_max": max(float((inverse_ld + forward_ld).abs().max()), float((ld + il).abs().max()))}


def run(seed):
    axes = np.exp(1j * np.random.default_rng(seed + 1747).uniform(-np.pi, np.pi, CONFIG["features"]))
    train = teacher_draw(CONFIG["train_examples"], CONFIG["train_tokens"], axes, seed + 2701)[0].float()
    heldout = {tokens: teacher_draw(CONFIG["held_examples"], tokens, axes, seed + 8001 + tokens)
               for tokens in (CONFIG["train_tokens"], CONFIG["transfer_tokens"])}
    batch_rng = torch.Generator().manual_seed(seed + 5794)
    batches = torch.randint(len(train), (CONFIG["steps"], CONFIG["batch"]), generator=batch_rng)
    records = []
    for model_name in MODELS:
        torch.manual_seed(seed)
        model = make_model(model_name)
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer = torch.optim.Adam(parameters, lr=CONFIG["learning_rate"])
        started = time.perf_counter()
        for indices in batches:
            logdet = model.inverse(train[indices])[1]
            loss = -logdet.mean() / (train.shape[1] * train.shape[2] // 2)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        record = {"seed": seed, "model": model_name, "parameters": sum(parameter.numel() for parameter in parameters),
                  "training_seconds": time.perf_counter() - started,
                  "heldout": {str(tokens): evaluate(model, data) for tokens, data in heldout.items()}}
        records.append(record)
        print(seed, model_name, record["heldout"][str(CONFIG["transfer_tokens"])]["teacher_gap_nats_per_plane"], flush=True)
    return records


def main():
    torch.set_num_threads(2)
    rows = [row for seed in CONFIG["seeds"] for row in run(seed)]
    result = {"config": CONFIG, "torch": torch.__version__, "numpy": np.__version__, "rows": rows}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
