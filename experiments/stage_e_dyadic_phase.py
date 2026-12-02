import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from src.architectures.fit import FeatureTransport, SequenceFlow
from src.baselines.coupling import AttentionCoupling
from src.candidates.dyadic_character_phase import DyadicCharacterPhase
from src.evaluators.dyadic_phase_teacher import DyadicPhaseTeacher


OUTPUT = Path(__file__).parent / "results" / "stage_e_dyadic_phase_v1"
CONFIG = {"seeds": [2197, 2203, 2207], "train_length": 32, "test_lengths": [32, 128, 512],
          "train_examples": 12288, "held_examples": 2048, "batch": 96, "steps": 600, "lr": 0.012,
          "width": 16, "dense_width": 6, "dense_depth": 4, "radial_shapes": [2, 1], "cpu_threads": 3}
MODELS = ("dyadic_joint", "dyadic_local", "dyadic_cap_4", "banked_dyadic", "dense_coupling")


def build(name):
    if name == "dense_coupling":
        return SequenceFlow(2, lambda: AttentionCoupling(2, CONFIG["dense_width"], positional=True),
                            CONFIG["dense_depth"], feature_factory=FeatureTransport)
    return DyadicCharacterPhase(width=CONFIG["width"], positional=False,
                                context="local" if name == "dyadic_local" else "factored",
                                geometry="banked" if name == "banked_dyadic" else "dyadic",
                                max_interval=4 if name == "dyadic_cap_4" else None)


def batch_score(name, model, teacher, x):
    latent, d = model.inverse(x)
    return teacher.base_log_prob(latent) + d if name == "dense_coupling" else d


def oracle_checks(teacher):
    outputs = []
    for length in (4, 16, 64, 256):
        columns = np.concatenate(teacher._coordinates(np.eye(length)), axis=-1)
        spans = [size for size in teacher.supports(length) for _ in range(length // size)] + [length]
        assert np.array_equal(columns.T @ columns, np.diag(spans))
        power, angles = teacher._base(48, length, 553 + length)
        centers, guards = teacher._parameters(power)
        a = teacher._translate(angles, centers, 1)
        b = teacher._translate(a, centers, -1)
        first = np.max(abs(np.exp(1j * b) - np.exp(1j * angles)))
        a = teacher._translate(angles, centers, -1)
        b = teacher._translate(a, centers, 1)
        second = np.max(abs(np.exp(1j * b) - np.exp(1j * angles)))
        assert max(first, second) < 1e-13
        assert all((guard <= 1 + 1e-14).all() for guard in guards)
        outputs.append({"length": length, "forward_inverse_max": float(first), "inverse_forward_max": float(second)})
    return outputs


def summarize_radius_laws():
    rows = []
    rng = np.random.default_rng(4119)
    for shape in CONFIG["radial_shapes"]:
        for length in (32, 512, 8192):
            power = rng.gamma(shape, 1 / shape, size=(1024, length))
            guard = 4 / ((1 / power).mean(axis=-1) * (1 + power.mean(axis=-1))**2)
            rows.append({"shape": shape, "length": length, "sample_mean_guard": float(guard.mean()),
                         "sample_median_guard": float(np.median(guard)),
                         "constant_center_exact_kl_gain": float(-np.log1p(-(0.78 * guard)**2).mean())})
    return rows


def heldout_state(teacher, length, seed):
    count = CONFIG["held_examples"]
    observed = teacher.sample(count, length, seed, observed=True)
    base = teacher.sample(count, length, seed + 3013, observed=False)
    factors, expected, _, _ = teacher.phase_factors(observed)
    _, _, initial_amplitude, guard = teacher.phase_factors(base)
    score = np.concatenate(factors, axis=-1).sum(axis=-1)
    return observed, base, expected, initial_amplitude, guard, score


@torch.no_grad()
def evaluate(name, model, teacher, values):
    observations, latent, expected, amplitude, guard, score = values
    length = observations.shape[-2]
    batch_size = min(256, max(24, 8192 // length))
    estimate = torch.cat([batch_score(name, model, teacher, part).double() for part in observations.split(batch_size)])
    if name == "dense_coupling":
        estimate -= teacher.base_log_prob(observations).double()
    gap = (score - estimate.numpy()) / length
    generated = torch.cat([model(part)[0] for part in latent.split(batch_size)])
    _, angle = teacher.polar(generated.double().numpy())
    moments = [(np.exp(1j * phase - 1j * np.angle(target))).real.mean()
               for phase, target in zip(teacher._coordinates(angle), amplitude)]
    spans = (*teacher.supports(length), length)
    level = [{"span": span, "role": "global" if i == len(spans) - 1 else "contrast",
              "number_of_heads": expected[i].shape[-1], "potential_gain_nats_per_sequence": float(expected[i].sum(axis=-1).mean()),
              "mean_guard": float(guard[i].mean()), "oracle_aligned_moment": float(abs(amplitude[i]).mean()),
              "fitted_aligned_moment": float(moments[i])} for i, span in enumerate(spans)]
    cap_floor = None
    if name == "dyadic_cap_4":
        cap_floor = sum(record["potential_gain_nats_per_sequence"] for record in level if record["span"] > 4) / length
    x, y = latent[:32], observations[:32]
    out, delta = model(x)
    recovered, inverse = model.inverse(out)
    back, other = model.inverse(y)
    closed, forward = model(back)
    return {"excess_nats_per_plane": float(gap.mean()), "excess_standard_error": float(gap.std(ddof=1) / math.sqrt(len(gap))),
            "teacher_gain_nats_per_plane": float(score.mean() / length), "model_gain_nats_per_plane": float(estimate.mean() / length),
            "analytic_omitted_floor_nats_per_plane": cap_floor, "scales": level,
            "forward_inverse_max": float((recovered - x).abs().max()), "inverse_forward_max": float((closed - y).abs().max()),
            "logdet_closure_max": max(float((delta + inverse).abs().max()), float((other + forward).abs().max()))}


def fit(name, seed, teacher, inputs, indices):
    torch.manual_seed(seed)
    model = build(name)
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["lr"])
    started = time.perf_counter()
    for step, index in enumerate(indices):
        if step == 3 * len(indices) // 4:
            for group in optimizer.param_groups:
                group["lr"] *= 0.3
        x = inputs[index]
        loss = -batch_score(name, model, teacher, x).mean() / x.shape[-2]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model, time.perf_counter() - started


def main():
    torch.set_num_threads(CONFIG["cpu_threads"])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "runs.jsonl"
    rows = [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines()] if path.is_file() else []
    complete = {(row["name"], row["seed"]) for row in rows}
    info = {"config": CONFIG, "models": list(MODELS), "torch": torch.__version__, "numpy": np.__version__,
            "oracle_checks": oracle_checks(DyadicPhaseTeacher()), "radius_law_check": summarize_radius_laws()}
    config_path = OUTPUT / "config.json"
    if config_path.is_file():
        assert json.loads(config_path.read_text(encoding="utf-8")) == info
    else:
        config_path.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with path.open("a", encoding="utf-8", buffering=1) as stream:
        for seed in CONFIG["seeds"]:
            axis = float(np.random.default_rng(seed + 5003).uniform(-np.pi, np.pi))
            target = DyadicPhaseTeacher(axis=axis)
            inputs = target.sample(CONFIG["train_examples"], CONFIG["train_length"], seed + 8087)
            generator = torch.Generator().manual_seed(seed + 9127)
            indices = torch.randint(len(inputs), (CONFIG["steps"], CONFIG["batch"]), generator=generator)
            heldout = {shape: (DyadicPhaseTeacher(axis=axis, radial_shape=shape), {}) for shape in CONFIG["radial_shapes"]}
            for shape, (teacher, blocks) in heldout.items():
                for length in CONFIG["test_lengths"]:
                    blocks[length] = heldout_state(teacher, length, seed + 10009 + length + 1009 * shape)
            for name in MODELS:
                if (name, seed) in complete:
                    continue
                model, seconds = fit(name, seed, target, inputs, indices)
                scores = {str(shape): {str(length): evaluate(name, model, teacher, block) for length, block in blocks.items()}
                          for shape, (teacher, blocks) in heldout.items()}
                row = {"seed": seed, "name": name, "teacher_axis": axis, "seconds": seconds, "heldout": scores,
                       "parameters": sum(parameter.numel() for parameter in model.parameters())}
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                rows.append(row)
                pair = [scores[str(shape)]["512"]["excess_nats_per_plane"] for shape in CONFIG["radial_shapes"]]
                print(seed, name, pair, f"{seconds:.2f}s", flush=True)
    summary = {}
    for name in MODELS:
        selected = [row for row in rows if row["name"] == name]
        summary[name] = {}
        for shape in CONFIG["radial_shapes"]:
            values = [row["heldout"][str(shape)]["512"]["excess_nats_per_plane"] for row in selected]
            summary[name][str(shape)] = {"mean_512_excess_nats_per_plane": float(np.mean(values)),
                                         "seed_sd": float(np.std(values, ddof=1))}
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
