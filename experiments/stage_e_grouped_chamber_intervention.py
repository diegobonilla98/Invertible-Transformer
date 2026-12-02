import json
import statistics
import time
from pathlib import Path

import torch

from experiments.stage_e_grouped_chamber import set_probe
from src.candidates.grouped_chamber import GroupedChamberTransport
from src.evaluators.grouped_chamber_intervention_teacher import BASE_ANGLE, KEY, CovarianceSwitchTeacher, intervention_samples, receiver_phasors, reference_frame
from src.evaluators.mathematics import examine


OUTPUT = Path(__file__).parent / "results" / "stage_e_grouped_chamber_intervention_v1"
CONFIG = {"seeds": [137, 211, 353], "models": ["positive_pooled", "positive_full", "signed_full"], "threads": 2,
          "tokens": 16, "transfer_tokens": 32, "train_examples": 3072, "heldout_examples": 512,
          "steps": 520, "batch_size": 80, "learning_rate": 0.009, "heads": 2, "width": 12,
          "context_limit": 2.8, "phasor_weight": 0.9, "logdet_weight": 0.12}

TEACHER = CovarianceSwitchTeacher()
BASELINE = CovarianceSwitchTeacher(amplitude=0)


def build(mode, dtype=torch.float32):
    model = GroupedChamberTransport(4, group_size=4, inner=16.0, outer=36.0, heads=CONFIG["heads"],
                                    width=CONFIG["width"], learned_projection=True, initial_angle=BASE_ANGLE,
                                    context_limit=CONFIG["context_limit"], positional=False,
                                    context="pooled" if mode.endswith("pooled") else "attention",
                                    attention_kind="signed" if mode.startswith("signed") else "positive").to(dtype)
    set_probe(model, torch.tensor(KEY, dtype=dtype))
    model.probe.requires_grad_(False)
    return model


def paired_target(count, tokens, seed, inverse=False, sources_fraction=0.5):
    inputs_a, inputs_b, pairs = intervention_samples(count, tokens, seed, sources_fraction=sources_fraction)
    transform = TEACHER.inverse if inverse else TEACHER
    no_context = BASELINE.inverse if inverse else BASELINE
    reference_a, logdet_a = transform(inputs_a)
    reference_b, logdet_b = transform(inputs_b)
    baseline_a, baseline_b = no_context(inputs_a)[0], no_context(inputs_b)[0]
    phase = receiver_phasors(reference_a, reference_b, pairs)
    return {"input_a": inputs_a.float(), "input_b": inputs_b.float(), "pairs": pairs,
            "target_a": reference_a.float(), "target_b": reference_b.float(), "phase": phase.float(),
            "baseline_a": baseline_a.float(), "baseline_b": baseline_b.float(),
            "det_a": logdet_a.float(), "det_b": logdet_b.float()}


def mse_fraction(error, denominator):
    return error.square().sum() / denominator.square().sum().clamp_min(1e-12)


def attend_paired(transform, data):
    outputs, det = transform(torch.cat((data["input_a"], data["input_b"]), dim=0))
    a, b = outputs.chunk(2)
    return a, b, det, receiver_phasors(a, b, data["pairs"])


def contextual_reference(data):
    return torch.cat((data["target_a"] - data["baseline_a"], data["target_b"] - data["baseline_b"]))


def phase_null(phase):
    return phase.new_tensor([1, 0])


def relative_max(reference, output):
    return float(((reference - output).norm(dim=(-2, -1)) / reference.norm(dim=(-2, -1))).max())


@torch.no_grad()
def evaluate(model, data, inverse=False):
    transform = model.inverse if inverse else model
    reverse = model if inverse else model.inverse
    outputs_a, outputs_b, logdet, phase = attend_paired(transform, data)
    expected = torch.cat((data["target_a"], data["target_b"]))
    actual = torch.cat((outputs_a, outputs_b))
    reference = torch.cat((data["input_a"], data["input_b"]))
    recovered, inverse_ld = reverse(actual)
    target_phase = data["phase"]
    angles = torch.atan2(phase[..., 1], phase[..., 0])
    true_angles = torch.atan2(target_phase[..., 1], target_phase[..., 0])
    mixed = angles[..., 0] - angles[..., 1]
    target_mixed = true_angles[..., 0] - true_angles[..., 1]
    true_sine = target_phase[..., 1]
    directed = ((angles.sign() == true_angles.sign()) & (angles.abs() > 0.08)).float().mean()
    normalized_risk = mse_fraction(phase - target_phase, target_phase - phase_null(target_phase))
    if model.context == "pooled":
        assert float(normalized_risk) >= 1 - 2e-6
        assert float(mixed.abs().max()) < 2e-6
    return {
        "relative_contextual_cartesian_mse": float(mse_fraction(actual - expected, contextual_reference(data))),
        "relative_total_cartesian_mse": float(mse_fraction(actual - expected, reference - expected)),
        "receiver_phase_risk_relative_zero_response": float(normalized_risk),
        "teacher_receiver_angle_abs_mean_rad": float(true_angles.abs().mean()),
        "model_receiver_angle_abs_mean_rad": float(angles.abs().mean()),
        "mix_contrast_mean_ratio": float(mixed.mean() / target_mixed.mean()),
        "mean_teacher_mix_contrast_radians": float(target_mixed.mean()),
        "max_paired_receiver_difference_rad": float(mixed.abs().max()),
        "correct_direction_with_angle_margin": float(directed),
        "relative_sine_shape_error": float(mse_fraction(phase[..., 1] - true_sine, true_sine)),
        "logdet_rmse_per_coordinate": float((logdet - torch.cat((data["det_a"], data["det_b"]))).square().mean().sqrt() / reference[0].numel()),
        "roundtrip_max_relative": relative_max(reference, recovered),
        "logdet_closure_max": float((logdet + inverse_ld).abs().max()),
    }


def fit(mode, seed, training):
    torch.manual_seed(seed)
    model = build(mode)
    random = torch.Generator().manual_seed(seed + 50000)
    opt = torch.optim.AdamW(model.parameters(), lr=CONFIG["learning_rate"])
    started = time.perf_counter()
    for _ in range(CONFIG["steps"]):
        idx = torch.randint(len(training["input_a"]), (CONFIG["batch_size"],), generator=random)
        batch = {label: item[idx] for label, item in training.items()}
        a, b, det, phase = attend_paired(model, batch)
        expected = torch.cat((batch["target_a"], batch["target_b"]))
        state = mse_fraction(torch.cat((a, b)) - expected, contextual_reference(batch))
        target_phase = batch["phase"]
        phasor = mse_fraction(phase - target_phase, target_phase - phase_null(target_phase))
        target_ld = torch.cat((batch["det_a"], batch["det_b"]))
        logdet = mse_fraction(det - target_ld, target_ld)
        loss = state + CONFIG["phasor_weight"] * phasor + CONFIG["logdet_weight"] * logdet
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    elapsed = time.perf_counter() - started
    return model, elapsed


def train(mode, seed, training, tests):
    model, elapsed = fit(mode, seed, training)
    result = {"seed": seed, "model": mode, "training_seconds": elapsed,
              "trainable_parameters": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)}
    result.update({label: evaluate(model, data, label.endswith("inverse")) for label, data in tests.items()})
    return result


def held_out_datasets(seed):
    n = CONFIG["heldout_examples"]
    return {"test_forward": paired_target(n, CONFIG["tokens"], seed + 20000),
            "test_inverse": paired_target(n, CONFIG["tokens"], seed + 21000, inverse=True),
            "transfer_forward": paired_target(n, CONFIG["transfer_tokens"], seed + 30000),
            "transfer_inverse": paired_target(n, CONFIG["transfer_tokens"], seed + 31000, inverse=True),
            "source_fraction_shift_forward": paired_target(n, CONFIG["transfer_tokens"], seed + 40000, sources_fraction=0.25)}


def preflight():
    x, y, indices = intervention_samples(32, 16, 6003)
    assert torch.equal((x @ reference_frame(x))[torch.arange(len(x))[:, None, None, None], indices],
                       (y @ reference_frame(y))[torch.arange(len(y))[:, None, None, None], indices])
    px, py = TEACHER(x)[0], TEACHER(y)[0]
    p = receiver_phasors(px, py, indices)
    angles = torch.atan2(p[..., 1], p[..., 0])
    assert float(angles.sum(dim=-1).abs().max()) < 1e-12 and float(angles.abs().max()) < 1.57
    assert float(angles[..., 0].min()) > 0.75
    result = {"teacher_angle_positive_min": float(angles[..., 0].min()), "teacher_angle_abs_max": float(angles.abs().max()),
              "teacher_max_antisymmetry_error": float(angles.sum(dim=-1).abs().max())}
    for name in ("teacher", *CONFIG["models"]):
        stage = TEACHER if name == "teacher" else build(name, torch.float64)
        if name != "teacher":
            torch.testing.assert_close(stage._coordinate_chart(x, 1), x @ reference_frame(x), atol=1e-12, rtol=1e-12)
            with torch.no_grad():
                stage.readout.weight.normal_(std=0.3)
        check = examine(stage, x[0], y[0])
        fields = ("inverse_forward_relative", "forward_inverse_independent_relative", "forward_logdet_error",
                  "inverse_logdet_error", "inverse_jacobian_product_error", "condition")
        assert max(abs(check[k]) for k in fields[:-1]) < 1e-11, (name, check)
        result[name] = {k: check[k] for k in fields}
    return result


def summarize(values):
    if isinstance(values[0], dict):
        return {key: summarize([item[key] for item in values]) for key in values[0]}
    return {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values)}


def main():
    torch.set_num_threads(CONFIG["threads"])
    torch.manual_seed(90115)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    metadata = {**CONFIG, "device": "cpu", "torch": torch.__version__}
    (OUTPUT / "config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    (OUTPUT / "checks.json").write_text(json.dumps(preflight(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    path = OUTPUT / "runs.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    completed = {(row["seed"], row["model"]) for row in rows}
    with path.open("a", encoding="utf-8", buffering=1) as log:
        for seed in CONFIG["seeds"]:
            train_data = paired_target(CONFIG["train_examples"], CONFIG["tokens"], seed + 10000)
            tests = held_out_datasets(seed)
            for mode in CONFIG["models"]:
                if (seed, mode) in completed:
                    continue
                row = train(mode, seed, train_data, tests)
                log.write(json.dumps(row, allow_nan=False) + "\n")
                rows.append(row)
                print(seed, mode, row["test_forward"]["receiver_phase_risk_relative_zero_response"],
                      row["transfer_forward"]["receiver_phase_risk_relative_zero_response"], flush=True)
    expected = {(seed, mode) for seed in CONFIG["seeds"] for mode in CONFIG["models"]}
    assert len(rows) == len(expected) and {(row["seed"], row["model"]) for row in rows} == expected
    summary = {}
    for mode in CONFIG["models"]:
        group = [row for row in rows if row["model"] == mode]
        summary[mode] = {item: summarize([row[item] for row in group]) for item in group[0] if item not in ("seed", "model")}
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
