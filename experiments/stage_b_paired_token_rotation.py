import json
import math
import statistics
import time
from pathlib import Path

import torch

from src.candidates.paired_token_rotation import PairedTokenRotation
from src.evaluators.mathematics import examine


OUTPUT = Path(__file__).parent / "results" / "stage_b_paired_token_rotation_v1"
CONFIG = {
    "seeds": [113, 227, 349], "models": ["static", "local", "mean_query", "linear", "softmax"],
    "tokens": 16, "transfer_tokens": 32, "features": 4, "heads": 2, "width": 12,
    "train_examples": 4096, "test_examples": 1024, "intervention_examples": 96,
    "iterations": 340, "batch_size": 96, "learning_rate": 0.006, "threads": 2,
    "base_angles": [0.82, -0.78], "context_scale": 0.92, "teacher_temperature": 3.2,
}


class RotationAblation(PairedTokenRotation):
    def __init__(self, mode, tokens, level=None):
        super().__init__(CONFIG["features"], heads=CONFIG["heads"], width=CONFIG["width"],
                         level=tokens.bit_length() - 2 if level is None else level,
                         kernel="linear" if mode == "linear" else "softmax", positional=True)
        self.mode = mode
        with torch.no_grad():
            self.base_angle.copy_((torch.tensor(CONFIG["base_angles"]) / math.pi).atanh())

    def _context(self, query, key, value):
        if self.mode == "static":
            return torch.zeros_like(value)
        if self.mode == "local":
            return value
        if self.mode == "mean_query":
            query = query.mean(dim=-2, keepdim=True).expand_as(query).contiguous()
        return super()._context(query, key, value)


def pair_data(x):
    left, right = x.chunk(2, dim=-2)
    diagonal = left.square() + right.square()
    fractions = diagonal.reshape(*diagonal.shape[:-1], 2, 2)
    norm = (1 + fractions.sum(dim=-1)).rsqrt()
    f0, f1, f2, f3 = (fractions * norm.square()[..., None]).flatten(-2).unbind(-1)
    positions = (torch.arange(left.shape[-2], device=x.device, dtype=x.dtype) + 0.5) * (2 * math.pi / left.shape[-2])
    a = f0 - f1
    b = f2 - f3
    query = torch.stack((7.2 * a + 0.91 * positions.sin(),
                         -6.8 * b + 0.68 * (2 * positions).cos()), dim=-1).tanh()
    key = torch.stack((-7.1 * b + 0.74 * positions.cos(),
                       6.3 * a - 0.87 * (2 * positions).sin()), dim=-1).tanh()
    value = torch.stack((6.4 * b + 0.33 * a + 0.40 * positions.sin(),
                         -6.7 * a + 0.46 * b - 0.48 * positions.cos()), dim=-1).tanh()
    return left, right, norm, query, key, value


def teacher(x, direction=1, use_context=True):
    left, right, norm, query, key, value = pair_data(x)
    scores = (CONFIG["teacher_temperature"] * query[..., :, None, :] * key[..., None, :, :]).softmax(dim=-2)
    context = (scores * value[..., None, :, :]).sum(dim=-2)
    angles = x.new_tensor(CONFIG["base_angles"]) + use_context * CONFIG["context_scale"] * norm * context
    c0, c1 = (direction * angles).cos().unbind(-1)
    s0, s1 = (direction * angles).sin().unbind(-1)
    c = torch.stack((c0, c0, c1, c1), dim=-1)
    s = torch.stack((s0, s0, s1, s1), dim=-1)
    return torch.cat((c * left - s * right, s * left + c * right), dim=-2), angles


def random_sequences(examples, tokens, seed, dtype=torch.float32):
    generator = torch.Generator().manual_seed(seed)
    features = CONFIG["features"]
    x = torch.randn(examples, tokens, features, generator=generator, dtype=dtype)
    mixing = x.new_tensor([[1.1, 0.3, 0.1, 0.0], [0.05, 0.6, 0.0, 0.15],
                           [0.0, 0.3, 1.32, -0.2], [0.14, 0.05, 0.0, 0.8]])
    global_shape = 0.65 * torch.rand(examples, 1, features, generator=generator, dtype=dtype) - 0.325
    local_shape = 1.15 * torch.rand(examples, tokens, features, generator=generator, dtype=dtype) - 0.575
    return (x @ mixing) * (global_shape + local_shape).exp()


def merge_architecture(mode, tokens, learned, level=None):
    chosen = RotationAblation(mode, tokens, level=level)
    chosen.load_state_dict(learned.state_dict())
    return chosen.eval()


def discrepancy(reference, observed):
    return ((reference - observed).norm(dim=(-2, -1)) /
            reference.norm(dim=(-2, -1)).clamp_min(1e-12)).max().item()


@torch.no_grad()
def held_out(tokens, seed):
    x = random_sequences(CONFIG["test_examples"], tokens, seed)
    y = random_sequences(CONFIG["test_examples"], tokens, seed + 731)
    return x, y, teacher(x)[0], teacher(y, -1)[0], teacher(x, use_context=False)[0], teacher(y, -1, False)[0]


@torch.no_grad()
def evaluate(model, data):
    x, independently_sampled_y, reference_y, reference_x, static_y, static_x = data
    prediction, ld = model(x)
    backward, ild = model.inverse(independently_sampled_y)
    recovered_x, cancel_ild = model.inverse(prediction)
    recovered_y, cancel_ld = model(backward)
    combined_head_rms = (prediction - reference_y).square().reshape(
        *prediction.shape[:-1], CONFIG["heads"], -1).mean(dim=(0, 1, 3)).sqrt().tolist()
    return {
        "forward_context_normalized_mse": float((prediction - reference_y).square().sum() /
                                                 (static_y - reference_y).square().sum()),
        "inverse_context_normalized_mse": float((backward - reference_x).square().sum() /
                                                 (static_x - reference_x).square().sum()),
        "forward_full_displacement_normalized_mse": float((prediction - reference_y).square().sum() /
                                                           (x - reference_y).square().sum()),
        "inverse_full_displacement_normalized_mse": float((backward - reference_x).square().sum() /
                                                           (independently_sampled_y - reference_x).square().sum()),
        "per_head_forward_rms": combined_head_rms,
        "forward_inverse_max_relative": discrepancy(x, recovered_x),
        "independent_inverse_forward_max_relative": discrepancy(independently_sampled_y, recovered_y),
        "logdet_closure_max": max(float((ld + cancel_ild).abs().max()), float((ild + cancel_ld).abs().max())),
    }


@torch.no_grad()
def intervention(tokens, seed, model=None):
    x = random_sequences(CONFIG["intervention_examples"], tokens, seed)
    half = tokens // 2
    local = x.clone()
    local[:, [0, half], :] = x[:, [0, half], :] * x.new_tensor([2.4, 0.35, 0.42, 2.2])
    remote = x.clone()
    remote[:, 1:half, :] = x[:, 1:half, :] * x.new_tensor([0.38, 2.2, 1.8, 0.47])
    remote[:, half + 1:, :] = x[:, half + 1:, :] * x.new_tensor([0.38, 2.2, 1.8, 0.47])
    joint = remote.clone()
    joint[:, [0, half], :] = local[:, [0, half], :]

    def observe(state):
        if model is None:
            output, angles = teacher(state)
        else:
            output, _ = model(state)
            pair = torch.stack(state.chunk(2, dim=-2), dim=-2)
            angles = model._angles(pair)
        return output[:, [0, half], :], angles[:, 0], pair_data(state)[2][:, 0]

    y, angles, damp = observe(x)
    y_remote, angles_remote, _ = observe(remote)
    _, angles_local, damp_local = observe(local)
    _, angles_joint, _ = observe(joint)
    normalized_signal = (angles_remote - angles) / damp
    mixed_difference = (angles_joint - angles_local) / damp_local - normalized_signal
    return {
        "remote_only_pair_output_rms": float((y_remote - y).square().mean().sqrt()),
        "remote_angle_rms_by_head": (angles_remote - angles).square().mean(dim=0).sqrt().tolist(),
        "mixed_context_rms_by_head": mixed_difference.square().mean(dim=0).sqrt().tolist(),
    }


def train(mode, seed, x, target, reference, tests, transfer):
    torch.manual_seed(seed)
    tokens = CONFIG["tokens"]
    model = RotationAblation(mode, tokens)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["learning_rate"], weight_decay=1e-4)
    batches = torch.Generator().manual_seed(seed + 50000)
    denominator = (target - reference).square().mean()
    start = time.perf_counter()
    for _ in range(CONFIG["iterations"]):
        indices = torch.randint(len(x), (CONFIG["batch_size"],), generator=batches)
        prediction, _ = model(x[indices])
        objective = (prediction - target[indices]).square().mean() / denominator
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        optimizer.step()
    training_time = time.perf_counter() - start
    transfer_model = merge_architecture(mode, CONFIG["transfer_tokens"], model)
    result = {
        "seed": seed, "model": mode, "parameters": sum(p.numel() for p in model.parameters()),
        "training_seconds": training_time, "test": evaluate(model, tests),
        "double_length": evaluate(transfer_model, transfer),
        "intervention": intervention(tokens, seed + 60000, model),
        "teacher_intervention": intervention(tokens, seed + 60000),
    }
    if mode == "softmax":
        mismatched = merge_architecture(mode, tokens, model, level=0)
        result["wrong_graph_same_weights"] = evaluate(mismatched, tests)
    return result


def preflight():
    torch.manual_seed(1973)
    tokens = 8
    x = random_sequences(1, tokens, 991, torch.float64)[0]
    y = random_sequences(1, tokens, 992, torch.float64)[0]
    tx, _ = teacher(x)
    ix, _ = teacher(tx, -1)
    iy, _ = teacher(y, -1)
    ty, _ = teacher(iy)
    base = torch.autograd.functional.jacobian(lambda v: teacher(v)[0], x, vectorize=True).reshape(x.numel(), x.numel())
    inverse = torch.autograd.functional.jacobian(lambda v: teacher(v, -1)[0], tx, vectorize=True).reshape_as(base)
    reciprocal_jacobian_error = float((inverse @ base - torch.eye(x.numel(), dtype=x.dtype)).abs().max())
    teacher_result = {"forward_inverse_max_relative": discrepancy(x, ix),
                      "independent_inverse_forward_max_relative": discrepancy(y, ty),
                      "full_logdet": float(torch.linalg.slogdet(base)[1]),
                      "inverse_jacobian_max_error": reciprocal_jacobian_error}
    assert max(map(abs, teacher_result.values())) < 1e-12
    keys = ("inverse_forward_relative", "forward_inverse_independent_relative", "forward_logdet_error",
            "inverse_logdet_error", "inverse_jacobian_product_error", "condition")
    model_result = {}
    for mode in CONFIG["models"]:
        model = RotationAblation(mode, tokens).double()
        with torch.no_grad():
            model.output.weight.normal_(std=0.2)
            model.output.bias.normal_(std=0.12)
        check = examine(model, x, y)
        model_result[mode] = {key: check[key] for key in keys}
        assert max(abs(check[key]) for key in keys[:-1]) < 1e-12, (mode, check)
    return {"teacher": teacher_result, "models": model_result}


def summary(rows):
    def stats(x):
        return {"mean": statistics.mean(x), "sample_sd": statistics.stdev(x)}

    result = {}
    for mode in CONFIG["models"]:
        group = [row for row in rows if row["model"] == mode]
        reference = group[0]
        result[mode] = {"parameters": reference["parameters"],
                        "training_seconds": stats([row["training_seconds"] for row in group])}
        scopes = ["test", "double_length", "intervention", "teacher_intervention"]
        if mode == "softmax":
            scopes += ["wrong_graph_same_weights"]
        for scope in scopes:
            result[mode][scope] = {}
            for name, value in reference[scope].items():
                values = [row[scope][name] for row in group]
                result[mode][scope][name] = [stats(list(items)) for items in zip(*values)] if isinstance(value, list) else stats(values)
    return result


def main():
    torch.set_num_threads(CONFIG["threads"])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    metadata = {**CONFIG, "device": "cpu", "torch": torch.__version__}
    (OUTPUT / "config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    audit = preflight()
    (OUTPUT / "checks.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    result_path = OUTPUT / "runs.jsonl"
    rows = [json.loads(line) for line in result_path.read_text(encoding="utf-8").splitlines()] if result_path.exists() else []
    completed = {(row["seed"], row["model"]) for row in rows}
    expected = {(seed, mode) for seed in CONFIG["seeds"] for mode in CONFIG["models"]}
    with result_path.open("a", encoding="utf-8", buffering=1) as log:
        for seed in CONFIG["seeds"]:
            x = random_sequences(CONFIG["train_examples"], CONFIG["tokens"], seed + 10000)
            target, _ = teacher(x)
            reference, _ = teacher(x, use_context=False)
            tests = held_out(CONFIG["tokens"], seed + 20000)
            transfer = held_out(CONFIG["transfer_tokens"], seed + 30000)
            for mode in CONFIG["models"]:
                if (seed, mode) in completed:
                    continue
                row = train(mode, seed, x, target, reference, tests, transfer)
                log.write(json.dumps(row, allow_nan=False) + "\n")
                rows.append(row)
                print(seed, mode, row["test"]["forward_context_normalized_mse"],
                      row["double_length"]["forward_context_normalized_mse"], flush=True)
    assert len(rows) == len(expected) and {(row["seed"], row["model"]) for row in rows} == expected
    (OUTPUT / "summary.json").write_text(json.dumps(summary(rows), indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
