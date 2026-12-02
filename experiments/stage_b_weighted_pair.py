import json
import statistics
import time
from pathlib import Path

import torch

from src.candidates.attention_kernel import bounded_attention
from src.candidates.weighted_paired_rotation import WeightedPairedRotation
from src.evaluators.mathematics import examine


OUTPUT = Path(__file__).parent / "results" / "stage_b_weighted_pair_v1"
CONFIG = {
    "seeds": [113, 227, 349], "models": ["weighted", "uniform"], "tokens": 16,
    "transfer_lengths": [32, 128, 512], "features": 4, "heads": 2, "width": 10,
    "threads": 2, "steps": 320, "batch_size": 96, "learning_rate": 0.006,
    "train_examples": 4096, "test_examples": 512, "transfer_examples": 256,
    "initial_angle": 0.27, "context_limit": 1.15, "floor": 0.18,
    "teacher_base": [0.27, -0.29], "teacher_gain": 1.12, "teacher_mass_offset": 0.17,
    "small_distractor": 0.025,
}


class SourceWeightControl(WeightedPairedRotation):
    def __init__(self, mode):
        super().__init__(CONFIG["features"], heads=CONFIG["heads"], width=CONFIG["width"], level=0,
                         positional=False, floor=CONFIG["floor"], initial_angle=CONFIG["initial_angle"],
                         context_limit=CONFIG["context_limit"])
        self.mode = mode

    def _context_with_statistics(self, query, key, value, descriptions):
        if self.mode == "uniform":
            return bounded_attention(query, key, value, "linear")
        return super()._context_with_statistics(query, key, value, descriptions)


class SparseTeacher:
    @staticmethod
    def apply(state, sign):
        left, right = state[..., ::2, :], state[..., 1::2, :]
        gram = (left.square() + right.square()).reshape(*left.shape[:-1], 2, 2)
        norm = gram.sum(dim=-1)
        damp = 1 / (1 + norm)
        contrast = (gram[..., 0] - gram[..., 1]) * damp
        energy = (norm * damp).sum(dim=-1)
        mass = energy.square()
        signed = (3.2 * contrast + 0.32 * contrast.flip(-1)).tanh()
        aggregate = (mass[..., None] * signed).sum(dim=-2) / (
            CONFIG["teacher_mass_offset"] + mass.sum(dim=-1, keepdim=True))
        q = (2.1 * contrast.flip(-1)).tanh()
        offset = (1.25 * aggregate[..., None, :] + 0.34 * q * aggregate.flip(-1)[..., None, :]).tanh()
        angle = sign * (state.new_tensor(CONFIG["teacher_base"]) + CONFIG["teacher_gain"] * damp * offset)
        c, s = angle.cos().repeat_interleave(2, dim=-1), angle.sin().repeat_interleave(2, dim=-1)
        first = c * left - s * right
        second = s * left + c * right
        out = torch.stack((first, second), dim=-2).flatten(-3, -2)
        return out, state.new_zeros(state.shape[:-2])

    def __call__(self, x):
        return self.apply(x, 1)

    def inverse(self, y):
        return self.apply(y, -1)


TEACHER = SparseTeacher()


def sample(examples, seed, dtype=torch.float32):
    random = torch.Generator().manual_seed(seed)
    slots, d = CONFIG["tokens"] // 2, CONFIG["features"]
    active = torch.randn(examples, 3, 2, 2, 2, dtype=dtype, generator=random)
    active = active / active.square().sum(dim=-3, keepdim=True).sqrt()
    settings = torch.rand(examples, 3, 2, 3, dtype=dtype, generator=random)
    s = settings[..., 0]
    radii = active.new_tensor([0.49, 0.82, 0.72])[None, :, None] + s * active.new_tensor([0.30, 1.35, 1.11])[None, :, None]
    sign = (settings[..., 1] > 0.5).to(dtype) * 2 - 1
    contrast = sign * (0.50 + 0.46 * settings[..., 2])
    contrast[:, 0] *= 0.22
    proportions = torch.stack((1 + contrast, 1 - contrast), dim=-1) * 0.5
    amplitudes = radii[..., None] * proportions.sqrt()
    active = (active * amplitudes[:, :, None]).reshape(examples, 3, 2, d)
    locations = torch.rand(examples, slots, dtype=dtype, generator=random).argsort(dim=-1)[:, :3]
    x = active.new_zeros(examples, slots, 2, d)
    x[torch.arange(examples)[:, None], locations] = active
    return x.flatten(-3, -2), locations


def distractors(state, locations, tokens, seed, policy):
    old_tokens, features = state.shape[-2:]
    slots = tokens // 2
    x = state.new_zeros(len(state), slots, 2, features)
    if policy != "exact_zero":
        random = torch.Generator().manual_seed(seed)
        scale = CONFIG["small_distractor"]
        if policy == "fixed_total_energy":
            scale = scale * ((old_tokens // 2 - 3) / (slots - 3))**0.5
        x = torch.randn(x.shape, dtype=state.dtype, generator=random) * scale
    batch = torch.arange(len(state))[:, None]
    original = state.reshape(len(state), -1, 2, features)
    x[batch, locations] = original[batch, locations]
    return x.flatten(-3, -2)


def pair_slice(x, indices):
    return x.reshape(len(x), -1, 2, x.shape[-1])[torch.arange(len(x)), indices]


def error_fraction(actual, expected, null):
    return float((actual - expected).square().sum() / (expected - null).square().sum())


def round_trip(reference, output):
    return float(((reference - output).norm(dim=(-2, -1)) / reference.norm(dim=(-2, -1))).max())


@torch.no_grad()
def evaluate(model, x, loc_x, y, loc_y):
    target_y, _ = TEACHER(x)
    target_x, _ = TEACHER.inverse(y)
    actual_y, ld = model(x)
    actual_x, ild = model.inverse(y)
    recovered_x, check_ild = model.inverse(actual_y)
    recovered_y, check_ld = model(actual_x)
    receiver = loc_x[:, 0]
    inverse_receiver = loc_y[:, 0]
    return {
        "forward_mse_relative_identity": error_fraction(actual_y, target_y, x),
        "inverse_mse_relative_identity": error_fraction(actual_x, target_x, y),
        "receiver_forward_mse_relative_identity": error_fraction(pair_slice(actual_y, receiver),
                                                                 pair_slice(target_y, receiver), pair_slice(x, receiver)),
        "receiver_inverse_mse_relative_identity": error_fraction(pair_slice(actual_x, inverse_receiver),
                                                                 pair_slice(target_x, inverse_receiver), pair_slice(y, inverse_receiver)),
        "forward_inverse_max_relative": round_trip(x, recovered_x),
        "independent_inverse_forward_max_relative": round_trip(y, recovered_y),
        "logdet_closure_max": max(float((ld + check_ild).abs().max()), float((ild + check_ld).abs().max())),
    }


@torch.no_grad()
def interventions(model, x, locations):
    prior = x.reshape(len(x), -1, 2, x.shape[-1])
    batch = torch.arange(len(x))
    source, receiver = locations[:, 1], locations[:, 0]
    base_model = pair_slice(model(x)[0], receiver)
    base_teacher = pair_slice(TEACHER(x)[0], receiver)
    result = {}
    for mode in ("content", "energy"):
        changed = prior.clone()
        if mode == "content":
            changed[batch, source] = prior[batch, source][..., [1, 0, 3, 2]]
        else:
            changed[batch, source] *= 0.14
        adjusted = changed.reshape_as(x)
        model_change = pair_slice(model(adjusted)[0], receiver) - base_model
        teacher_change = pair_slice(TEACHER(adjusted)[0], receiver) - base_teacher
        result[f"{mode}_response_mse_relative_zero"] = error_fraction(model_change, teacher_change, 0)
        result[f"{mode}_response_rms"] = float(model_change.square().mean().sqrt())
        result[f"{mode}_teacher_response_rms"] = float(teacher_change.square().mean().sqrt())
    return result


def train(mode, seed, x, target, test_x, loc_x, test_y, loc_y):
    torch.manual_seed(seed)
    model = SourceWeightControl(mode)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["learning_rate"])
    random = torch.Generator().manual_seed(seed + 50000)
    scale = (target - x).square().mean()
    start = time.perf_counter()
    for _ in range(CONFIG["steps"]):
        idx = torch.randint(len(x), (CONFIG["batch_size"],), generator=random)
        out, _ = model(x[idx])
        loss = (out - target[idx]).square().mean() / scale
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    elapsed = time.perf_counter() - start
    switch = SourceWeightControl("uniform" if mode == "weighted" else "weighted")
    switch.load_state_dict(model.state_dict())
    test = {**evaluate(model, test_x, loc_x, test_y, loc_y), **interventions(model, test_x, loc_x)}
    transfer = {}
    count = CONFIG["transfer_examples"]
    test_x, loc_x, test_y, loc_y = test_x[:count], loc_x[:count], test_y[:count], loc_y[:count]
    for tokens in CONFIG["transfer_lengths"]:
        policies = ["exact_zero"]
        if tokens == CONFIG["transfer_lengths"][-1]:
            policies += ["fixed_total_energy", "small_each_slot"]
        for policy in policies:
            padded_x = distractors(test_x, loc_x, tokens, seed + 60000, policy)
            padded_y = distractors(test_y, loc_y, tokens, seed + 70000, policy)
            transfer[f"{tokens}_{policy}"] = {
                **evaluate(model, padded_x, loc_x, padded_y, loc_y), **interventions(model, padded_x, loc_x),
                "opposite_weighting_intervention": interventions(switch, padded_x, loc_x),
            }
    return {"seed": seed, "model": mode, "parameters": sum(p.numel() for p in model.parameters()),
            "training_seconds": elapsed, "test": test, "transfer": transfer}


def preflight():
    x, roles = sample(1, 3601, torch.float64)
    y, _ = sample(1, 3602, torch.float64)
    real_target, _ = TEACHER(x)
    padded = distractors(x, roles, 128, 3603, "exact_zero")
    transferred, _ = TEACHER(padded)
    padding_disagreement = float((transferred[..., :x.shape[-2], :] - real_target).abs().max())
    keys = ("inverse_forward_relative", "forward_inverse_independent_relative", "forward_logdet_error",
            "inverse_logdet_error", "inverse_jacobian_product_error", "condition")
    result = examine(TEACHER, x[0], y[0])
    assert padding_disagreement < 1e-12 and max(abs(result[k]) for k in keys[:-1]) < 1e-12
    return {"oracle_zero_padding_disagreement": padding_disagreement, **{k: result[k] for k in keys}}


def summarize(values):
    first = values[0]
    if isinstance(first, dict):
        return {key: summarize([item[key] for item in values]) for key in first}
    return {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values)}


def main():
    torch.set_num_threads(CONFIG["threads"])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    metadata = {**CONFIG, "device": "cpu", "torch": torch.__version__}
    (OUTPUT / "config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    (OUTPUT / "checks.json").write_text(json.dumps(preflight(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    runs = OUTPUT / "runs.jsonl"
    rows = [json.loads(line) for line in runs.read_text(encoding="utf-8").splitlines()] if runs.exists() else []
    completed = {(row["seed"], row["model"]) for row in rows}
    with runs.open("a", encoding="utf-8", buffering=1) as log:
        for seed in CONFIG["seeds"]:
            x, _ = sample(CONFIG["train_examples"], seed + 10000)
            target, _ = TEACHER(x)
            test_x, loc_x = sample(CONFIG["test_examples"], seed + 20000)
            test_y, loc_y = sample(CONFIG["test_examples"], seed + 30000)
            for mode in CONFIG["models"]:
                if (seed, mode) in completed:
                    continue
                row = train(mode, seed, x, target, test_x, loc_x, test_y, loc_y)
                log.write(json.dumps(row, allow_nan=False) + "\n")
                rows.append(row)
                print(seed, mode, row["test"]["receiver_forward_mse_relative_identity"],
                      row["transfer"]["512_exact_zero"]["content_response_mse_relative_zero"], flush=True)
    expected = {(seed, mode) for seed in CONFIG["seeds"] for mode in CONFIG["models"]}
    assert len(rows) == len(expected) and {(row["seed"], row["model"]) for row in rows} == expected
    summary = {}
    for mode in CONFIG["models"]:
        group = [row for row in rows if row["model"] == mode]
        summary[mode] = {"parameters": group[0]["parameters"],
                         "training_seconds": summarize([row["training_seconds"] for row in group]),
                         "test": summarize([row["test"] for row in group]),
                         "transfer": summarize([row["transfer"] for row in group])}
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
