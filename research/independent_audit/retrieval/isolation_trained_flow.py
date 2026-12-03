import hashlib
import json
from pathlib import Path

import torch

from research.independent_audit.retrieval.isolation_continuation import SWITCH, fit_arm, study_data
from research.independent_audit.retrieval.isolation_learning import ADDRESS, BATCH, LENGTHS, RATE, SEEDS, STEPS, TEST_SIZE, WIDTH, signed_target
from src.candidates.isolated_pair import IsolatedPairFlow, pair_fractions
from src.candidates.stable_slot_transport import hyperbolic_stretch


DIRECTORY = Path(__file__).resolve().parent
ORIGINAL = DIRECTORY / "isolation_continuation_results.json"
WEIGHTS = DIRECTORY / "isolation_continuation_readouts.json"
OUTPUT = DIRECTORY / "isolation_trained_flow_results.json"


def save_readouts():
    frames, hidden, tests = study_data()
    original = json.loads(ORIGINAL.read_text(encoding="utf-8"))
    stored = {"format": "row-major query.weight and key.weight, float32", "flow_class": "src.candidates.isolated_pair.IsolatedPairFlow",
              "flow_kwargs": {"address_width": ADDRESS, "payload_width": WIDTH, "key_width": 1, "reach": 3.0},
              "torch": torch.__version__, "cpu_threads": 1, "training_length": 4, "evaluation_lengths": LENGTHS,
              "training_batch": BATCH, "test_examples_per_length": TEST_SIZE, "steps": STEPS, "switch": SWITCH,
              "adam_rate": RATE, "adam_state_carried": True, "initialization": "Gaussian readout rows normalized once",
              "address_basis_generator_seed": 813415, "training_generator_seeds": [308201+s for s in SEEDS],
              "evaluation_generator_seeds": [776410+n for n in LENGTHS], "training_initialization_seeds": SEEDS,
              "target": "signed bilateral swap with paired output values only",
              "archived_metrics_sha256": hashlib.sha256(ORIGINAL.read_bytes()).hexdigest(), "seeds": {}}
    for seed in SEEDS:
        model, replay = fit_arm(seed, "continuation", frames, hidden, tests)
        previous = next(r for r in original["runs"] if r["seed"] == seed and r["arm"] == "continuation")
        observed = json.loads(json.dumps(replay["checkpoints"]))
        if observed != previous["checkpoints"]:
            raise RuntimeError(f"Replay differs from archived metrics for seed {seed}")
        w = model.directions.detach()
        stored["seeds"][seed] = {"query.weight": w[:1].tolist(), "key.weight": w[1:].tolist()}
    WEIGHTS.write_text(json.dumps(stored, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return tests


@torch.no_grad()
def load_flow(readouts, kwargs, enabled):
    model = IsolatedPairFlow(**kwargs).double()
    for p in model.parameters():
        p.zero_()
    model.query.weight.copy_(torch.tensor(readouts["query.weight"], dtype=torch.float64))
    model.key.weight.copy_(torch.tensor(readouts["key.weight"], dtype=torch.float64))
    if enabled:
        generator = torch.Generator().manual_seed(3891)
        model.chart.weight.copy_(.025 * torch.randn(model.chart.weight.shape, dtype=torch.float64, generator=generator))
        model.chart.bias.copy_(torch.linspace(-.06, .06, 2*ADDRESS, dtype=torch.float64))
        model.base_gain.copy_(torch.linspace(-.1, .2, 2*ADDRESS, dtype=torch.float64))
        model.volume.weight.copy_(.04 * torch.randn(model.volume.weight.shape, dtype=torch.float64, generator=generator))
        model.volume.bias.copy_(torch.linspace(-.05, .09, 2*WIDTH, dtype=torch.float64))
    return model


@torch.no_grad()
def paired_embedding(model, test):
    q, k, perm, x, y = test
    address = torch.cat((q, k), dim=2).double()
    errors = []
    ratios = []
    logdet = 0.0
    address_error = 0.0
    for src, inverse in ((x, False), (y, True)):
        u, v = src.double().chunk(2, dim=1)
        packed = torch.cat((address, u, v), dim=2)
        target = signed_target(src.double(), perm, inverse)
        output, ld = model(packed, inverse)
        predicted = torch.cat(output[:, :, 2*ADDRESS:].chunk(2, dim=2), dim=1)
        ratio = (predicted - target).square().sum() / (src.double() - target).square().sum()
        ratios.append(float(ratio))
        errors.append(float((model(output, not inverse)[0] - packed).abs().max()))
        logdet = max(logdet, float(ld.abs().max()))
        address_error = max(address_error, float((output[:, :, :2*ADDRESS] - address).abs().max()))
    return {"teacher_forward_ratio": ratios[0], "teacher_inverse_ratio": ratios[1],
            "roundtrip_max": max(errors), "ld_max": logdet, "raw_address_error": address_error}


def fixture(model, seed):
    generator = torch.Generator().manual_seed(seed)
    desired = ([-3.4, 3.4], [3.84, -2.78]) if seed == 131 else ([-3.2, 3.8], [4.25, -2.66])
    banks = []
    for w, points in zip((model.query.weight.detach()[0], model.key.weight.detach()[0]), desired):
        axes = torch.randn(2, ADDRESS, dtype=torch.float64, generator=generator)
        point = torch.tensor(points, dtype=torch.float64)
        banks.append(axes + (point - axes @ w)[:, None] * w / w.square().sum())
    payloads = .85 * torch.randn(2, 2*WIDTH, dtype=torch.float64, generator=generator)
    return torch.cat((*banks, payloads), dim=1)


@torch.no_grad()
def fractions(model, state, inverse):
    values = state[:, 2*ADDRESS:]
    source = state[:, :2*ADDRESS] + model.chart(values).tanh()
    if inverse:
        source, _ = hyperbolic_stretch(source, -model.base_gain.tanh())
        values, _ = hyperbolic_stretch(values, -0.5 * model.volume(source).tanh())
    q, k = source.chunk(2, dim=1)
    u, v = values.chunk(2, dim=1)
    return pair_fractions(model.query(q)[None], model.key(k)[None], u[None], v[None], model.reach)[0]


def full_checks(model):
    checks = {}
    for seed, inverse in ((131, False), (132, True)):
        state = fixture(model, seed)
        mapped, ld = model(state[None], inverse)
        restored, back = model(mapped, not inverse)
        jacobian = torch.func.jacrev(lambda t: model(t[None], inverse)[0][0])(state).reshape(state.numel(), state.numel())
        sign, full = torch.linalg.slogdet(jacobian)
        f = fractions(model, state, inverse)
        checks["inverse_then_forward" if inverse else "forward_then_inverse"] = {
            "dimension": state.numel(), "active_angle_fractions": f[f > 0].tolist(),
            "maximum_raw_address_motion": float((mapped[0, :, :2*ADDRESS] - state[:, :2*ADDRESS]).abs().max().detach()),
            "logdet": ld.item(), "jacobian_sign": sign.item(), "full_matrix_logdet": full.item(),
            "roundtrip_max": (restored[0] - state).abs().max().item(), "ld_closure_abs": (ld + back).abs().item(),
            "ambient_ld_error": (ld - full).abs().item()}
        if not bool(((f > 0) & (f < 1)).any()) or ld.abs().item() < .001:
            raise ValueError("Fixture does not exercise partial routing and volume change")
        if sign.item() != 1 or (ld - full).abs().item() > 1e-10 or (restored[0] - state).abs().max().item() > 1e-10:
            raise RuntimeError("The complete flow failed its FP64 ambient determinant or two-sided inverse check")
    return checks


def run():
    torch.set_num_threads(1)
    tests = save_readouts()
    stored = json.loads(WEIGHTS.read_text(encoding="utf-8"))
    archive = json.loads(ORIGINAL.read_text(encoding="utf-8"))
    results = {"readouts_sha256": hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
               "archived_180_and_240_metrics_exact_replay_all_seeds": True,
               "nonzero_chart_and_volume_generator_seed": 3891, "source_target_fixture_seeds": [131, 132], "seeds": {}}
    for s, w in stored["seeds"].items():
        base = load_flow(w, stored["flow_kwargs"], False)
        complete = load_flow(w, stored["flow_kwargs"], True)
        held = {n: paired_embedding(base, t) for n, t in zip(LENGTHS, tests)}
        original = next(row for row in archive["runs"] if row["arm"] == "continuation" and row["seed"] == int(s))
        delta = max(abs(v["teacher_"+name] - original["checkpoints"]["240"][str(n)][name])
                    for n, v in held.items() for name in ("forward_ratio", "inverse_ratio"))
        if delta > 1e-7:
            raise RuntimeError("Embedding changed the archived supervised task scores")
        results["seeds"][s] = {"held_complete_with_identity_extra_transforms": held,
                               "max_supervised_ratio_difference_from_archive": delta, "active_complete": full_checks(complete)}
    OUTPUT.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(WEIGHTS)
    print(OUTPUT)


if __name__ == "__main__":
    run()
