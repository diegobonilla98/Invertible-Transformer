import json
import math
import statistics
import time
from pathlib import Path

import torch
from torch import nn

from src.candidates.noncompact_quadrant_route import NoncompactQuadrantRoute


OUTPUT = Path(__file__).parent / "results" / "stage_e_noncompact_quadrant_likelihood_v1.json"
CONFIG = {
    "seeds": [1181, 1423, 1741],
    "features": 4,
    "train_tokens": 8,
    "transfer_tokens": 32,
    "train_examples": 8192,
    "eval_examples": 2048,
    "batch_size": 128,
    "steps": 160,
    "learning_rate": 0.075,
    "schedule": {"95": 0.03, "130": 0.012},
    "plateau": 0.4,
    "radius_scale": 1.0,
    "payload_scale": 2.0,
    "inner": 0.45,
    "outer": 0.65,
    "selector_log_mean": -0.5 * math.log(2),
    "selector_log_std": 0.36,
    "payload_std_period": [0.54, 1.0, 1.52, 0.82],
    "teacher_phase": 0,
    "teacher_angular_gain": 0.145,
    "teacher_payload_gain": 1.15,
    "initial_angular_gain": 0.018,
    "initial_payload_gain": 0.30,
    "threads": 2,
}
ARMS = {
    "phase_0": (0, True, True),
    "phase_1": (1, True, True),
    "angular_only": (CONFIG["teacher_phase"], True, False),
    "payload_only": (CONFIG["teacher_phase"], False, True),
}


class PartialQuadrantRoute(NoncompactQuadrantRoute):
    def __init__(self, geometry, phase, learn_angular, learn_payload):
        super().__init__(
            **geometry, phase=phase, angular_gain=CONFIG["initial_angular_gain"],
            payload_gain=CONFIG["initial_payload_gain"], learnable=True,
        )
        self.learn_angular = learn_angular
        self.learn_payload = learn_payload
        self.raw_angular.requires_grad_(learn_angular)
        self.raw_payload.requires_grad_(learn_payload)

    def _gains(self, like):
        a, b = super()._gains(like)
        return a if self.learn_angular else 0.0, b if self.learn_payload else 0.0


class Identity(nn.Module):
    def forward(self, inputs):
        return inputs, inputs.new_zeros(inputs.shape[:-2])

    def inverse(self, outputs):
        return self.forward(outputs)


def geometry():
    return {key: CONFIG[key] for key in ("features", "plateau", "radius_scale", "payload_scale", "inner", "outer")}


def payload_stds(tokens, like=None):
    constants = torch.tensor(CONFIG["payload_std_period"], dtype=torch.float64)
    pattern = constants[torch.arange(tokens) % constants.numel()]
    return pattern if like is None else pattern.to(like)


def sample_base(examples, tokens, random):
    features = CONFIG["features"]
    shape = (examples, tokens)
    signs = 2 * torch.randint(0, 2, shape, generator=random) - 1
    log_radius = CONFIG["selector_log_mean"] + CONFIG["selector_log_std"] * torch.randn(
        shape, dtype=torch.float64, generator=random
    )
    first = signs * (CONFIG["plateau"] + log_radius.exp())
    payload = torch.randn((*shape, features - 1), generator=random, dtype=torch.float64)
    payload = payload * payload_stds(tokens)[None, :, None]
    return torch.cat((first[..., None], payload), dim=-1)


def base_logprob(state):
    distance = state[..., 0].abs() - CONFIG["plateau"]
    supported = distance > 0
    log_distance = torch.where(supported, distance, 1).log()
    mean, deviation = CONFIG["selector_log_mean"], CONFIG["selector_log_std"]
    constant = 0.5 * math.log(2 * math.pi)
    first = -0.5 * ((log_distance - mean) / deviation).square() - log_distance - math.log(2 * deviation) - constant
    std = payload_stds(state.shape[-2], state)
    payload = -0.5 * (state[..., 1:] / std[..., None]).square() - std.log()[..., None] - constant
    total = first.sum(dim=-1) + payload.sum(dim=(-2, -1))
    return torch.where(supported.all(dim=-1), total, -torch.inf)


def nll_per_coordinate(model, observations):
    latent, inverse_logdet = model.inverse(observations)
    return -(base_logprob(latent) + inverse_logdet) / (observations.shape[-2] * observations.shape[-1])


@torch.no_grad()
def observations(oracle, examples, tokens, random):
    return oracle(sample_base(examples, tokens, random))[0]


def fit(name, observations, batches):
    model = PartialQuadrantRoute(geometry(), *ARMS[name]).double()
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(parameters, lr=CONFIG["learning_rate"])
    schedule = CONFIG["schedule"]
    started = time.perf_counter()
    trace = []
    for step, indices in enumerate(batches):
        if str(step) in schedule:
            optimizer.param_groups[0]["lr"] = schedule[str(step)]
        loss = nll_per_coordinate(model, observations[indices]).mean()
        assert bool(torch.isfinite(loss)), (name, step)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step in (0, 19, 39, 79, 119, len(batches) - 1):
            with torch.no_grad():
                a, b = model._gains(observations)
                trace.append({"step": step + 1, "batch_nll_nats_per_coordinate": float(loss),
                              "angular_gain_after_update": float(a), "payload_gain_after_update": float(b)})
    return model, {"trainable_parameters": sum(p.numel() for p in parameters), "trace": trace,
                   "fit_seconds": time.perf_counter() - started}


def relative_reconstruction(actual, reference):
    difference = (actual - reference).flatten(-2).norm(dim=-1)
    denominator = reference.flatten(-2).norm(dim=-1)
    return float((difference / denominator).max())


@torch.no_grad()
def evaluate(model, heldout, independent_base, oracle_nll):
    nll = nll_per_coordinate(model, heldout)
    assert torch.isfinite(nll).all()
    difference = nll - oracle_nll
    forward, logdet = model(independent_base)
    backward, inverse_logdet = model.inverse(forward)
    preimage, first_logdet = model.inverse(heldout)
    recomposed, second_logdet = model(preimage)
    return nll, {
        "nll_nats_per_coordinate": float(nll.mean()),
        "oracle_gap_nats_per_coordinate": float(difference.mean()),
        "oracle_gap_paired_sequence_se": float(difference.std() / math.sqrt(difference.numel())),
        "forward_inverse_max_relative": relative_reconstruction(backward, independent_base),
        "independent_inverse_forward_max_relative": relative_reconstruction(recomposed, heldout),
        "logdet_closure_max_absolute": max(float((logdet + inverse_logdet).abs().max()),
                                           float((first_logdet + second_logdet).abs().max())),
    }


def run_one(seed):
    random = torch.Generator(device="cpu").manual_seed(seed)
    oracle = NoncompactQuadrantRoute(
        **geometry(), phase=CONFIG["teacher_phase"], angular_gain=CONFIG["teacher_angular_gain"],
        payload_gain=CONFIG["teacher_payload_gain"],
    ).double()
    train = observations(oracle, CONFIG["train_examples"], CONFIG["train_tokens"], random)
    tests = {}
    for name in ("matched", "transfer"):
        tokens = CONFIG["train_tokens"] if name == "matched" else CONFIG["transfer_tokens"]
        heldout = observations(oracle, CONFIG["eval_examples"], tokens, random)
        independent_base = sample_base(CONFIG["eval_examples"], tokens, random)
        tests[name] = (heldout, independent_base, nll_per_coordinate(oracle, heldout))
    batches = torch.randint(
        len(train), (CONFIG["steps"], CONFIG["batch_size"]), generator=random
    )
    models = {"base": Identity(), "oracle": oracle}
    fit_details = {"base": {"trainable_parameters": 0}, "oracle": {"trainable_parameters": 0}}
    for name in ARMS:
        models[name], fit_details[name] = fit(name, train, batches)
    reports = {}
    scores = {"matched": {}, "transfer": {}}
    for name, model in models.items():
        if name == "base":
            a, b, phase = 0.0, 0.0, None
        else:
            with torch.no_grad():
                a, b = (float(item) for item in model._gains(train))
            phase = model.phase
        record = {"angular_gain": a, "payload_gain": b, "phase": phase, **fit_details[name]}
        for size, data in tests.items():
            scores[size][name], record[size] = evaluate(model, *data)
        reports[name] = record
    comparisons = {}
    for size, values in scores.items():
        phase_gap = values["phase_1"] - values["phase_0"]
        comparisons[size] = {
            "phase_1_minus_phase_0_nats_per_coordinate": float(phase_gap.mean()),
            "phase_gap_paired_sequence_se": float(phase_gap.std() / math.sqrt(phase_gap.numel())),
        }
    selected = min(("phase_0", "phase_1"), key=lambda name: reports[name]["matched"]["nll_nats_per_coordinate"])
    return {"seed": seed, "selected_phase_at_train_length": selected, "comparisons": comparisons, "arms": reports}


def summarize(records):
    summary = {}
    for arm in records[0]["arms"]:
        entries = [r["arms"][arm] for r in records]
        result = {}
        for key in ("angular_gain", "payload_gain"):
            values = [row[key] for row in entries]
            result[key] = {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values)}
        for size in ("matched", "transfer"):
            result[size] = {}
            for key in ("nll_nats_per_coordinate", "oracle_gap_nats_per_coordinate"):
                values = [row[size][key] for row in entries]
                result[size][key] = {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values)}
            for key in ("forward_inverse_max_relative", "independent_inverse_forward_max_relative",
                        "logdet_closure_max_absolute"):
                result[size][key] = max(row[size][key] for row in entries)
        summary[arm] = result
    phase_gap = {}
    for size in ("matched", "transfer"):
        gaps = [r["comparisons"][size]["phase_1_minus_phase_0_nats_per_coordinate"] for r in records]
        phase_gap[size] = {"mean": statistics.mean(gaps), "sample_sd": statistics.stdev(gaps)}
    return {"arms": summary, "phase_gap_nats_per_coordinate": phase_gap,
            "selected_phases": [r["selected_phase_at_train_length"] for r in records]}


def main():
    torch.set_num_threads(CONFIG["threads"])
    records = []
    for seed in CONFIG["seeds"]:
        row = run_one(seed)
        records.append(row)
        print(seed, row["selected_phase_at_train_length"], row["comparisons"], flush=True)
    payload = {
        "config": CONFIG,
        "device": "cpu",
        "dtype": "torch.float64",
        "torch": str(torch.__version__),
        "scope": "Known-base unpaired likelihood. Model selection between equal-sized fits uses held-out train length. No teacher maps, targets or labels enter optimization.",
        "records": records,
        "summary": summarize(records),
    }
    OUTPUT.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
