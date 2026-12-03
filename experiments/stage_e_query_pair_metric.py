import copy
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from experiments.captured_flow_update import CapturedFlowUpdate, apply_training_update
from experiments.stage_e_pair_metric_density import reverse_within_pairs, score
from src.candidates.contextual_pair_metric import ContextualPairMetricCycle
from src.candidates.overlap_cycle_phase import _bounded_coordinates
from src.candidates.pair_metric_cycle_phase import FixedPairMetricCyclePhase, PairMetricCyclePhase
from src.evaluators.query_metric_cycle_teacher import QueryMetricCycleTeacher


OUTPUT = Path(__file__).parent / "results" / "stage_e_query_pair_metric_v1"
CONFIG = {"seeds": [5563, 5581, 5591], "training_length": 32, "test_lengths": [32, 128, 512],
          "train_examples": 8192, "held_examples": 1536, "batch": 96, "updates": 1200, "wall_time": 8.0,
          "lr": 0.006, "teacher_seed": 7713, "held_seed": 24107, "bootstrap_seed": 23911}
MODELS = ("joint", "pooled", "exchange", "local", "native")
BUDGETS = ("updates", "wall_time")
DEVICE = "cuda"
ACTIVE_SEED = None


class QueryMetricEncoder(nn.Module):
    contextual_layer = ContextualPairMetricCycle

    def __init__(self, mode):
        super().__init__()
        settings = {"width": 10, "limit": 0.98, "floor": 0.15, "damping": 0.07,
                    "positional": True, "context": "local"}
        self.second = FixedPairMetricCyclePhase(**settings)
        if mode == "native":
            self.first = PairMetricCyclePhase(**settings)
        else:
            self.first = self.contextual_layer(metric_width=12, metric_limit=3.5, metric_context=mode, **settings)

    def forward(self, state):
        reflected, first_ld = self.first.inverse(reverse_within_pairs(state))
        out, last_ld = self.second.inverse(reverse_within_pairs(reflected))
        return out, first_ld + last_ld

    def inverse(self, latent):
        out, last_ld = self.second(latent)
        reflected, first_ld = self.first(reverse_within_pairs(out))
        return reverse_within_pairs(reflected), first_ld + last_ld

    def relative_metric(self, state):
        pairs = reverse_within_pairs(state).unflatten(-2, (-1, 2))
        _, weight, mass = self.first._weight_state(pairs)
        energy = _bounded_coordinates(pairs, 1.0).square().sum(dim=-1)
        weight, _ = self.first._allocation_weights(energy, weight, mass)
        return (0.5 * (weight - weight.roll(1, dims=-1))).tanh()


@torch.no_grad()
def held_data(teacher, archived, held_seed=CONFIG["held_seed"]):
    held, metadata, controls = {}, {}, {}
    for length in CONFIG["test_lengths"]:
        generator = torch.Generator().manual_seed(held_seed + 31 * length)
        data = teacher.sample(CONFIG["held_examples"], length, generator=generator).float()
        gold = teacher.log_density(data.double())
        independent = teacher.sample_base(24, length, generator=generator, dtype=torch.float32)
        radius = data.double().norm(dim=-1)
        _, _, _, kappa = teacher.conditioners(radius)
        slot = data.shape[-2] // 4
        alternative = torch.cat((data[:, slot:2 * slot], data[:, :slot], data[:, 2 * slot:]), dim=-2)
        swapped_radii = teacher.swap_donor_radii(radius)
        assert torch.equal(alternative.double().norm(dim=-1), swapped_radii)
        _, _, _, new_kappa = teacher.conditioners(swapped_radii)
        mask = teacher.observable_context(radius)["receiver_mask"]
        interior = mask & mask.roll(1, dims=-1)
        held[length] = (data.to(DEVICE), gold, independent.to(DEVICE))
        metadata[length] = (kappa.to(DEVICE), new_kappa.to(DEVICE), alternative.to(DEVICE), interior.to(DEVICE))
        if archived is None:
            local = teacher.metric_control_log_density(data.double(), "local")
            exchange = teacher.metric_control_log_density(data.double(), "symmetric_pool")
            bound = teacher.swap_information_floor(radius)
            controls[length] = {
                "local_teacher_excess": float((gold - local).mean()) / (2 * length),
                "symmetric_teacher_excess": float((gold - exchange).mean()) / (2 * length),
                "swap_refit_lower": float(bound["swap_refit_kl_lower"].mean()) / (2 * length),
                "interior_teacher_swap_rms": float((kappa[:, interior] - new_kappa[:, interior]).square().mean().sqrt()),
                "full_interior_count": int(interior.sum()), "certificate_interior_count": bound["interior_rows"]}
    return held, metadata, controls


@torch.no_grad()
def score_metric(model, held, metadata):
    output = {}
    for length, (truth, new_truth, swapped, mask) in metadata.items():
        data = held[length][0]
        old = torch.cat([model.relative_metric(batch) for batch in data.split(96)])[:, mask].double()
        new = torch.cat([model.relative_metric(batch) for batch in swapped.split(96)])[:, mask].double()
        target = truth[:, mask]
        true_response = new_truth[:, mask] - target
        response = new - old
        output[length] = {
            "receiver_kappa_rmse": float((old - target).square().mean().sqrt()),
            "swap_kappa_rmse": float((response - true_response).square().mean().sqrt()),
            "swap_kappa_prediction_rms": float(response.square().mean().sqrt()),
            "swap_kappa_truth_rms": float(true_response.square().mean().sqrt()),
        }
    return output


def audit(teacher, training, encoder=QueryMetricEncoder):
    torch.manual_seed(17743)
    eager = encoder("joint").to(DEVICE)
    replay = copy.deepcopy(eager)
    optimizer = torch.optim.AdamW(eager.parameters(), lr=CONFIG["lr"], weight_decay=0, capturable=True)
    batch = CONFIG["batch"]
    dim = 2 * CONFIG["training_length"]
    update = CapturedFlowUpdate(replay, training[:batch], CONFIG["lr"], 0.0, dim, teacher.base_log_density)
    errors = []
    for samples in training[:3 * batch].split(batch):
        optimizer.zero_grad(set_to_none=True)
        expected = apply_training_update(eager, optimizer, samples, dim, teacher.base_log_density)
        actual = update(samples)
        errors.append(float((expected - actual).abs()))
    with torch.no_grad():
        actual, ad = replay(training[:16])
        expected, ed = eager(training[:16])
    return {"loss_max": max(errors), "state_max": float((actual - expected).abs().max()),
            "logdet_max": float((ad - ed).abs().max())}


def fit(mode, budget, seed, teacher, training, held, metadata, encoder=QueryMetricEncoder, output=OUTPUT):
    torch.manual_seed(seed)
    model = encoder(mode).to(DEVICE)
    batch = CONFIG["batch"]
    updater = CapturedFlowUpdate(model, training[:batch], CONFIG["lr"], 0.0, 2 * CONFIG["training_length"],
                                 density=teacher.base_log_density)
    random = torch.Generator(device=DEVICE).manual_seed(seed + 16459)
    count, elapsed = 0, 0.0
    start = time.perf_counter()
    while (count < CONFIG["updates"] if budget == "updates" else elapsed < CONFIG["wall_time"]):
        steps = min(8, CONFIG["updates"] - count) if budget == "updates" else 8
        indices = torch.randint(len(training), (steps, batch), device=DEVICE, generator=random)
        for inputs in training[indices].unbind(0):
            updater(inputs)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        count += steps
    setup, loss = updater.setup_seconds, float(updater.loss)
    del updater
    evaluations = score(model, teacher, held)
    for length, receipt in score_metric(model, held, metadata).items():
        evaluations[length].update(receipt)
    checkpoint = f"{budget}_{mode}_{seed}.pt"
    torch.save(model.state_dict(), output / checkpoint)
    return {"mode": mode, "budget": budget, "seed": seed, "updates": count, "setup_seconds": setup,
            "training_seconds": elapsed, "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "training_loss": loss, "held": evaluations, "local_checkpoint": checkpoint}


def summarize(runs, models=MODELS):
    random = np.random.default_rng(CONFIG["bootstrap_seed"])
    size = CONFIG["held_examples"]
    bootstrap = random.integers(size, size=(1600, size))
    result = {}
    for budget in BUDGETS:
        rows = [row for row in runs if row["budget"] == budget]
        result[budget] = {}
        for length in CONFIG["test_lengths"]:
            key = str(length)
            arms = {name: sorted((row for row in rows if row["mode"] == name), key=lambda row: row["seed"])
                    for name in models}
            values = {name: np.asarray([row["held"][key]["excess_per_sample"] for row in group])
                      for name, group in arms.items()}
            layout = {}
            for name, trained in values.items():
                difference = (trained - values["joint"]).mean(axis=0)
                draws = difference[bootstrap].mean(axis=-1)
                fields = ("receiver_kappa_rmse", "swap_kappa_rmse", "swap_kappa_prediction_rms", "swap_kappa_truth_rms")
                metrics = {field: float(np.mean([row["held"][key][field] for row in arms[name]])) for field in fields}
                layout[name] = {"excess_nats_per_coord": float(trained.mean()),
                                "seed_sd": float(trained.mean(axis=-1).std(ddof=1)),
                                "minus_joint": float(difference.mean()),
                                "paired_held_95": np.quantile(draws, (0.025, 0.975)).tolist(),
                                "mean_updates": float(np.mean([row["updates"] for row in arms[name]])), **metrics}
            result[budget][key] = layout
    return result


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main(encoder=QueryMetricEncoder, output=OUTPUT, models=MODELS, active_seed=None, held_seed=CONFIG["held_seed"]):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    output.mkdir(parents=True, exist_ok=True)
    config = CONFIG | {"models": list(models), "budgets": list(BUDGETS), "held_seed": held_seed,
                       "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__)}
    settings = output / "config.json"
    if settings.exists():
        assert json.loads(settings.read_text(encoding="utf-8")) == config
    else:
        write(settings, config)
    teacher = QueryMetricCycleTeacher(CONFIG["teacher_seed"])
    controls_path = output / "controls.json"
    held, metadata, controls = held_data(teacher, controls_path if controls_path.exists() else None, held_seed)
    if controls:
        write(controls_path, controls)
    path = output / "runs.jsonl"
    runs = [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    seen = {(row["seed"], row["budget"], row["mode"]) for row in runs}
    selected_seed = ACTIVE_SEED if active_seed is None else active_seed
    for seed in CONFIG["seeds"] if selected_seed is None else [selected_seed]:
        generator = torch.Generator().manual_seed(seed + 1277)
        training = teacher.sample(CONFIG["train_examples"], CONFIG["training_length"], generator=generator,
                                  dtype=torch.float32).to(DEVICE)
        audit_path = output / "capture_audit.json"
        if not audit_path.exists():
            replay = audit(teacher, training, encoder)
            assert max(replay.values()) < 2e-5
            write(audit_path, replay)
        shift = seed % len(models)
        for budget in BUDGETS:
            for mode in models[shift:] + models[:shift]:
                if (seed, budget, mode) in seen:
                    continue
                row = fit(mode, budget, seed, teacher, training, held, metadata, encoder, output)
                with path.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(row, allow_nan=False) + "\n")
                runs.append(json.loads(json.dumps(row)))
                held_row = row["held"][512]
                print(seed, budget, mode, row["updates"], held_row["excess_nats_per_coord"],
                      held_row["receiver_kappa_rmse"], flush=True)
                gc.collect()
                torch.cuda.empty_cache()
    if len(runs) == len(CONFIG["seeds"]) * len(BUDGETS) * len(models):
        write(output / "summary.json", summarize(runs, models))


if __name__ == "__main__":
    main()
