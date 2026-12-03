import hashlib
import json
import math
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from research.independent_audit.speech.data import load_windows
from research.independent_audit.speech.models import ARMS, MIXER_SEED, SpeechFlow, standardized_nll


DIRECTORY = Path(__file__).parent
ROOT = DIRECTORY.resolve().parents[2]
WEIGHTS = DIRECTORY / "weights"
SEAL = DIRECTORY / "train_seal.json"
SCORES = DIRECTORY / "scores.npz"
RESULTS = DIRECTORY / "results.json"
PARTIAL = DIRECTORY / "training_log.jsonl"
SEEDS = (317, 719)
BUDGETS = ("updates", "wall")
BATCH = 32
UPDATES = 200
SECONDS = 8.
DRAW_OFFSET = 950027
LATENT_SEED = 73901
SOURCE = (DIRECTORY / "protocol.md", DIRECTORY / "data.py", DIRECTORY / "models.py", DIRECTORY / "run.py",
          ROOT / "src/candidates/isolated_pair.py", ROOT / "src/candidates/stable_slot_transport.py")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def save_state(path, value):
    pending = path.with_suffix(".pending")
    torch.save(value, pending)
    pending.replace(path)


def read_state(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def state_digest(model):
    hasher = hashlib.sha256()
    for name, value in model.state_dict().items():
        hasher.update(name.encode())
        hasher.update(value.contiguous().numpy().tobytes())
    return hasher.hexdigest()


def configured_fit():
    return {"seeds": SEEDS, "budgets": BUDGETS, "batch": BATCH, "updates": UPDATES, "wall_seconds": SECONDS,
            "draw_seed_offset": DRAW_OFFSET, "mixing_seed": MIXER_SEED, "learning_rate": .003,
            "optimizer": "Adam defaults, no clipping or weight decay", "torch": str(torch.__version__),
            "cpu": platform.processor(), "cpu_threads": 1, "training_dtype": "float32", "scoring_dtype": "float64",
            "code_sha256": {p.resolve().relative_to(ROOT).as_posix(): digest(p) for p in SOURCE},
            "shell": "one trained diagonal affine at the latent end, shared by all token positions",
            "ordering": "seed, budget, arm; reverse arm order for second seed; independent matching draw sequence per seed",
            "initialization": "PyTorch default linear initializers under the run seed, native isolated base gain 0.1, identity shell",
            "normalization": "FP64 population mean/std across train utterances and frames, feature-specific floor 0.01"}


def checkpoint_name(budget, arm, seed):
    return f"{budget}_{arm}_{seed}.pt"


def expected_checkpoints():
    return {checkpoint_name(budget, arm, seed) for seed in SEEDS for arm in ARMS for budget in BUDGETS}


def fit_one(train, budget, arm, seed):
    torch.manual_seed(seed)
    model = SpeechFlow(arm).float()
    initial = state_digest(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=.003)
    rng = torch.Generator().manual_seed(seed + DRAW_OFFSET)
    with torch.no_grad():
        model(train[:BATCH])
    start = time.perf_counter()
    updates = 0
    last_start = 0.
    while True:
        elapsed = time.perf_counter() - start
        if (budget == "wall" and elapsed >= SECONDS) or (budget == "updates" and updates >= UPDATES):
            break
        last_start = elapsed
        indices = torch.randint(len(train), (BATCH,), generator=rng)
        loss = standardized_nll(model, train[indices]).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        updates += 1
    duration = time.perf_counter() - start
    assert updates and torch.isfinite(loss) and all(t.isfinite().all() for t in model.state_dict().values())
    name = checkpoint_name(budget, arm, seed)
    save_state(WEIGHTS / name, model.state_dict())
    return {"arm": arm, "seed": seed, "budget": budget, "updates": updates, "seconds": duration, "last_update_start": last_start,
            "overrun_seconds": max(0., duration - SECONDS) if budget == "wall" else None,
            "weights_file": name, "weights_sha256": digest(WEIGHTS / name), "initial_state_sha256": initial,
            "parameters": sum(v.numel() for v in model.parameters()), "structurally_inactive_route_weights": 12 if arm == "bypass" else 0,
            "final_minibatch_standardized_nll": float(loss.detach())}


def fit_and_seal():
    config = configured_fit()
    config_id = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    raw, _, meta = load_windows("train")
    train64 = raw.double()
    mean = train64.mean((0, 1))
    scale = train64.std((0, 1), correction=0).clamp_min(.01)
    train = ((train64 - mean) / scale).float()
    WEIGHTS.mkdir(exist_ok=True)
    calibration = WEIGHTS / "calibration.pt"
    if calibration.exists():
        previous = read_state(calibration)
        assert torch.equal(previous["mean"], mean) and torch.equal(previous["scale"], scale)
    else:
        save_state(calibration, {"mean": mean, "scale": scale})
    raw_hash = hashlib.sha256(raw.numpy().tobytes()).hexdigest()
    rows = [json.loads(line) for line in PARTIAL.read_text().splitlines()] if PARTIAL.exists() else []
    completed = {row["weights_file"] for row in rows}
    assert len(rows) == len(completed) and completed <= expected_checkpoints()
    assert all(row["config_id"] == config_id and row["training_tensor_sha256"] == raw_hash
               and row["weights_sha256"] == digest(WEIGHTS / row["weights_file"]) for row in rows)
    for index, seed in enumerate(SEEDS):
        order = ARMS if index == 0 else ARMS[::-1]
        for budget in BUDGETS:
            for arm in order:
                if checkpoint_name(budget, arm, seed) not in completed:
                    row = fit_one(train, budget, arm, seed) | {"config_id": config_id, "training_tensor_sha256": raw_hash}
                    with PARTIAL.open("a", encoding="utf-8") as file:
                        file.write(json.dumps(row, allow_nan=False) + "\n")
                    rows.append(row)
                    print("fit", seed, budget, arm, row["updates"], round(row["seconds"], 3), flush=True)
    assert configured_fit() == config and {r["weights_file"] for r in rows} == expected_checkpoints()
    seal = {"sealed_utc": datetime.now(timezone.utc).isoformat(), "all_weights_before_test_parse": True,
            "config": config, "config_id": config_id, "training_source": meta, "training_tensor_sha256": raw_hash,
            "calibration_file": calibration.name, "calibration_sha256": digest(calibration), "fits": rows}
    write_json(SEAL, seal)
    print("sealed", digest(SEAL), flush=True)


def verify_seal():
    seal = json.loads(SEAL.read_text())
    assert seal["all_weights_before_test_parse"] and len(seal["fits"]) == 12
    assert {row["weights_file"] for row in seal["fits"]} == expected_checkpoints()
    assert configured_fit()["code_sha256"] == seal["config"]["code_sha256"]
    assert all(digest(WEIGHTS / row["weights_file"]) == row["weights_sha256"] for row in seal["fits"])
    assert digest(WEIGHTS / seal["calibration_file"]) == seal["calibration_sha256"]
    return seal


def describe(array, labels):
    return {"mean": float(array.mean()), "per_digit": {str(i): float(array[labels == i].mean()) for i in range(10)}}


def score_model(model, standard, raw_jacobian, bypass=False):
    values = [standardized_nll(model, batch, bypass_rotation=bypass) + raw_jacobian for batch in standard.split(128)]
    return torch.cat(values).numpy()


def observed_routes(model, standard):
    count = sum(model.route_counts(batch) for batch in standard.split(128)).numpy()
    windows, tokens = standard.shape[:2]
    return [{"positive_edges": int(r[0]), "possible_edges": windows * tokens ** 2,
             "fraction_active_edges": float(r[0] / (windows * tokens ** 2)), "exact_quarter_turn_edges": int(r[1]),
             "sum_fraction_quarter_turn": float(r[2]), "receiver_fraction_with_partner": float(r[3] / (windows * tokens)),
             "utterances_with_edge": int(r[4])} for r in count]


def check_directions(model, standard, scale):
    observed = standard[torch.linspace(0, len(standard) - 1, 24).long()]
    independent = torch.randn(observed.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(LATENT_SEED))
    latent, a = model(observed)
    restored, b = model(latent, inverse=True)
    generated, c = model(independent, inverse=True)
    returned, d = model(generated)
    errors = {"physical_max": float(((restored - observed) * scale).abs().max()), "latent_max": float((returned - independent).abs().max()),
              "from_data_logdet": float((a + b).abs().max()), "from_latent_logdet": float((c + d).abs().max())}
    assert max(errors.values()) < 1e-8
    return errors


@torch.no_grad()
def evaluate_sealed():
    seal = verify_seal()
    calibration = read_state(WEIGHTS / seal["calibration_file"])
    raw, labels, meta = load_windows("test")
    labels = labels.numpy()
    standard = (raw.double() - calibration["mean"]) / calibration["scale"]
    raw_jacobian = calibration["scale"].log().mean()
    diagonal = .5 * (math.log(2 * math.pi) + standard.square().mean((1, 2))) + raw_jacobian
    scores = {"digit": labels, "eligible_row": np.arange(len(raw)), "diagonal": diagonal.numpy()}
    fits = {}
    for row in seal["fits"]:
        arm, seed, budget = row["arm"], row["seed"], row["budget"]
        model = SpeechFlow(arm).double().eval()
        model.load_state_dict(read_state(WEIGHTS / row["weights_file"]))
        name = f"{budget}__{arm}__{seed}"
        values = score_model(model, standard, raw_jacobian)
        scores[name] = values
        fits[name] = describe(values, labels) | {"closures": check_directions(model, standard, calibration["scale"])}
        if arm == "isolated":
            bypass = score_model(model, standard, raw_jacobian, bypass=True)
            scores[name + "__fixed_bypass"] = bypass
            fits[name] |= {"fixed_bypass_minus_full": describe(bypass - values, labels), "route_counts": observed_routes(model, standard)}
    contrasts = {}
    for budget in BUDGETS:
        for seed in SEEDS:
            full = scores[f"{budget}__isolated__{seed}"]
            contrasts[f"{budget}__{seed}"] = {f"isolated_minus_{arm}": describe(full - scores[f"{budget}__{arm}__{seed}"], labels)
                                             for arm in ("bypass", "coupling")}
    assert all(np.isfinite(v).all() for v in scores.values())
    pending = SCORES.with_suffix(".pending")
    with pending.open("wb") as file:
        np.savez_compressed(file, **scores)
    pending.replace(SCORES)
    result = {"seal_sha256": digest(SEAL), "scores_sha256": digest(SCORES), "test_source": meta,
              "units": "nats per retained raw MFCC coefficient", "diagonal": describe(scores["diagonal"], labels),
              "fits": fits, "paired_contrasts": contrasts,
              "primary_pass": all(row["isolated_minus_coupling"]["mean"] < 0 for row in contrasts.values())}
    write_json(RESULTS, result)
    print("scored", len(raw), "primary", result["primary_pass"], flush=True)


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not SEAL.exists():
        fit_and_seal()
    if not RESULTS.exists():
        evaluate_sealed()
    else:
        verify_seal()
        result = json.loads(RESULTS.read_text())
        assert result["seal_sha256"] == digest(SEAL) and result["scores_sha256"] == digest(SCORES)
        print("verified", digest(SEAL))


if __name__ == "__main__":
    main()
