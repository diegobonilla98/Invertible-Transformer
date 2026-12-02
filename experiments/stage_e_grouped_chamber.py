import json
import math
import statistics
import time
from pathlib import Path

import torch
from torch.nn.functional import normalize

from src.candidates.grouped_chamber import GroupedChamberTransport
from src.evaluators.grouped_chamber_teacher import IndependentChamberTeacher, gaussian_log_density, sample_base


OUTPUT = Path(__file__).parent / "results" / "stage_e_grouped_chamber_v1"
CONFIG = {
    "models": ["known_attention", "known_pooled", "static_attention", "gradient", "random_search", "moment_search"],
    "tasks": ["map", "density"],
    "seeds": [137, 211, 353],
    "features": 4, "tokens": 16, "transfer_tokens": 64, "group_size": 4,
    "inner": 16.0, "outer": 36.0, "scale": 0.9, "teacher_angle": 1.35,
    "teacher_local": 0.34, "teacher_global": 0.95,
    "initial_angle": 1.25, "local_limit": 0.55, "context_limit": 1.1, "heads": 2, "width": 12,
    "train_examples": 3072, "heldout_examples": 512, "transfer_examples": 256, "intervention_examples": 128,
    "steps": 240, "batch_size": 96, "learning_rate": 0.007, "logdet_weight": 0.15,
    "selection_examples": 512, "initial_probes": 96, "refinement_starts": 3, "refinement_probes": 8,
    "refinement_radii": [0.25, 0.12, 0.055, 0.025],
}


def canonical(directions):
    directions = normalize(directions, dim=-1)
    return torch.where(directions[..., :1] < 0, -directions, directions)


@torch.no_grad()
def set_probe(model, key):
    key = canonical(key.to(model.probe))
    stereographic = key[1:] / (1 + key[0])
    model.probe.copy_(stereographic.clamp(-0.99999, 0.99999).atanh())


def model_direction(model):
    tail = model.probe.tanh()
    square = tail.square().sum()
    return torch.cat(((1 - square).reshape(1), 2 * tail)) / (1 + square)


@torch.no_grad()
def projection_error(model, truth):
    cosine = (model_direction(model).double() @ truth).abs().clamp(0, 1)
    return float(cosine.acos() * (180 / math.pi))


def build_model(name, truth, attention_kind="positive"):
    model = GroupedChamberTransport(
        CONFIG["features"], group_size=CONFIG["group_size"], inner=CONFIG["inner"], outer=CONFIG["outer"],
        width=CONFIG["width"], heads=CONFIG["heads"], learned_projection=True,
        matching="static" if name == "static_attention" else "sign",
        context="pooled" if name == "known_pooled" else "attention", initial_angle=CONFIG["initial_angle"],
        context_limit=CONFIG["context_limit"], local_limit=CONFIG["local_limit"], attention_kind=attention_kind,
    )
    if name.startswith("known_") or name == "static_attention":
        set_probe(model, truth)
        model.probe.requires_grad_(False)
    return model


@torch.no_grad()
def calibration(model, train, name, seed):
    if not name.endswith("_search"):
        return {"probes": 0, "selection_seconds": 0.0}
    started = time.perf_counter()
    examples = train[:CONFIG["selection_examples"]]
    random = torch.Generator().manual_seed(seed + 272183)
    directions = canonical(torch.randn(CONFIG["initial_probes"], CONFIG["features"], generator=random))
    if name.startswith("moment"):
        tokens = examples.flatten(0, 1)
        centered = tokens - tokens.mean(dim=0)
        _, axes = torch.linalg.eigh(centered.mT @ centered / len(centered))
        directions[:len(axes)] = canonical(axes.mT)

    def score(candidates):
        ratings = []
        for key in candidates:
            set_probe(model, key)
            recovered, logdet = model.inverse(examples)
            ratings.append(-(gaussian_log_density(recovered, CONFIG["scale"]) + logdet).mean() / examples[0].numel())
        return torch.stack(ratings)

    ratings = score(directions)
    coarse_minimum = float(ratings.min())
    for radius in CONFIG["refinement_radii"]:
        heads = directions[ratings.topk(CONFIG["refinement_starts"], largest=False).indices]
        spokes = torch.randn(len(heads), CONFIG["refinement_probes"], CONFIG["features"], generator=random)
        tangent = normalize(spokes - (spokes * heads[:, None, :]).sum(-1, keepdim=True) * heads[:, None, :], dim=-1)
        proposed = canonical((math.cos(radius) * heads[:, None, :] + math.sin(radius) * tangent).flatten(0, 1))
        directions = torch.cat((directions, proposed))
        ratings = torch.cat((ratings, score(proposed)))
    set_probe(model, directions[ratings.argmin()])
    return {"probes": len(directions), "selection_seconds": time.perf_counter() - started,
            "coarse_calibration_nll": coarse_minimum, "refined_calibration_nll": float(ratings.min())}


def dataset(teacher, count, tokens, seed):
    x = sample_base(count, tokens, CONFIG["features"], seed, scale=CONFIG["scale"])
    independent = sample_base(count, tokens, CONFIG["features"], seed + 94183, scale=CONFIG["scale"])
    y, ld = teacher(x)
    inv, ild = teacher.inverse(independent)
    density = gaussian_log_density(x, CONFIG["scale"]) - ld
    route = teacher.routing(x)
    return {"inputs": x.float(), "outputs": y.float(), "logdet": ld.float(), "independent": independent.float(),
            "inverse": inv.float(), "inverse_logdet": ild.float(), "density": density.float(), "route": route}


def intervention(teacher, seed):
    count = CONFIG["intervention_examples"]
    tokens = CONFIG["tokens"]
    z = sample_base(count, tokens, CONFIG["features"], seed, scale=0.28)
    labels = (torch.arange(tokens) % 4 < 3).expand(count, -1)
    original = teacher.from_chart(z, labels)
    switched = labels.clone()
    switched[:, 1] = False
    switch_x = teacher.from_chart(z, switched)
    remote = z.clone()
    remote[:, 4:] *= remote.new_tensor([3.5, 0.25, 1.7, 0.15])
    remote_x = teacher.from_chart(remote, labels)
    forwards = [teacher(value)[0][:, 0].float() for value in (original, switch_x, remote_x)]
    assert (teacher.routing(original).partner[:, 0] == 1).all()
    assert (teacher.routing(switch_x).partner[:, 0] == 2).all()
    return tuple(value.float() for value in (original, switch_x, remote_x)), forwards


def relative_max(value, target):
    return float(((value - target).norm(dim=(-2, -1)) / target.norm(dim=(-2, -1)).clamp_min(1e-8)).max())


def relative_mse(prediction, truth, reference=0):
    return float((prediction - truth).square().sum() / (truth - reference).square().sum().clamp_min(1e-12))


@torch.no_grad()
def evaluate(model, data):
    x, y, independent = data["inputs"], data["outputs"], data["independent"]
    prediction, ld = model(x)
    recovered, ild = model.inverse(independent)
    rt_x, rt_ild = model.inverse(prediction)
    rt_y, rt_ld = model(recovered)
    source, source_ld = model.inverse(y)
    expected_route = data["route"]
    partner, active = model.routing(x)
    common = active & expected_route.active & (expected_route.partner == partner)
    tokens = x.shape[-2]
    target_error = data["density"] - (gaussian_log_density(source, CONFIG["scale"]) + source_ld)
    return {
        "forward_relative_mse": relative_mse(prediction, y, x),
        "independent_inverse_relative_mse": relative_mse(recovered, data["inverse"], independent),
        "forward_logdet_rmse_per_token": float((ld - data["logdet"]).square().mean().sqrt()) / tokens,
        "inverse_logdet_rmse_per_token": float((ild - data["inverse_logdet"]).square().mean().sqrt()) / tokens,
        "excess_nats_per_coordinate": float(target_error.mean()) / x[0].numel(),
        "gaussian_excess_nats_per_coordinate": float((data["density"] - gaussian_log_density(y, CONFIG["scale"])).mean()) / x[0].numel(),
        "donor_recall": float(common.sum() / expected_route.active.sum().clamp_min(1)),
        "donor_precision": float(common.sum() / active.sum().clamp_min(1)),
        "target_active_fraction": float(expected_route.active.float().mean()),
        "model_active_fraction": float(active.float().mean()),
        "max_forward_inverse_relative": relative_max(rt_x, x),
        "max_independent_inverse_forward_relative": relative_max(rt_y, independent),
        "max_logdet_closure": max(float((ld + rt_ild).abs().max()), float((ild + rt_ld).abs().max())),
    }


@torch.no_grad()
def evaluate_intervention(model, inputs, truth):
    values = [model(x)[0][:, 0] for x in inputs]
    before, direction = model.routing(inputs[0]), model.routing(inputs[1])
    both_active = before[1][:, 0] & direction[1][:, 0]
    switch = (before[0][:, 0] == 1) & (direction[0][:, 0] == 2) & both_active
    result = {"exact_donor_switch_fraction": float(switch.float().mean())}
    for name, idx in (("donor_switch", 1), ("remote_only", 2)):
        target = truth[idx] - truth[0]
        estimate = values[idx] - values[0]
        result[f"{name}_relative_mse"] = relative_mse(estimate, target)
        result[f"{name}_teacher_rms"] = float(target.square().mean().sqrt())
        result[f"{name}_model_rms"] = float(estimate.square().mean().sqrt())
    return result


def fit(name, task, seed, truth, train, test, longer, do, attention_kind="positive", query_ablation=False):
    torch.manual_seed(seed)
    model = build_model(name, truth, attention_kind)
    proposal = calibration(model, train["outputs"], name, seed)
    starting_angle = projection_error(model, truth)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=CONFIG["learning_rate"])
    random = torch.Generator().manual_seed(seed + 150017)
    delay = (train["outputs"] - train["inputs"]).square().mean().clamp_min(1e-7)
    tokens = CONFIG["tokens"]
    started = time.perf_counter()
    for _ in range(CONFIG["steps"]):
        idx = torch.randint(len(train["inputs"]), (CONFIG["batch_size"],), generator=random)
        if task == "map":
            prediction, ld = model(train["inputs"][idx])
            loss = (prediction - train["outputs"][idx]).square().mean() / delay
            loss = loss + CONFIG["logdet_weight"] * ((ld - train["logdet"][idx]) / tokens).square().mean()
        else:
            latent, ld = model.inverse(train["outputs"][idx])
            loss = -(gaussian_log_density(latent, CONFIG["scale"]) + ld).mean() / (tokens * CONFIG["features"])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 8)
        optimizer.step()
    elapsed = time.perf_counter() - started
    result = {"model": name, "task": task, "seed": seed, "teacher_key": truth.tolist(), "selection": proposal,
            "initial_key_error_degrees": starting_angle, "trained_key_error_degrees": projection_error(model, truth),
            "parameters": sum(p.numel() for p in model.parameters()), "training_seconds": elapsed,
            "test": evaluate(model, test), "longer": evaluate(model, longer),
            "intervention": evaluate_intervention(model, *do)}
    if query_ablation:
        model.context = "pooled"
        result["test_mean_query"] = evaluate(model, test)
        result["longer_mean_query"] = evaluate(model, longer)
        result["intervention_mean_query"] = evaluate_intervention(model, *do)
    return result


def summarize(rows):
    result = {}
    for task in CONFIG["tasks"]:
        result[task] = {}
        for model in CONFIG["models"]:
            items = [row for row in rows if (row["task"], row["model"]) == (task, model)]
            if items:
                result[task][model] = {scope: {key: statistics.mean(item[scope][key] for item in items)
                                                  for key in items[0][scope]}
                                       for scope in ("test", "longer", "intervention")}
                result[task][model]["trained_key_error_degrees"] = statistics.mean(row["trained_key_error_degrees"] for row in items)
                result[task][model]["seeds"] = len(items)
    return result


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    config = {**CONFIG, "device": "cpu", "torch": torch.__version__}
    config_path = OUTPUT / "config.json"
    if config_path.exists():
        assert json.loads(config_path.read_text(encoding="utf-8")) == config
    else:
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    ledger = OUTPUT / "runs.jsonl"
    rows = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()] if ledger.exists() else []
    done = {(row["task"], row["model"], row["seed"]) for row in rows}
    with ledger.open("a", encoding="utf-8", buffering=1) as stream:
        for seed in CONFIG["seeds"]:
            if all((t, m, seed) in done for t in CONFIG["tasks"] for m in CONFIG["models"]):
                continue
            random = torch.Generator().manual_seed(seed + 530911)
            truth = canonical(torch.randn(CONFIG["features"], generator=random, dtype=torch.float64))
            teacher = IndependentChamberTeacher(
                CONFIG["features"], CONFIG["group_size"], CONFIG["inner"], CONFIG["outer"], key=truth,
                base_angle=CONFIG["teacher_angle"], deviation=CONFIG["teacher_local"], global_deviation=CONFIG["teacher_global"],
            )
            train = dataset(teacher, CONFIG["train_examples"], CONFIG["tokens"], seed + 10129)
            heldout = dataset(teacher, CONFIG["heldout_examples"], CONFIG["tokens"], seed + 21219)
            transfer = dataset(teacher, CONFIG["transfer_examples"], CONFIG["transfer_tokens"], seed + 30599)
            do = intervention(teacher, seed + 47281)
            for task in CONFIG["tasks"]:
                for name in CONFIG["models"]:
                    if (task, name, seed) in done:
                        continue
                    row = fit(name, task, seed, truth, train, heldout, transfer, do)
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    rows.append(row)
                    print(seed, task, name, row["trained_key_error_degrees"], row["test"]["forward_relative_mse"],
                          row["test"]["donor_recall"], row["test"]["excess_nats_per_coordinate"], flush=True)
                    (OUTPUT / "summary.json").write_text(json.dumps(summarize(rows), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
