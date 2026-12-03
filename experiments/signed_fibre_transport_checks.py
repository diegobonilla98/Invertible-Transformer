import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import linear, silu

from src.candidates.attention_kernel import two_harmonics
from src.candidates.signed_fibre_transport import SignedFibreTransport, hyperbolic_scaling
from src.evaluators.mathematics import directional_check, jacobian


OUTPUT = Path(__file__).parent / "results" / "signed_fibre_transport_checks.json"
CONFIG = {
    "threads": 2,
    "tokens": 12,
    "heads": 2,
    "width": 3,
    "gauge": 0.65,
    "train_windows": 512,
    "development_windows": 512,
    "batch_size": 48,
    "steps": 160,
    "learning_rate": 0.025,
    "teacher_seed": 19821,
    "seeds": [4601, 4627, 4643],
}


def build(gauge, receiver="signed"):
    return SignedFibreTransport(heads=CONFIG["heads"], width=CONFIG["width"], gauge=gauge,
                                positional=True, receiver=receiver)


@torch.no_grad()
def teacher(gauge):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(CONFIG["teacher_seed"])
        model = build(gauge)
        model.project.weight.copy_(0.70 * torch.randn_like(model.project.weight))
        model.project.bias.copy_(0.30 * torch.randn_like(model.project.bias))
        model.output.weight.copy_(0.44 * torch.randn_like(model.output.weight))
        model.output.weight[:, 0] = torch.tensor([0.88, -0.57])
        model.output.bias.copy_(torch.tensor([0.19, 0.22]))
    return model


def dense_reference(model, sequence):
    first, second = sequence.unbind(dim=-1)
    gauge = model.gauge * second.tanh()
    u = ((-gauge).exp() * first.sinh()).asinh()[..., None].tanh()
    descriptor = torch.cat((u, two_harmonics(u)), dim=-1)
    data = model.project(descriptor).unflatten(-1, (3, model.heads, model.width))
    q, k, v = (part.transpose(-2, -3).tanh() for part in data.unbind(dim=-3))
    weights = (1 + 0.5 * q) @ (1 + 0.5 * k).mT
    pooled = (weights / weights.sum(dim=-1, keepdim=True)) @ v
    shift, time = linear(torch.cat((u, silu(pooled.transpose(-2, -3).flatten(-2))), dim=-1),
                         model.output.weight, model.output.bias).tanh().unbind(-1)
    warped = (time.exp() * second.sinh()).asinh()
    moved = warped + shift
    amplitude = model.gauge * moved.tanh() - gauge
    first_moved = (amplitude.exp() * first.sinh()).asinh()
    logdet = time + second.cosh().log() - warped.cosh().log()
    logdet = logdet + amplitude + first.cosh().log() - first_moved.cosh().log()
    return torch.stack((first_moved, moved), dim=-1), logdet.sum(dim=-1)


def normalized_loss(latent, logdet):
    dim = latent.shape[-1] * latent.shape[-2]
    return 0.5 * (latent.square().mean(dim=(-2, -1)) + math.log(2 * math.pi)) - logdet / dim


@torch.no_grad()
def scores(model, source, target, oracle_loss):
    prediction = model(source)[0]
    recovered, logdet = model.inverse(target)
    nll = normalized_loss(recovered, logdet)
    return {
        "forward_rmse": float((prediction - target).square().mean().sqrt()),
        "inverse_rmse": float((recovered - source).square().mean().sqrt()),
        "receiver_mse": float((prediction[..., 0] - target[..., 0]).square().mean()),
        "moving_mse": float((prediction[..., 1] - target[..., 1]).square().mean()),
        "nll": float(nll.mean()),
        "excess_vs_oracle": float((nll - oracle_loss).mean()),
    }


def fit_one(model, source, target, objective, seed):
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["learning_rate"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, CONFIG["steps"], eta_min=0.002)
    generator = torch.Generator().manual_seed(seed)
    for step in range(CONFIG["steps"]):
        subset = torch.randint(len(source), (CONFIG["batch_size"],), generator=generator)
        x, y = source[subset], target[subset]
        optimizer.zero_grad(set_to_none=True)
        predicted_x, logdet = model.inverse(y)
        if objective == "paired":
            predicted_y = model(x)[0]
            loss = (predicted_y - y).square().mean() + 0.3 * (predicted_x - x).square().mean()
        else:
            loss = normalized_loss(predicted_x, logdet).mean()
        loss.backward()
        optimizer.step()
        schedule.step()
    return model


def matrix_audit():
    model = teacher(CONFIG["gauge"]).double()
    generator = torch.Generator().manual_seed(5197)
    state = torch.randn(7, 2, dtype=torch.float64, generator=generator)
    independent = torch.randn(7, 2, dtype=torch.float64, generator=generator)
    with torch.no_grad():
        mapped, logdet = model(state)
        dense_mapped, dense_ld = dense_reference(model, state)
        restored, inverse_ld = model.inverse(mapped)
        decoded, independent_inverse_ld = model.inverse(independent)
        encoded, independent_forward_ld = model(decoded)
        chart_before = model._chart(*state.unbind(-1))
        chart_after = model._chart(*mapped.unbind(-1))
    jf = jacobian(model, state)
    ji = jacobian(model.inverse, mapped)
    jj = jacobian(model.inverse, independent)
    eye = torch.eye(state.numel(), dtype=state.dtype)
    interactions = jf[1::2, ::2].masked_fill(torch.eye(len(state), dtype=torch.bool), 0)
    shifted_state = state.clone()
    shifted_state[-1, 0] += 0.4
    shifted_interactions = jacobian(model, shifted_state)[1::2, ::2].masked_fill(torch.eye(len(state), dtype=torch.bool), 0)
    errors = {
        "forward_inverse": float((restored - state).abs().max()),
        "inverse_forward_independent": float((encoded - independent).abs().max()),
        "conservation_abs": float((chart_before - chart_after).abs().max()),
        "both_logdet_closures": max(float((logdet + inverse_ld).abs()),
                                    float((independent_inverse_ld + independent_forward_ld).abs())),
        "forward_autodiff_logdet": float((torch.linalg.slogdet(jf).logabsdet - logdet).abs()),
        "inverse_independent_autodiff_logdet": float((torch.linalg.slogdet(jj).logabsdet - independent_inverse_ld).abs()),
        "jacobian_product": float((ji @ jf - eye).abs().max()),
        "dense_forward_parity": float((mapped - dense_mapped).abs().max()),
        "dense_logdet_parity": float((dense_ld - logdet).abs()),
    }
    assert max(errors.values()) < 2e-12, errors
    assert float(interactions.abs().max()) > 1e-4
    assert float((interactions - shifted_interactions).abs().max()) > 1e-4
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(77359)
        derivative = {"forward": directional_check(model, state), "inverse": directional_check(model, independent, -1)}
    assert max(max(row.values()) for row in derivative.values()) < 1e-7, derivative
    condition = {}
    with torch.no_grad():
        for tokens in (4, 12, 32, 96):
            x = torch.randn(tokens, 2, dtype=torch.float64, generator=generator)
            for exponent in (-6, 0, 3):
                j = jacobian(model, 10.0**exponent * x)
                values = torch.linalg.svdvals(j)
                condition[f"{tokens}_exp_{exponent}"] = {"min_singular": float(values[-1]), "max_singular": float(values[0])}
        points = torch.randn(4 * len(state), *state.shape, dtype=torch.float64, generator=generator)
        displacement = (model(points)[0] - points).flatten(-2)
        displacement_svd = torch.linalg.svdvals(displacement)
    return {
        "errors": errors,
        "derivatives": derivative,
        "max_distant_token_derivative": float(interactions.abs().max()),
        "max_context_dependence_of_distant_derivative": float((interactions - shifted_interactions).abs().max()),
        "nonzero_displacement_rank": int(torch.linalg.matrix_rank(displacement)),
        "linear_invariant_test_dimension": state.numel(),
        "min_displacement_singular": float(displacement_svd[-1]),
        "condition_sweep": condition,
    }


@torch.no_grad()
def precision_audit():
    rows = {}
    generator = torch.Generator().manual_seed(98217)
    for dtype in (torch.float64, torch.float32, torch.bfloat16):
        model = teacher(CONFIG["gauge"]).to(dtype)
        cases = {}
        for extent in (1e-5, 1, 16, 1e3, 1e6):
            x = (extent * torch.randn(16, 16, 2, generator=generator, dtype=torch.float64)).to(dtype)
            y = (extent * torch.randn(16, 16, 2, generator=generator, dtype=torch.float64)).to(dtype)
            output, f_ld = model(x)
            restored, if_ld = model.inverse(output)
            latent, i_ld = model.inverse(y)
            independent, fi_ld = model(latent)
            cases[str(extent)] = {
                "scaled_forward_inverse": float(((restored - x).abs() / (1 + x.abs())).max()),
                "scaled_inverse_forward": float(((independent - y).abs() / (1 + y.abs())).max()),
                "logdet_closure": max(float((f_ld + if_ld).abs().max()), float((i_ld + fi_ld).abs().max())),
            }
        rows[str(dtype)] = cases
    x = torch.tensor([-1e6, -17.0, -16.0, -1e-8, 0.0, 1e-8, 16, 17, 1e6], dtype=torch.float64)
    h, a = hyperbolic_scaling(x, 0.75 * torch.ones_like(x))
    hh, b = hyperbolic_scaling(h, -1.65 * torch.ones_like(x))
    d, ld = hyperbolic_scaling(x, -0.90 * torch.ones_like(x))
    errors = {"group_law": float((hh - d).abs().max()), "scalar_logdet_chain": float((a + b - ld).abs().max())}
    assert max(errors.values()) < 2e-9, errors
    return {"by_precision": rows, "scalar_errors": errors}


@torch.no_grad()
def paired_lower_bounds(source, target, opposite):
    first = (source[..., 0] - target[..., 0]).square().mean()
    second = 0.25 * (target[..., 1] - opposite[..., 1]).square().mean()
    return {"fixed_receiver_mse_lower_bound": float(first), "energy_receiver_moving_mse_lower_bound": float(second)}


def run():
    torch.set_num_threads(CONFIG["threads"])
    numeric = matrix_audit()
    precision = precision_audit()
    paradigms = {"curved_teacher": CONFIG["gauge"], "raw_teacher": 0.0}
    controls = {
        "signed_curved": (CONFIG["gauge"], "signed"),
        "signed_raw": (0.0, "signed"),
        "energy_curved": (CONFIG["gauge"], "energy"),
        "no_direct_curved": (CONFIG["gauge"], "no_direct"),
    }
    rows = []
    for task, gauge in paradigms.items():
        original = teacher(gauge)
        for seed in CONFIG["seeds"]:
            generator = torch.Generator().manual_seed(seed)
            training = torch.randn(CONFIG["train_windows"], CONFIG["tokens"], 2, generator=generator)
            development = torch.randn(CONFIG["development_windows"], CONFIG["tokens"], 2, generator=generator)
            with torch.no_grad():
                train_target = original(training)[0]
                dev_target, teacher_logdet = original(development)
                oracle = normalized_loss(development, -teacher_logdet)
                contrast = development.clone()
                contrast[..., 0] *= -1
                opposite = original(contrast)[0]
                bounds = paired_lower_bounds(development, dev_target, opposite)
            for objective in ("paired", "density"):
                for label, (hypothesis, receiver) in controls.items():
                    with torch.random.fork_rng(devices=[]):
                        torch.manual_seed(seed + 810)
                        model = build(hypothesis, receiver)
                    model = fit_one(model, training, train_target, objective, seed + 123040)
                    measured = scores(model, development, dev_target, oracle)
                    if label == "signed_raw":
                        assert abs(measured["receiver_mse"] - bounds["fixed_receiver_mse_lower_bound"]) < 1e-8
                    if label == "energy_curved":
                        with torch.no_grad():
                            opposite_mse = (model(contrast)[0][..., 1] - opposite[..., 1]).square().mean()
                        measured["antithetic_moving_mse"] = 0.5 * (measured["moving_mse"] + float(opposite_mse))
                        assert measured["antithetic_moving_mse"] >= bounds["energy_receiver_moving_mse_lower_bound"] - 1e-8
                    rows.append({"task": task, "objective": objective, "model": label, "seed": seed,
                                 "stored_parameters": sum(p.numel() for p in model.parameters()),
                                 "effective_parameters": sum(p.numel() for p in model.parameters()) - 2 * (receiver == "no_direct"),
                                 "oracle_nll": float(oracle.mean()), **bounds, **measured})
                    print(task, objective, label, seed, round(measured["nll"], 6), round(measured["forward_rmse"], 6), flush=True)
    aggregated = {}
    metrics = ("nll", "excess_vs_oracle", "forward_rmse", "inverse_rmse")
    for row in rows:
        key = "/".join(row[field] for field in ("task", "objective", "model"))
        cell = aggregated.setdefault(key, {field: [] for field in metrics})
        for field in metrics:
            cell[field].append(row[field])
    summary = {key: {field: {"mean": float(np.mean(values)), "seed_sd": float(np.std(values, ddof=1))}
                     for field, values in cell.items()} for key, cell in aggregated.items()}
    result = {"config": CONFIG, "numeric_audit": numeric, "precision_audit": precision, "runs": rows, "summary": summary}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    run()
