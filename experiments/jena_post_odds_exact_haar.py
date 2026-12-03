import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import betainc, betaincinv

from experiments import stage_e_jena_odds_transformer as temporal
from experiments.jena_wind_dependency_decomposition import load_development, monthly_bootstrap
from src.candidates.energy_odds_tree import EnergyOddsTree
from src.candidates.haar_energy_calibration import CalibratedEnergySpline, HaarConjugate, inverse_packed_haar, packed_haar
from src.evaluators.energy_odds_dilation import fit_dilations
from src.evaluators.energy_tree import arrange_tokens, split_statistics
from src.evaluators.mathematics import jacobian


OUTPUT = Path(__file__).parent / "results" / "jena_post_odds_exact_haar.json"
CONFIG = {"bins": 16, "strata": 4, "uniform_weight": 0.06, "share_cutoff": 0.025,
          "minimum_slope": 0.2, "maximum_slope": 5.0, "bandwidth_multiplier": 0.4,
          "threads": 2, "bootstrap_seed": 24867, "bootstrap_draws": 4000, "eval_batch": 64}


def fit_tables(data, context, symmetric):
    branches = split_statistics(data)
    root = branches[0][1]
    x_tables, y_tables, slope_tables, center_tables, bandwidths = [], [], [], [], []
    share_cutoff = CONFIG["share_cutoff"]
    bins = CONFIG["bins"]
    for level, (log_share, parent, _, reference) in enumerate(branches):
        covariate = np.broadcast_to(root, parent.shape) if context == "root" else parent
        strata = CONFIG["strata"] if context != "pooled" else 1
        cuts = np.quantile(covariate, np.arange(1, strata) / strata)
        codes = np.searchsorted(cuts, covariate)
        centers = np.array([np.median(covariate[codes == k]) for k in range(strata)])
        bandwidth = max(0.10, CONFIG["bandwidth_multiplier"] * np.median(np.diff(centers))) if strata > 1 else 1.0
        low, high = betainc(reference, reference, np.array([share_cutoff, 1 - share_cutoff]))
        probability = (betainc(reference, reference, np.exp(log_share[..., 0])) - low) / (high - low)
        active = (probability > 0) & (probability < 1)
        indexes = np.clip(np.floor(probability * bins).astype(np.int64), 0, bins - 1)
        counts = np.bincount(codes[active] * bins + indexes[active], minlength=strata * bins).reshape(strata, bins)
        counts = counts + 1
        mix = CONFIG["uniform_weight"]
        mass = mix / bins + (1 - mix) * counts / counts.sum(axis=-1, keepdims=True)
        if symmetric:
            mass = 0.5 * (mass + mass[:, ::-1])
        cumulative = np.concatenate((np.zeros((strata, 1)), mass.cumsum(axis=-1)), axis=-1)
        x = betaincinv(reference, reference, low + (high - low) * np.linspace(0, 1, bins + 1))
        y = betaincinv(reference, reference, low + (high - low) * cumulative)
        x[0], x[-1] = share_cutoff, 1 - share_cutoff
        y[:, 0], y[:, -1] = share_cutoff, 1 - share_cutoff
        x_middle, y_middle = x[1:-1], y[:, 1:-1]
        log_ratio = (reference - 1) * (np.log(x_middle) + np.log1p(-x_middle) - np.log(y_middle) - np.log1p(-y_middle))
        slopes = bins * 0.5 * (mass[:, :-1] + mass[:, 1:]) * np.exp(log_ratio)
        slopes = slopes.clip(CONFIG["minimum_slope"], CONFIG["maximum_slope"])
        slope_tables.append(np.concatenate((np.ones((strata, 1)), slopes, np.ones((strata, 1))), axis=-1))
        half = 0.5 - share_cutoff
        source = (x - 0.5) / half
        target = (y - 0.5) / half
        source[0], source[-1] = -1, 1
        target[:, 0], target[:, -1] = -1, 1
        x_tables.append(source)
        y_tables.append(target)
        center_tables.append(centers)
        bandwidths.append(bandwidth)
    return tuple(torch.from_numpy(np.stack(rows)) for rows in (x_tables, y_tables, slope_tables, center_tables, bandwidths))


def build_spline(data, context, symmetric):
    parameters = fit_tables(data, context, symmetric)
    model = CalibratedEnergySpline(data.shape[-1], data.shape[-2], *parameters, share_cutoff=CONFIG["share_cutoff"],
                                   context=context)
    return model, {"profile_count": math.prod(parameters[1].shape[:-1]), "bin_count": CONFIG["bins"],
                   "minimum_output_knot_spacing": float(parameters[1].diff(dim=-1).min()),
                   "minimum_knot_slope": float(parameters[2].min()), "maximum_knot_slope": float(parameters[2].max())}


def stack_calls(model, state):
    xs, logs = zip(*(model(chunk) for chunk in state.split(CONFIG["eval_batch"])))
    return torch.cat(xs), torch.cat(logs)


def score_arm(name, model, observed, independent, baseline, months, draws, details):
    mapped, logdet = stack_calls(model, observed)
    roundtrip, inverse_ld = stack_calls(model.inverse, mapped)
    preimage, first = stack_calls(model.inverse, independent)
    closed, second = stack_calls(model, preimage)
    energy = observed.square().sum(dim=(-2, -1))
    gain = logdet.numpy() / (observed.shape[-2] * observed.shape[-1])
    scores = baseline - gain
    proportion = (energy - mapped.square().sum(dim=(-2, -1))).abs() / energy.clamp_min(1)
    error = max(float((roundtrip - observed).abs().max()), float((closed - independent).abs().max()))
    closure = max(float((inverse_ld + logdet).abs().max()), float((first + second).abs().max()))
    assert error < 1e-8 and closure < 1e-7 and proportion.max() < 1e-10
    print(name, float(scores.mean()), error, closure, flush=True)
    return {"name": name, "nll": float(scores.mean()), "window_losses": scores.tolist(),
            "both_roundtrips_abs_max": error, "both_logdet_closures_abs_max": closure,
            "relative_energy_error_max": float(proportion.max()),
            "paired_vs_static": monthly_bootstrap(scores, baseline, months, draws), **details}


def tiny_audit():
    random = torch.Generator().manual_seed(97111)
    train = torch.randn((256, 8, 2), dtype=torch.float64, generator=random)
    train[:, 1] *= 2
    train[:, 2] *= 0.37
    reference = torch.from_numpy(arrange_tokens(train.numpy(), "haar"))
    haar_parity = float((packed_haar(train) - reference).abs().max())
    haar_inverse = float((inverse_packed_haar(reference) - train).abs().max())
    assert max(haar_parity, haar_inverse) < 1e-12
    reports = {}
    for context in ("pooled", "root", "parent"):
        model = HaarConjugate(build_spline(packed_haar(train).numpy(), context, False)[0])
        x = torch.randn((8, 2), dtype=torch.float64, generator=random)
        other = torch.randn((8, 2), dtype=torch.float64, generator=random)
        z, ld = model(x)
        back, ild = model.inverse(z)
        inverse, reverse_ld = model.inverse(other)
        forward = jacobian(model, x)
        inverse_j = jacobian(model.inverse, z)
        independent_j = jacobian(model.inverse, other)
        report = {"forward_logdet": float((torch.linalg.slogdet(forward).logabsdet - ld).abs()),
                  "inverse_logdet": float((torch.linalg.slogdet(independent_j).logabsdet - reverse_ld).abs()),
                  "state_closure": max(float((back - x).abs().max()), float((model(inverse)[0] - other).abs().max())),
                  "inverse_jacobian_product": float((inverse_j @ forward - torch.eye(x.numel(), dtype=x.dtype)).abs().max()),
                  "logdet_closure": float((ld + ild).abs())}
        assert max(report.values()) < 2e-10
        reports[context] = report
    inactive = HaarConjugate(EnergyOddsTree(2, group_size=8).double())
    spread = train[0].clone()
    spread[0, 0] = 1e190
    spread[2, 1] = 1e-80
    silent, ld = inactive(spread)
    assert torch.equal(silent, spread) and ld == 0
    return {"haar_numpy_reference_max_abs": haar_parity, "haar_inverse_reference_max_abs": haar_inverse,
            "zero_odds_identity_at_mixed_magnitudes": True, "cases": reports}


def held_guards(spline, charted):
    _, root_guard, ratios, gates, _ = spline._statistics(charted.unsqueeze(-3))
    rows = []
    for level, ((_, mean, _, _), pair, gate) in enumerate(zip(split_statistics(charted.numpy()), ratios, gates)):
        odds_guard = 1 / (1 + 0.05 * np.exp(-mean))
        inside = (pair > spline.share_cutoff).all(dim=-1) & (gate > 0)
        rows.append({"depth": level, "odds_guard_mean": float(odds_guard.mean()),
                     "odds_guard_05_quantile": float(np.quantile(odds_guard, 0.05)),
                     "compact_gate_mean": float(gate.mean()), "compact_share_active_fraction": float(inside.double().mean())})
    return {"root_gate_active_fraction": float((root_guard > 0).double().mean()), "depths": rows}


@torch.no_grad()
def controls(validation, correction, base, odds, months, draws):
    folder = temporal.OUTPUT
    archived = [json.loads(row) for row in (folder / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
    reports = {}
    for name in ("shared_linear_affine", "shared_dense_spline"):
        rows = [row for row in archived if row["name"] == name and row["budget"] == "wall_time"]
        stored = np.stack([row["validation"]["window_losses"] for row in rows])
        actual = []
        for row in rows:
            path = folder / row["local_checkpoint"]
            if not path.is_file():
                continue
            model = temporal.build(name).cpu().float()
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            model = temporal.FrozenOddsFlow(odds, model)
            state, logdet = stack_calls(model.inverse, validation)
            point = -(base.log_density(state) + logdet + correction) / (validation.shape[-2] * validation.shape[-1])
            numerical = point.double().numpy()
            reference = np.asarray(row["validation"]["window_losses"])
            assert np.max(np.abs(numerical - reference)) < 2e-5
            actual.append({"seed": row["seed"], "nll": float(numerical.mean()),
                           "archived_vs_cpu_max_abs": float(np.max(np.abs(numerical - reference)))})
        reports[name] = {"archived_mean_nll": float(stored.mean()), "archived_window_losses": stored.mean(axis=0).tolist(),
                         "cpu_replayed": actual}
    return reports


def main():
    torch.set_num_threads(CONFIG["threads"])
    ambient = tiny_audit()
    temporal.DEVICE = "cpu"
    with torch.no_grad():
        windows = load_development()
        train, validation, correction, base, odds, audit, _ = temporal.prepare_data(windows)
        train = stack_calls(odds.double(), train[:len(windows["train"][0])].double())[0]
        held = stack_calls(odds, validation.double())[0]
        generator = torch.Generator().manual_seed(68133)
        independent = base.double().sample(96, held.shape[-2], held.shape[-1], generator=generator)
        baseline = np.asarray(audit["mixture_with_odds_losses"])
        months = windows["validation"][1].astype("datetime64[M]")
        number = len(np.unique(months))
        draws = np.random.default_rng(CONFIG["bootstrap_seed"]).integers(number, size=(CONFIG["bootstrap_draws"], number))
        rows = []
        guard_diagnostics = {}
        charts = {"chronological": train.numpy(), "haar": packed_haar(train).numpy()}
        for chart, data in charts.items():
            wrap = HaarConjugate if chart == "haar" else lambda model: model
            start = time.perf_counter()
            strength = fit_dilations(data)
            layer = wrap(EnergyOddsTree(2, group_size=128).double().set_strengths(tuple(strength)))
            rows.append(score_arm(f"{chart}_odds", layer, held, independent, baseline, months, draws,
                                  {"strengths": strength, "fit_seconds": time.perf_counter() - start}))
            by_depth = []
            for depth, parameter in enumerate(strength):
                one = EnergyOddsTree(2, group_size=128, active_depths=(depth,)).double().set_strengths((parameter,))
                by_depth.append(float(stack_calls(wrap(one), held)[1].mean()) / (held.shape[-2] * held.shape[-1]))
            assert abs(sum(by_depth) - (float(baseline.mean()) - rows[-1]["nll"])) < 1e-12
            rows[-1]["mean_gain_by_depth"] = by_depth
            selections = (("pooled", False), ("root", False), ("parent", False), ("parent", True)) if chart == "haar" else (("parent", False),)
            for context, symmetric in selections:
                start = time.perf_counter()
                spline, details = build_spline(data, context, symmetric)
                label = f"{chart}_spline_{context}" + ("_symmetric" if symmetric else "")
                if chart not in guard_diagnostics:
                    charted = packed_haar(held) if chart == "haar" else held
                    guard_diagnostics[chart] = held_guards(spline, charted)
                rows.append(score_arm(label, wrap(spline), held, independent, baseline, months, draws,
                                      details | {"fit_seconds": time.perf_counter() - start}))
        noop = HaarConjugate(EnergyOddsTree(2, group_size=128).double())
        rows.append(score_arm("haar_zero_odds", noop, held, independent, baseline, months, draws, {}))
        assert rows[-1]["nll"] == float(baseline.mean())
        metrics = controls(validation, correction, base.float(), odds.float(), months, draws)
        for row in rows:
            row["paired_vs_couplings"] = {key: monthly_bootstrap(np.asarray(row["window_losses"]),
                                         np.asarray(ref["archived_window_losses"]), months, draws) for key, ref in metrics.items()}
    result = {"config": CONFIG, "train_windows": len(train), "development_windows": len(held), "static_nll": float(baseline.mean()),
              "audit": ambient, "arms": rows, "archived_controls": metrics, "held_guards": guard_diagnostics}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
