import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.functional import linear, silu

from experiments import stage_e_jena_haar_residual as residual
from experiments.jena_wind_dependency_decomposition import load_development, monthly_bootstrap
from src.candidates.attention_kernel import two_harmonics
from src.evaluators.mathematics import jacobian


OUTPUT = Path(__file__).parent / "results" / "jena_post_haar_coupling_audit.json"
CONFIG = {"threads": 2, "training_summary_windows": 1536, "summary_seed": 49031, "ridge": 1e-4,
          "bootstrap_seed": 88109, "bootstrap_draws": 4000, "budget": "wall_time"}
PROJECTIONS = ("energy", "signed", "dc", "low_fourier", "low_fourier_and_energy")


def load_checkpoints(folder):
    selected = ("shared_linear_affine", "lag_local")
    rows = [json.loads(line) for line in (folder / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
    output = {}
    for name in selected:
        fitted = [row for row in rows if row["name"] == name and row["budget"] == CONFIG["budget"]]
        assert len(fitted) == 3
        output[name] = {}
        for row in fitted:
            path = folder / row["local_checkpoint"]
            if not path.is_file():
                raise FileNotFoundError(f"This replay requires the original checkpoint at {path}")
            model = residual.build(name).cpu().float()
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            output[name][row["seed"]] = (model.eval(), row)
    return output


def attention_fields(coupling, fixed):
    descriptor = torch.cat((fixed, two_harmonics(fixed)), dim=-1) if coupling.positional else fixed
    projected = linear(descriptor, coupling.project.weight.to(descriptor), coupling.project.bias.to(descriptor))
    projected = projected.unflatten(-1, (3, coupling.heads, -1))
    query, key, value = (part.transpose(-2, -3) for part in projected.unbind(dim=-3))
    return 1 + 0.5 * query.tanh(), 1 + 0.5 * key.tanh(), value


def exact_summary(key, value):
    mean_key = key.mean(dim=-2)
    moment = key.mT @ (value / key.shape[-2])
    return mean_key, moment


def features(fixed, mode):
    field = fixed.squeeze(-1)
    soft = field.tanh()
    energy = field.square().mean(dim=-1).clamp_max(1e8)
    bounded = energy / (1 + energy)
    energy_terms = [bounded, bounded.square(), bounded.pow(3)]
    if mode == "energy":
        return torch.stack(energy_terms, dim=-1)
    if mode == "signed":
        mean = soft.mean(dim=-1)
        values = [*energy_terms, mean, mean * bounded, soft.pow(3).mean(dim=-1), soft.pow(4).mean(dim=-1)]
        harmonic = two_harmonics(fixed)
        values.extend((soft[..., None] * harmonic).mean(dim=-2).unbind(-1))
        values.extend((soft.square()[..., None] * harmonic).mean(dim=-2).unbind(-1))
        return torch.stack(values, dim=-1)
    mean = field.mean(dim=-1, keepdim=True).tanh()
    if mode == "dc":
        return torch.cat((mean, mean.square(), mean.pow(3)), dim=-1)
    harmonic = (fixed * two_harmonics(fixed)).mean(dim=-2).tanh()
    projection = torch.cat((mean, harmonic), dim=-1)
    series = (projection, projection.square(), mean * harmonic)
    if mode == "low_fourier_and_energy":
        series = (*series, torch.stack(energy_terms, dim=-1))
    return torch.cat(series, dim=-1)


class RegressedSummary:
    def __init__(self, fixed, key_mean, moment, mode):
        self.mode = mode
        data = features(fixed, mode).double()
        self.center = data.mean(dim=0)
        self.spread = data.std(dim=0).clamp_min(1e-4)
        design = self.design(fixed)
        stable_key = (key_mean.double() - 0.5).clamp(1e-7, 1 - 1e-7).logit()
        target = torch.cat((stable_key.flatten(-2), moment.double().flatten(-3)), dim=-1)
        gram = design.mT @ design
        penalty = CONFIG["ridge"] * len(fixed) * torch.eye(gram.shape[-1], dtype=gram.dtype)
        penalty[0, 0] = 0
        self.weights = torch.linalg.solve(gram + penalty, design.mT @ target)
        self.key_shape = key_mean.shape[-2:]
        self.moment_shape = moment.shape[-3:]
        self.key_size = self.key_shape.numel()

    def design(self, fixed):
        normalized = (features(fixed, self.mode).double() - self.center) / self.spread
        return torch.cat((torch.ones_like(normalized[..., :1]), normalized), dim=-1)

    def __call__(self, fixed):
        data = self.design(fixed) @ self.weights
        key = 0.5 + data[..., :self.key_size].unflatten(-1, self.key_shape).sigmoid()
        moment = data[..., self.key_size:].unflatten(-1, self.moment_shape)
        return key.to(fixed), moment.to(fixed)


def train_summaries(flow, training):
    out = {}
    current = training
    for depth in range(len(flow.layers) - 1, -1, -1):
        layer = flow.layers[depth]
        fixed = current[..., :layer.mixer.split]
        _, key, value = attention_fields(layer.mixer, fixed)
        mean, moment = exact_summary(key, value)
        out[depth] = {"static": (mean.mean(dim=0), moment.mean(dim=0)),
                      **{mode: RegressedSummary(fixed, mean, moment, mode) for mode in PROJECTIONS}}
        current = layer.inverse(current)[0]
    return out


def readout(coupling, fixed, mode, summaries):
    if mode == "native":
        known = coupling._conditioning(fixed)
    elif mode == "zero":
        messages = fixed.new_zeros((*fixed.shape[:-1], coupling.output.in_features - coupling.split))
        known = torch.cat((fixed, messages), dim=-1)
    else:
        query, key, value = attention_fields(coupling, fixed)
        if mode == "mean_value":
            messages = value.mean(dim=-2, keepdim=True).expand_as(value)
        else:
            if mode == "mean_query":
                query = query.mean(dim=-2, keepdim=True).expand_as(query)
                mean, moment = exact_summary(key, value)
            elif mode == "static":
                mean, moment = summaries["static"]
            else:
                mean, moment = summaries[mode](fixed)
            messages = (query @ moment) / (query @ mean.unsqueeze(-1))
        messages = messages.transpose(-2, -3).flatten(-2)
        known = torch.cat((fixed, silu(messages)), dim=-1)
    return linear(known, coupling.output.weight.to(known), coupling.output.bias.to(known)).chunk(2, dim=-1)


class AffineReplay(nn.Module):
    def __init__(self, flow, summaries, shift="native", scale="native", include_features=True, omitted=()):
        super().__init__()
        self.original = flow
        self.summaries = summaries
        self.shift = shift
        self.scale = scale
        self.include_features = include_features
        self.omitted = omitted

    def _apply_mixer(self, layer, state, direction, depth):
        fixed, active = state[..., :layer.split], state[..., layer.split:]
        if self.shift == self.scale:
            offset, raw = readout(layer, fixed, self.shift, self.summaries[depth])
        else:
            offset = torch.zeros_like(active) if self.shift == "identity" else readout(layer, fixed, self.shift, self.summaries[depth])[0]
            raw = torch.zeros_like(active) if self.scale == "identity" else readout(layer, fixed, self.scale, self.summaries[depth])[1]
        scale = 0.75 * raw.tanh()
        out = active * scale.exp() + offset if direction == 1 else (active - offset) * (-scale).exp()
        return torch.cat((fixed, out), dim=-1), direction * scale.sum(dim=(-2, -1))

    def _replay(self, state, direction):
        logdet = state.new_zeros(state.shape[:-2])
        count = len(self.original.layers)
        order = range(count) if direction == 1 else range(count - 1, -1, -1)
        for depth in order:
            layer = self.original.layers[depth]
            if direction == 1 and self.include_features:
                state, ld = layer.features(state)
                logdet = logdet + ld
            if depth not in self.omitted:
                state, ld = self._apply_mixer(layer.mixer, state, direction, depth)
                logdet = logdet + ld
            if direction == -1 and self.include_features:
                state, ld = layer.features.inverse(state)
                logdet = logdet + ld
        return state, logdet

    def forward(self, state):
        return self._replay(state, 1)

    def inverse(self, state):
        return self._replay(state, -1)


def feature_parts(layer, state):
    warped, ld = layer._warp(state, -1)
    scale, bias = layer._feature_affine(state)
    translated = warped - bias
    scaled = translated * (-scale).exp()
    rotated = scaled @ layer._rotation(1, warped).mT
    return (("feature_spline", warped, ld), ("feature_shift", translated, torch.zeros_like(ld)),
            ("feature_scale", scaled, -layer._affine_logdet(scale, state.shape[-2]).expand_as(ld)),
            ("feature_rotation", rotated, torch.zeros_like(ld)))


def exact_telescope(model, state, prior, linear_coupling):
    out = []
    dim = state.shape[-2] * state.shape[-1]
    total = state.new_zeros(len(state))
    cumulative = state.new_zeros(len(state))
    for index in range(len(model.layers) - 1, -1, -1):
        block = model.layers[index]
        if linear_coupling:
            fixed, active = state[..., :1], state[..., 1:]
            offset, raw = readout(block.mixer, fixed, "native", {})
            scale = 0.75 * raw.tanh()
            shifted = active - offset
            moved, ld = torch.cat((fixed, shifted * (-scale).exp()), dim=-1), -scale.sum(dim=(-2, -1))
            mixing = (("coupling_shift", torch.cat((fixed, shifted), dim=-1), torch.zeros_like(ld)),
                      ("coupling_scale", moved, ld))
        else:
            moved, ld = block.mixer.inverse(state)
            mixing = (("phase", moved, ld),)
        parts = (*mixing, *feature_parts(block.features, moved))
        for name, result, coefficient in parts:
            base = (prior.log_density(result) - prior.log_density(state)) / dim
            contribution = base + coefficient / dim
            total = total + contribution
            cumulative = cumulative + coefficient
            out.append({"block": index, "operation": name, "base_gain": base.double().numpy(),
                        "logdet_gain": (coefficient / dim).double().numpy(), "total_gain": contribution.double().numpy()})
            state = result
    return state, cumulative, total, out


def summary_projection_quality(model, tested, summaries):
    out = []
    current = tested
    for depth in range(len(model.layers) - 1, -1, -1):
        layer = model.layers[depth]
        fixed = current[..., :1]
        _, keys, values = attention_fields(layer.mixer, fixed)
        mean, moment = exact_summary(keys, values)
        native_mu, native_raw = readout(layer.mixer, fixed, "native", summaries[depth])
        row = {"block": depth}
        for mode in ("static", *PROJECTIONS):
            recovered = summaries[depth][mode](fixed) if mode != "static" else summaries[depth][mode]
            mu, raw = readout(layer.mixer, fixed, mode, summaries[depth])
            row[mode] = {"key_variation_fraction_explained": explained(mean, recovered[0]),
                         "key_value_variation_fraction_explained": explained(moment, recovered[1]),
                         "shift_rmse": float((mu - native_mu).square().mean().sqrt()),
                         "log_scale_rmse": float(0.75 * (raw.tanh() - native_raw.tanh()).square().mean().sqrt())}
        out.append(row)
        current = layer.inverse(current)[0]
    return out


def explained(actual, predicted):
    variance = (actual - actual.mean(dim=0)).square().sum()
    return float(1 - (actual - predicted).square().sum() / variance.clamp_min(1e-10))


def intervention_models(flow, summaries):
    options = {
        "native": {},
        "feature_only": {"omitted": tuple(range(len(flow.layers)))},
        "coupling_only": {"include_features": False},
        "shift_only": {"scale": "identity"},
        "scale_only": {"shift": "identity"},
        "without_messages": {"shift": "zero", "scale": "zero"},
        "mean_query": {"shift": "mean_query", "scale": "mean_query"},
        "mean_value": {"shift": "mean_value", "scale": "mean_value"},
        "static_summaries": {"shift": "static", "scale": "static"},
        "energy_summaries": {"shift": "energy", "scale": "energy"},
        "signed_summaries": {"shift": "signed", "scale": "signed"},
        "dc_summaries": {"shift": "dc", "scale": "dc"},
        "low_fourier_summaries": {"shift": "low_fourier", "scale": "low_fourier"},
        "low_fourier_and_energy_summaries": {"shift": "low_fourier_and_energy", "scale": "low_fourier_and_energy"},
        "native_shift_static_scale": {"scale": "static"},
        "static_shift_native_scale": {"shift": "static"},
    }
    for layer in range(len(flow.layers)):
        options[f"omit_mixer_{layer}"] = {"omitted": (layer,)}
    return {key: AffineReplay(flow, summaries, **values) for key, values in options.items()}


def intervention_scores(model, state, held_latent, prior, baseline):
    dimension = state.shape[-2] * state.shape[-1]
    latent, first = model.inverse(state)
    x_sample = state[:len(held_latent)]
    x_code, ld_1 = latent[:len(held_latent)], first[:len(held_latent)]
    reconstruction, ld_2 = model(x_code)
    independent, ld_3 = model(held_latent)
    recovered, ld_4 = model.inverse(independent)
    forward_error = float(((reconstruction - x_sample).abs() / (1 + x_sample.abs())).max())
    backward_error = float(((recovered - held_latent).abs() / (1 + held_latent.abs())).max())
    closure = max(float((ld_1 + ld_2).abs().max()), float((ld_3 + ld_4).abs().max()))
    assert max(forward_error, backward_error) < 1e-4 and closure < 1e-2
    base = (prior.log_density(latent) - prior.log_density(state)).double().numpy() / dimension
    logdet = first.double().numpy() / dimension
    nll = baseline - base - logdet
    return nll, {"nll": float(nll.mean()), "mean_base_gain": float(base.mean()), "mean_logdet_gain": float(logdet.mean()),
                 "relative_forward_then_inverse_max": backward_error, "relative_inverse_then_forward_max": forward_error,
                 "logdet_closure_max": closure}


def context_axes(state):
    power = state.square().sum(dim=-1)
    positive = power > 0
    radius = torch.where(positive, power, 1).sqrt()
    direction = state / radius[..., None]
    first, second = direction.unbind(dim=-1)
    phase = torch.complex(first, second)
    mean_power = power.mean(dim=-1)
    resultant = state.mean(dim=-2).square().sum(dim=-1).sqrt() / mean_power.clamp_min(1e-10).sqrt()
    angular_anisotropy = phase.square().mean(dim=-1).abs()
    local_alignment = (phase[..., 1:] * phase[..., :-1].conj()).real.mean(dim=-1)
    total_dispersion = power.std(dim=-1, correction=0) / mean_power.clamp_min(1e-10)
    return {"window_mean_energy": mean_power, "normalized_signed_window_mean": resultant,
            "angular_anisotropy": angular_anisotropy, "adjacent_angular_alignment": local_alignment,
            "within_window_energy_dispersion": total_dispersion}


def stratified_scores(train, held, static, linear_nll, local_nll, energy_nll, signed_nll):
    source = context_axes(train)
    report = {}
    for label, values in context_axes(held).items():
        fit = source[label].double().numpy()
        cuts = np.quantile(fit, [0.25, 0.5, 0.75])
        ids = np.searchsorted(cuts, values.double().numpy())
        cells = []
        for cell in range(4):
            selected = ids == cell
            assert selected.any()
            cells.append({"count": int(selected.sum()), "static_nll": float(static[selected].mean()),
                          "linear_gain_vs_static": float((static - linear_nll)[selected].mean()),
                          "linear_gain_vs_lag_local": float((local_nll - linear_nll)[selected].mean()),
                          "energy_summary_gap_vs_native": float((energy_nll - linear_nll)[selected].mean()),
                          "signed_summary_gap_vs_native": float((signed_nll - linear_nll)[selected].mean())})
        report[label] = {"training_quartile_cutoffs": cuts.tolist(), "cells": cells}
    return report


def aggregate_steps(steps):
    by_label = {}
    for row in steps:
        group = by_label.setdefault(row["operation"], {"base_gain": 0.0, "logdet_gain": 0.0, "total_gain": 0.0})
        for field in group:
            group[field] += float(row[field].mean())
    return by_label


def full_jacobian_spot_checks(models, data):
    rows = {}
    for name in ("static_summaries", "energy_summaries", "signed_summaries", "native_shift_static_scale",
                 "low_fourier_summaries"):
        model = models[name]
        terms = {}
        for direction, transform in (("forward", model), ("inverse", model.inverse)):
            value = data[0, :6]
            reference = torch.linalg.slogdet(jacobian(transform, value)).logabsdet
            expected = transform(value)[1]
            terms[direction] = float((reference - expected).abs())
        assert max(terms.values()) < 2e-5, terms
        rows[name] = terms
    return rows


@torch.no_grad()
def run():
    torch.set_num_threads(CONFIG["threads"])
    residual.DEVICE = "cpu"
    windows = load_development()
    training, raw, held, correction, prior, prefix, calibration = residual.prepare(windows)
    held_prefix_ld = prefix(raw)[1]
    dimension = held.shape[-2] * held.shape[-1]
    held_correction = held_prefix_ld + correction
    baseline = np.asarray(calibration["static_window_losses"])
    indices = torch.randperm(len(windows["train"][0]), generator=torch.Generator().manual_seed(CONFIG["summary_seed"]))
    reference = training[indices[:CONFIG["training_summary_windows"]]]
    independent = prior.sample(24, held.shape[-2], held.shape[-1], generator=torch.Generator().manual_seed(31742))
    months = windows["validation"][1].astype("datetime64[M]")
    count = len(np.unique(months))
    draws = np.random.default_rng(CONFIG["bootstrap_seed"]).integers(count, size=(CONFIG["bootstrap_draws"], count))
    checkpoints = load_checkpoints(residual.OUTPUT)
    score_rows = {}
    decompositions = {}
    summary_quality = {}
    parity = {}
    jacobians = {}
    for name, fits in checkpoints.items():
        for seed, (flow, evidence) in fits.items():
            print(name, seed, flush=True)
            state, logdet, total, trail = exact_telescope(flow, held, prior, name == "shared_linear_affine")
            y, native_ld = flow.inverse(held)
            native_errors = (float((state - y).abs().max()), float((logdet - native_ld).abs().max()))
            assert native_errors[0] < 2e-5 and native_errors[1] < 2e-4, native_errors
            expected = np.asarray(evidence["validation"]["window_losses"])
            predicted = (-(prior.log_density(state) + logdet + held_correction) / dimension).double().numpy()
            parity[f"{name}_{seed}"] = float(np.max(np.abs(predicted - expected)))
            assert parity[f"{name}_{seed}"] < 2e-5
            np_total = total.double().numpy()
            nll = baseline - np_total
            assert np.max(np.abs(nll - predicted)) < 2e-6
            decompositions[f"{name}_{seed}"] = {
                "by_operation": aggregate_steps(trail),
                "by_stage": [{"block": row["block"], "operation": row["operation"],
                              **{label: float(row[label].mean()) for label in ("base_gain", "logdet_gain", "total_gain")}}
                             for row in trail],
                "replayed_nll": float(nll.mean()), "per_window_nll": nll.tolist(),
                "exact_path_vs_native_state_and_logdet_max_abs": native_errors,
            }
            if name == "lag_local":
                score_rows.setdefault("lag_local", {})[seed] = (nll, {"nll": float(nll.mean())})
                continue
            summaries = train_summaries(flow, reference)
            summary_quality[str(seed)] = summary_projection_quality(flow, held, summaries)
            models = intervention_models(flow, summaries)
            if not jacobians:
                jacobians = full_jacobian_spot_checks(models, held)
            for label, model in models.items():
                scores, details = intervention_scores(model, held, independent, prior, baseline)
                if label == "native":
                    assert np.max(np.abs(scores - predicted)) < 2e-6
                score_rows.setdefault(label, {})[seed] = scores, details
    seed_means = {key: np.stack([value[0] for _, value in sorted(rows.items())]).mean(axis=0) for key, rows in score_rows.items()}
    ablations = {}
    for label, scores in seed_means.items():
        ablations[label] = {"nll": float(scores.mean()), "paired_vs_static": monthly_bootstrap(scores, baseline, months, draws),
                            "paired_vs_linear": monthly_bootstrap(scores, seed_means["native"], months, draws),
                            "by_seed": {str(seed): item[1] for seed, item in score_rows[label].items()}, "window_losses": scores.tolist()}
        print(label, ablations[label]["nll"], flush=True)
    result = {"config": CONFIG, "train_windows": len(windows["train"][0]), "development_windows": len(held),
              "static_nll": float(baseline.mean()), "archived_vs_cpu_max_abs": parity, "exact_telescope": decompositions,
              "effect_by_context": stratified_scores(reference, held, baseline, seed_means["native"], seed_means["lag_local"],
                                                     seed_means["energy_summaries"], seed_means["signed_summaries"]),
              "native_path_context_projection": summary_quality, "small_autodiff_logdet": jacobians, "ablations": ablations}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    run()
