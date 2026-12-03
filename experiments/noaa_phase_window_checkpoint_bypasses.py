import copy
import json

import numpy as np
import torch

from experiments import noaa_coherent_prospective_fit as fit
from experiments import noaa_coherent_prospective_release as release
from experiments.noaa_coherent_prospective_audit import _check_fit_lock, _holdout, _model_bundle, _read_ledger, _utc_weights
from experiments.noaa_monomial_placement_audit import (
    BATCH,
    PhysicalReplay,
    _both_directions,
    _calibration_and_downstreams,
    _file_sha256,
    _imax,
    _mixture_logdensity,
    _mixture_sample,
    _read_json,
)


OUTPUT = fit.OUTPUT / "phase_window_fixed_weight_bypasses.json"
ARM = "pre_window_phase"
BUDGET = "updates"
CHANGES = {"mean_energy_off": slice(0, 1), "detail_energy_and_mean_angle_off": slice(1, 2),
           "detail_angle_off": slice(2, 4), "remote_context_off": None}


def _bypass(correction, kind):
    modified = copy.deepcopy(correction)
    selected = CHANGES[kind]
    for source, layer in zip(correction.layers, modified.layers, strict=True):
        if selected is None:
            if source.value_kind != "signed":
                raise ValueError("the reference is expected to use signed remote values")
            layer.value_kind = "local"
            for name, reference in source.state_dict().items():
                torch.testing.assert_close(layer.state_dict()[name], reference, rtol=0, atol=0)
            continue
        layers = {"local.weight": layer.local.weight, "local.bias": layer.local.bias, "remote.weight": layer.remote.weight}
        for weight in layers.values():
            weight[selected].zero_()
        for name, original in source.state_dict().items():
            expected = original.clone()
            if name in layers:
                expected[selected].zero_()
            torch.testing.assert_close(layer.state_dict()[name], expected, rtol=0, atol=0)
    return modified


def _score_and_close(model, physical, latent_draw, mixture):
    names = ("physical_state_m_s", "physical_logdet", "latent_state", "latent_logdet")
    closure = {name: 0.0 for name in names}
    scores = []
    dimension = physical.shape[-2] * physical.shape[-1]
    for batch, draw in zip(physical.split(BATCH), latent_draw.split(BATCH), strict=True):
        latent, forward_ld = model.inverse(batch)
        recovered, inverse_ld = model(latent)
        generated, gen_ld = model(draw)
        latent_back, gen_inverse_ld = model.inverse(generated)
        scores.append(-(_mixture_logdensity(latent, mixture) + forward_ld) / dimension)
        differences = (recovered - batch, forward_ld + inverse_ld, latent_back - draw, gen_ld + gen_inverse_ld)
        closure = {key: max(value, _imax(delta)) for (key, value), delta in zip(closure.items(), differences, strict=True)}
    loss = torch.cat(scores).numpy()
    if not np.isfinite(loss).all() or max(closure.values()) >= 5e-8:
        raise FloatingPointError(closure)
    return loss, closure


def _summary(differences, station, utc):
    delta = np.stack(list(differences.values())).mean(axis=0)
    month_index, draws, _ = _utc_weights(utc)
    weights = draws[:, month_index]
    sizes = weights.sum(axis=-1)
    positive = sizes > 0
    replicas = (weights[positive] @ delta) / sizes[positive]
    masks = [station == site for site in release.STATIONS]
    site_counts = np.stack([weights[:, mask].sum(axis=-1) for mask in masks])
    site_totals = np.stack([weights[:, mask] @ delta[mask] for mask in masks])
    represented = (site_counts > 0).all(axis=0)
    equal_site = (site_totals[:, represented] / site_counts[:, represented]).mean(axis=0)
    return {"penalty_nats_per_cartesian_coordinate": float(delta.mean()),
            "utc_month_95_percent_interval": np.quantile(replicas, [0.025, 0.975]).tolist(),
            "equal_site_mean_penalty": float(np.mean([delta[mask].mean() for mask in masks])),
            "equal_site_utc_month_95_percent_interval": np.quantile(equal_site, [0.025, 0.975]).tolist(),
            "penalty_by_site": {name: float(delta[station == name].mean()) for name in release.STATIONS},
            "penalty_by_seed": {str(seed): float(values.mean()) for seed, values in differences.items()},
            "seed_averaged_window_penalties": delta.tolist()}


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    config = _read_json(fit.OUTPUT / "config.json")
    rows = _read_ledger()
    lock = _check_fit_lock(config, rows)
    report = _read_json(release.RESULT)
    if report["coherent_lock_sha256"] != lock or report["score_archive_sha256"] != _file_sha256(release.SCORES):
        raise ValueError("the authoritative held loss archive does not match the fit lock")
    if report["seed_order"] != list(fit.SEEDS) or report["jitter_seed"] != release.JITTER:
        raise ValueError("the authoritative held input or seed order changed")
    selection = {row["seed"]: row for row in rows if row["name"] == ARM and row["budget"] == BUDGET}
    if set(selection) != set(fit.SEEDS):
        raise ValueError("the three locked 600-update phase-window checkpoints are required")
    physical, station, utc, _ = _holdout(report)
    calibration, chart, prefix, downstreams, downstream_hashes = _calibration_and_downstreams(config, list(fit.SEEDS))
    mixture = calibration["mixture"]
    latent_draw = _mixture_sample(physical.shape, mixture)
    records = {kind: {} for kind in CHANGES}
    differences = {kind: {} for kind in CHANGES}
    baseline = {}
    with np.load(release.SCORES) as scores:
        if not np.array_equal(scores["station"], station) or not np.array_equal(scores["utc"], utc):
            raise ValueError("the cached cases are not the same keyed held set as the archived scores")
        for index, seed in enumerate(fit.SEEDS):
            row = selection[seed]
            replay, production = _model_bundle(row, config, chart, prefix, downstreams[seed], mixture)
            full_loss, closure = _score_and_close(replay, physical, latent_draw, mixture)
            gap = float(np.max(np.abs(full_loss - scores[f"{BUDGET}__{ARM}"][index])))
            if gap >= 3e-12:
                raise FloatingPointError((seed, gap))
            baseline[str(seed)] = {"checkpoint_sha256": row["checkpoint_sha256"], "mean_nll": float(full_loss.mean()),
                                   "maximum_archive_gap": gap, "full_window_closure": closure}
            for kind in CHANGES:
                correction = _bypass(replay.attachment, kind)
                trial = PhysicalReplay(chart, prefix, downstreams[seed], correction, "raw", config["scale_m_s"],
                                       score_attachment_inverse=False)
                score, closure = _score_and_close(trial, physical, latent_draw, mixture)
                production_trial = copy.deepcopy(production)
                production_trial.correction = correction
                parity = _both_directions(trial, production_trial, physical[:24], mixture)
                differences[kind][seed] = score - full_loss
                records[kind][str(seed)] = {"mean_nll": float(score.mean()), "full_window_closure": closure,
                                           "production_sample_direction_check": parity}
                print(seed, kind, float((score - full_loss).mean()), flush=True)
    diagnostics = {kind: _summary(result, station, utc) | {"per_seed": records[kind]}
                   for kind, result in differences.items()}
    document = {
        "study_scope": "Post-release fixed-weight bypass of the three pre_window_phase checkpoints at 600 updates.",
        "note": "The intervention coefficients are frozen edits without refitting. Intervals describe paired differences on these same held windows.",
        "windows": len(physical), "preserved_release_score_sha256": report["score_archive_sha256"],
        "fitted_model_lock_sha256_lf": lock, "calibration_and_downstream_sha256": downstream_hashes,
        "held_physical_array_sha256": report["raw_windows_sha256_le_f32"],
        "held_jittered_array_sha256": report["jittered_windows_sha256_le_f32"],
        "bypass_mechanisms": {
            "mean_energy_off": "Zero row 0 of each fitted local weight/bias and remote weight.",
            "detail_energy_and_mean_angle_off": "Zero row 1, removing detail scale and its associated mean-angle warp.",
            "detail_angle_off": "Zero rows 2 and 3, removing the detail vector's own angular map.",
            "remote_context_off": "Retain the fitted local branch and use value_kind=local to suppress all remote output.",
        },
        "baseline": baseline, "bypasses": diagnostics,
    }
    with OUTPUT.open("x", encoding="utf-8") as file:
        file.write(json.dumps(document, indent=2, allow_nan=False) + "\n")
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
