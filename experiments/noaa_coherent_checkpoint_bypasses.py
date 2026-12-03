import copy
import json

import numpy as np
import torch
from torch import nn

from experiments import noaa_coherent_development as fit
from experiments import noaa_monomial_placement as placement
from experiments.noaa_monomial_placement_audit import (
    PhysicalReplay,
    _calibration_and_downstreams,
    _development,
    _file_sha256,
    _model_losses,
    _read_json,
)
from src.candidates.coherent_mean_detail import CoherentMeanDetailTransport


OUTPUT = fit.OUTPUT / "independent_checkpoint_bypasses.json"
BYPASSES = ("remote_off", "detail_angle_off", "radial_off", "identity")
TOLERANCE = 3e-12


class CorrectionReplay(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.layers = nn.ModuleList(
            CoherentMeanDetailTransport(beta=0.0 if mode == "pre_fixed_mean" else 0.55, width=8, shift=stage,
                                        value_kind="axis" if mode == "pre_axis" else "signed")
            for stage in range(2)
        )

    def forward(self, state):
        logdet = state.new_zeros(state.shape[:-2])
        for layer in self.layers:
            state, increment = layer(state)
            logdet = logdet + increment
        return state, logdet

    def inverse(self, state):
        logdet = state.new_zeros(state.shape[:-2])
        for layer in reversed(self.layers):
            state, increment = layer.inverse(state)
            logdet = logdet + increment
        return state, logdet


def _bypass(correction, kind):
    modified = copy.deepcopy(correction)
    if kind == "remote_off":
        for layer in modified.layers:
            layer.value_kind = "local"
        assert all(torch.equal(value, modified.state_dict()[key]) for key, value in correction.state_dict().items())
        return modified
    columns = slice(1, None) if kind == "detail_angle_off" else slice(0, 1)
    for layer in modified.layers:
        layer.local.weight[columns].zero_()
        layer.local.bias[columns].zero_()
        layer.remote.weight[columns].zero_()
    return modified


def _score(chart, prefix, downstream, correction, scale, development, mixture, raw_placement=True):
    location = "none" if correction is None else "raw" if raw_placement else "residual"
    replay = PhysicalReplay(chart, prefix, downstream, correction, location,
                            scale if location == "raw" else 1.0, score_attachment_inverse=False)
    return _model_losses(replay, development, mixture)


def _replay_fitted_rows(rows, scale, chart, prefix, downstreams, development, mixture):
    recovered = {}
    corrections = {}
    audits = {}
    for row in rows:
        name, seed = row["name"], row["seed"]
        checkpoint = fit.OUTPUT / f"{name}_{seed}.pt"
        observed_hash = _file_sha256(checkpoint)
        if observed_hash != row["checkpoint_sha256"]:
            raise ValueError(f"unmatched fitted checkpoint {checkpoint.name}")
        correction = CorrectionReplay(name).double().eval().requires_grad_(False)
        correction.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        local = _score(chart, prefix, downstreams[seed], correction, scale, development, mixture, name.startswith("pre_"))
        archived = np.asarray(row["validation"]["window_losses"], dtype=np.float64)
        per_window = float(np.max(np.abs(local - archived)))
        mean = float(abs(local.mean() - row["validation"]["mean_nll_nats_per_coord"]))
        if max(per_window, mean) >= TOLERANCE:
            raise FloatingPointError((checkpoint.name, per_window, mean))
        recovered[name, seed] = local
        if name == "pre_coherent":
            corrections[seed] = correction
        audits[checkpoint.name] = {"sha256": observed_hash, "max_window_difference": per_window, "mean_difference": mean}
    return recovered, corrections, audits


def _intervals(values, months):
    blocks, index = np.unique(months, return_inverse=True)
    counts = np.bincount(index)
    sums = np.bincount(index, weights=values)
    draws = np.random.default_rng(fit.BOOTSTRAP_SEED).integers(len(blocks), size=(10000, len(blocks)))
    ratios = sums[draws].sum(axis=-1) / counts[draws].sum(axis=-1)
    return np.quantile(ratios, [0.025, 0.975]).tolist()


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    config = _read_json(fit.OUTPUT / "config.json")
    registered = _read_json(placement.OUTPUT / "config.json")
    published = _read_json(fit.OUTPUT / "summary.json")
    rows = [json.loads(line) for line in (fit.OUTPUT / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
    expected = {(name, seed) for name in config["models"] for seed in config["seeds"]}
    if len(rows) != len(expected) or {(row["name"], row["seed"]) for row in rows} != expected:
        raise ValueError("the reused-development study has incomplete or duplicate fits")
    candidate = placement.ROOT / "src/candidates/coherent_mean_detail.py"
    if _file_sha256(candidate) != config["candidate_sha256"] or registered["scale_m_s"] != config["scale_m_s"]:
        raise ValueError("the fitted coherent candidate or physical scale changed")
    development, eligibility = _development(registered)
    cohorts, _ = fit.data.load_development()
    months = cohorts["development"]["months"]
    calibration, chart, prefix, downstreams, downstream_hashes = _calibration_and_downstreams(registered, config["seeds"])
    mixture = calibration["mixture"]
    scale = config["scale_m_s"]
    recovered, corrections, audits = _replay_fitted_rows(rows, scale, chart, prefix, downstreams, development, mixture)
    frozen = {seed: _score(chart, prefix, downstream, None, scale, development, mixture) for seed, downstream in downstreams.items()}
    all_means = {name: float(np.stack([recovered[name, seed] for seed in config["seeds"]]).mean()) for name in config["models"]}
    all_means["frozen"] = float(np.stack(list(frozen.values())).mean())
    for label, name in fit.MATCHED.items():
        archived = [row["validation"]["window_losses"] for row in placement.rows()
                    if row["budget"] == "updates" and row["name"] == name]
        all_means[label] = float(np.mean(archived))
    if set(all_means) != set(published["arm_mean_nll"]):
        raise ValueError("the coherent archive reports an unexpected arm")
    arm_errors = {name: abs(mean - published["arm_mean_nll"][name]) for name, mean in all_means.items()}
    if max(arm_errors.values()) >= TOLERANCE:
        raise FloatingPointError(arm_errors)

    comparison = {}
    for bypass in BYPASSES:
        penalty = {}
        nlls = {}
        for seed, correction in corrections.items():
            trial = frozen[seed] if bypass == "identity" else _score(
                chart, prefix, downstreams[seed], _bypass(correction, bypass), scale, development, mixture)
            nlls[str(seed)] = float(trial.mean())
            penalty[str(seed)] = trial - recovered["pre_coherent", seed]
        average = np.stack(list(penalty.values())).mean(axis=0)
        comparison[bypass] = {
            "nll": float(np.mean(list(nlls.values()))),
            "penalty_relative_to_pre_coherent": float(average.mean()),
            "month_interval": _intervals(average, months),
            "nll_by_seed": nlls,
            "penalty_by_seed": {seed: float(values.mean()) for seed, values in penalty.items()},
            "seed_averaged_window_penalties": average.tolist(),
        }
    summary = {
        "scope": "Fixed-weight diagnostic on reused historical 2020–2021 NOAA development windows",
        "windows": len(development),
        "coherent_checkpoints_replayed": len(audits),
        "remote_off": "Retain the fitted local signed path and suppress all attention outputs to the recipient.",
        "detail_angle_off": "Zero only output rows 1 and 2 in fitted local and remote readouts.",
        "radial_off": "Zero only output row 0 in fitted local and remote readouts, disabling both detail scaling and the associated mean motion.",
        "identity": "Bypass both correction layers and use the same frozen calibrated density.",
        "calibration_and_downstream_sha256": downstream_hashes,
        "development": eligibility,
        "max_checkpoint_window_error": max(observed["max_window_difference"] for observed in audits.values()),
        "archive_arm_mean_errors": arm_errors,
        "pre_coherent_nll": all_means["pre_coherent"],
        "per_checkpoint": audits,
        "bypasses": comparison,
    }
    with OUTPUT.open("x", encoding="utf-8") as file:
        file.write(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(summary["max_checkpoint_window_error"],
          {name: (row["penalty_relative_to_pre_coherent"], row["month_interval"]) for name, row in comparison.items()},
          flush=True)


if __name__ == "__main__":
    main()
