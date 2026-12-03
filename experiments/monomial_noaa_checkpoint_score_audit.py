import hashlib
import json
import math

import numpy as np
import torch

from experiments import noaa_ndbc_data as data
from experiments import stage_e_monomial_noaa as fit
from experiments import stage_e_noaa_wind as wind
from experiments.stage_e_jena_odds_transformer import FrozenOddsFlow
from experiments.stage_e_jena_temporal import ScoreDirection


ROOT = fit.OUTPUT
OUTPUT = ROOT / "independent_checkpoint_score_audit.json"
BATCH = 47
DIMENSION = 256


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(name):
    return json.loads((ROOT / name).read_bytes())


def _read_cached_release(cache, station, year):
    filename, url = data._archive_location(station, year)
    if station == "46042":
        return {}, {"unavailable": True, "url": url}
    return data._read_file(cache, year, filename, url)


def _prepare(chart, cohort, seed):
    raw = cohort["windows"]
    noise = torch.rand(raw.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(seed))
    jittered = (raw.double() + noise * 0.1 - 0.05).float().double()
    return chart.forward(jittered)


def _score(composite, state, fixed_logdet, log_weights, variance):
    losses = []
    scorer = ScoreDirection(composite)
    for batch, correction in zip(state.split(BATCH), fixed_logdet.split(BATCH), strict=True):
        latent, increment = scorer(batch)
        energy = latent.square().sum((-2, -1))
        normalizers = DIMENSION * (math.log(2 * math.pi) + variance.log())
        density = torch.logsumexp(log_weights - 0.5 * (normalizers + energy[:, None] / variance), -1)
        losses.append(-(density + increment + correction) / DIMENSION)
    return torch.cat(losses).numpy()


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    report = _read("confirmation_corrected_fp64.json")
    audit = _read("scoring_direction_audit.json")
    lock = _read("lock.json")
    assert report["direction_audit_sha256"] == _sha256(ROOT / "scoring_direction_audit.json")
    assert report["scores_sha256"] == _sha256(ROOT / "confirmation_corrected_fp64_scores.npz")
    invalid_hash = _sha256(ROOT / "confirmation_available_scores.npz")
    assert report["preserved_invalid_score_sha256"] == audit["preserved_invalid_score_sha256"] == invalid_hash
    expected = {(budget, name, seed) for budget in fit.BUDGETS for name in fit.MODELS for seed in fit.SEEDS}
    ledger = fit.rows()
    rows = {(row["budget"], row["name"], row["seed"]): row for row in ledger}
    assert set(rows) == expected and len(ledger) == len(expected) == 36
    checkpoints = {row["local_checkpoint"] for row in rows.values()}
    assert set(audit["all_runs"]) == set(report["checkpoint_audits"]) == checkpoints
    assert max(row["max_per_window"] for row in audit["all_runs"].values()) == audit["max_per_window"]
    locked_files = lock["checkpoints"] | {"calibration.pt": lock["calibration"]}
    assert all(_sha256(ROOT / filename) == checksum for filename, checksum in locked_files.items())

    release = data._load_cohorts(data.CACHE / "monomial_confirmation", {"held": fit.RELEASE}, _read_cached_release)[0]["held"]
    development = data.load_development()[0]["development"]
    calibration = torch.load(ROOT / "calibration.pt", weights_only=True, map_location="cpu")
    chart, _, prefix = wind.restore_calibration(calibration)
    log_weights = calibration["mixture"]["log_weights"].double()
    variance = calibration["mixture"]["variances"].double()
    dev_state, dev_ld = _prepare(chart, development, wind.DEVELOPMENT_JITTER)
    release_state, release_ld = _prepare(chart, release, fit.RELEASE_JITTER)
    errors = []
    with np.load(ROOT / "confirmation_corrected_fp64_scores.npz") as corrected, np.load(ROOT / "confirmation_available_scores.npz") as invalid:
        assert np.array_equal(corrected["station"], invalid["station"]) and np.array_equal(corrected["utc"], invalid["utc"])
        assert np.array_equal(corrected["station"], release["stations"])
        assert np.array_equal(corrected["utc"], release["starts_utc"].astype(str))
        for (budget, name, seed), row in rows.items():
            filename = row["local_checkpoint"]
            model = fit.build(name).double().eval()
            model.load_state_dict(torch.load(ROOT / filename, weights_only=True, map_location="cpu"))
            complete = FrozenOddsFlow(prefix.double(), model)
            dev_loss = _score(complete, dev_state, dev_ld, log_weights, variance)
            release_loss = _score(complete, release_state, release_ld, log_weights, variance)
            dev_error = float(np.max(np.abs(dev_loss - row["validation"]["window_losses"])))
            audit_error = abs(dev_error - audit["all_runs"][filename]["max_per_window"])
            release_error = float(np.max(np.abs(release_loss - corrected[f"{budget}__{name}"][fit.SEEDS.index(seed)])))
            mean_error = float(abs(release_loss.mean() - report["checkpoint_audits"][filename]["mean_nll_nats_per_coord"]))
            assert dev_error < 5e-6 and max(audit_error, release_error, mean_error) < 1e-12, filename
            errors.append((dev_error, audit_error, release_error, mean_error))
    error_names = ("development_vs_archived_fp32", "development_max_error_vs_direction_audit",
                   "release_vs_corrected_archive", "release_mean_vs_corrected_report")
    maxima = dict(zip(error_names, np.asarray(errors).max(axis=0).tolist(), strict=True))
    summary = {
        "checkpoint_count": len(errors),
        "windows_per_checkpoint": {"development": len(dev_state), "release": len(release_state)},
        "independent_batch_size": BATCH,
        "reference_path": "Historical ScoreDirection wrapping FrozenOddsFlow, with independently evaluated isotropic scale mixture",
        "recorded_errors_nats_per_cartesian_coordinate": maxima,
        "locked_checkpoints_and_calibration_match": True,
        "release_case_keys_equal_preserved_invalid_archive": True,
        "corrected_scores_sha256": report["scores_sha256"],
        "invalid_scores_sha256": invalid_hash,
        "direction_audit_sha256": report["direction_audit_sha256"],
    }
    if OUTPUT.exists():
        archived = json.loads(OUTPUT.read_bytes())
        archived_errors = archived.pop("recorded_errors_nats_per_cartesian_coordinate")
        observed_metadata = {key: value for key, value in summary.items() if key != "recorded_errors_nats_per_cartesian_coordinate"}
        assert archived == observed_metadata
        np.testing.assert_allclose(list(archived_errors.values()), list(maxima.values()), rtol=0, atol=1e-14)
    else:
        with OUTPUT.open("x", encoding="utf-8") as file:
            file.write(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
