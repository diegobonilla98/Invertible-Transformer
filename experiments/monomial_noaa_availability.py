import json

import numpy as np
import torch

from experiments import monomial_noaa_confirmation as confirm
from experiments import noaa_ndbc_data as data
from experiments import stage_e_monomial_noaa as fit
from experiments import stage_e_noaa_wind as reference
from experiments.noaa_ndbc_confirmation import _array_sha256, _intervals, file_sha256


AMENDMENT = fit.ROOT / "research" / "monomial_noaa_availability.md"
AVAILABLE = ("46013", "46026")
REPORT = fit.OUTPUT / "confirmation_available.json"
SCORES = fit.OUTPUT / "confirmation_available_scores.npz"


def load_available():
    root = data.CACHE / "monomial_confirmation"
    root.mkdir(exist_ok=True)
    unavailable = {}

    def read_at(cache, station, year):
        basename, url = data._archive_location(station, year)
        if station not in AVAILABLE:
            unavailable[basename] = {"url": url, "official_text_http_status": 404,
                                     "alternate_noaa_record": "absent from THREDDS catalog; FileNotFound body"}
            return {}, {"url": url, "unavailable": True}
        data._download_file(cache, basename, url)
        return data._read_file(cache, year, basename, url)

    cohorts, report = data._load_cohorts(root, {"confirmation": fit.RELEASE}, read_at)
    return cohorts["confirmation"], report | {"unavailable_station_years": unavailable}


def contrasts(scores, cohort):
    month_strings = cohort["months"]
    calendar = np.arange(np.datetime64(f"{fit.RELEASE[0]}-01", "M"),
                         np.datetime64(f"{fit.RELEASE[1]}-01", "M"), dtype="datetime64[M]")
    indices = np.searchsorted(calendar, month_strings.astype("datetime64[M]"))
    counts = np.bincount(indices, minlength=len(calendar))
    draws = np.random.default_rng(fit.BOOTSTRAP_SEED).integers(
        len(calendar), size=(fit.BOOTSTRAP_DRAWS, len(calendar)))
    output = {"month_counts": dict(zip(calendar.astype(str).tolist(), counts.tolist()))}
    for budget in fit.BUDGETS:
        means = {name: scores[budget, name].mean(axis=0) for name in fit.MODELS}
        paired = {}
        for name in fit.MODELS[1:]:
            delta = means[fit.MODELS[0]] - means[name]
            paired[name] = _intervals(delta, indices, counts, draws) | {
                "by_station": {station: float(delta[cohort["stations"] == station].mean()) for station in AVAILABLE},
                "by_year": {str(year): float(delta[np.char.startswith(month_strings, str(year))].mean())
                            for year in range(*fit.RELEASE)},
            }
        output[budget] = {"nll": {name: float(value.mean()) for name, value in means.items()}, "paired": paired}
    output["joint_advantage_at_600_updates"] = all(output["updates"]["paired"][name]["one_sided_95_upper"] < 0
                                                    for name in ("monomial_radial", "monomial_angle"))
    return output


def main():
    torch.set_num_threads(3)
    if REPORT.exists() or SCORES.exists():
        raise FileExistsError("preserve the existing prospective evidence")
    path = AMENDMENT.relative_to(fit.ROOT).as_posix()
    if fit.command("show", "HEAD:" + path) != AMENDMENT.read_bytes().replace(b"\r\n", b"\n"):
        raise ValueError("commit the prospective availability amendment before scoring")
    lock_checksum = confirm.verify_lock()
    cohort, release = load_available()
    jittered = reference.jitter(cohort["windows"], fit.RELEASE_JITTER)
    chart, prior, prefix = reference.restore_calibration(
        torch.load(fit.OUTPUT / "calibration.pt", map_location="cpu", weights_only=True))
    prior, prefix = prior.double().eval(), prefix.double().eval()
    with torch.no_grad():
        physical, corrections = chart.forward(jittered.double())
    registered = {(row["budget"], row["name"], row["seed"]): row for row in fit.rows()}
    if set(registered) != fit.expected_keys():
        raise ValueError("registered fit keys changed")
    checkpoints = json.loads((fit.OUTPUT / "lock.json").read_text(encoding="utf-8"))["checkpoints"]
    scores, audits = {}, {}
    for budget in fit.BUDGETS:
        for name in fit.MODELS:
            seed_scores = []
            for seed in fit.SEEDS:
                row = registered[budget, name, seed]
                if checkpoints[row["local_checkpoint"]] != row["checkpoint_sha256"]:
                    raise ValueError("registered checkpoint mapping changed")
                score, audit = confirm.score_release(cohort, chart, prior, prefix, row, physical,
                                                     corrections, jittered.double())
                seed_scores.append(score)
                audits[row["local_checkpoint"]] = audit
            scores[budget, name] = np.asarray(seed_scores)
    arrays = {f"{budget}__{name}": values for (budget, name), values in scores.items()}
    np.savez_compressed(SCORES, **arrays, station=cohort["stations"], utc=cohort["starts_utc"].astype(str))
    report = {"lock_sha256_lf": lock_checksum, "archive": release, "scores_sha256": file_sha256(SCORES),
              "availability_amendment_sha256_lf": file_sha256(AMENDMENT),
              "raw_windows_sha256_le_f32": _array_sha256(cohort["windows"].numpy(), "<f4"),
              "jittered_windows_sha256_le_f32": _array_sha256(jittered.numpy(), "<f4"),
              "adjudication": contrasts(scores, cohort), "checkpoint_audits": audits}
    reference.write(REPORT, report)


if __name__ == "__main__":
    main()
