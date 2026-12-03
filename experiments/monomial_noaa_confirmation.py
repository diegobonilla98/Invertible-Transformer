import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from experiments import noaa_ndbc_data as data
from experiments import stage_e_monomial_noaa as fit
from experiments import stage_e_noaa_wind as reference
from experiments.noaa_ndbc_confirmation import _array_sha256, _intervals, file_sha256


def verify_lock():
    path = fit.OUTPUT / "lock.json"
    local = path.read_bytes().replace(b"\r\n", b"\n")
    tracked = fit.command("show", "HEAD:" + path.relative_to(fit.ROOT).as_posix())
    if local != tracked:
        raise ValueError("the pre-release receipt must be committed")
    record = json.loads(local)
    if record["release_years"] != list(range(*fit.RELEASE)):
        raise ValueError("release window changed after locking")
    if record["source_sha256"] != fit.source_hash(record["paths"]):
        raise ValueError("locked source changed")
    if record["protocol_sha256"] != file_sha256(fit.PROTOCOL):
        raise ValueError("locked protocol changed")
    archives = record["checkpoints"] | {"calibration.pt": record["calibration"]}
    if any(file_sha256(fit.OUTPUT / name) != checksum for name, checksum in archives.items()):
        raise ValueError("locked checkpoint archive changed")
    return hashlib.sha256(tracked).hexdigest()


def read_release():
    root = data.CACHE / "monomial_confirmation"
    root.mkdir(exist_ok=True)
    tasks = [data._archive_location(station, year) for station in data.STATIONS for year in range(*fit.RELEASE)]
    with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
        list(pool.map(lambda item: data._download_file(root, *item), tasks))

    def read_at(cache, station, year):
        return data._read_file(cache, year, *data._archive_location(station, year))

    cohorts, report = data._load_cohorts(root, {"confirmation": fit.RELEASE}, read_at)
    return cohorts["confirmation"], report


@torch.no_grad()
def score_release(cohort, chart, prior, prefix, row, physical, increments, jittered):
    model = fit.build(row["name"]).double().eval()
    state = torch.load(fit.OUTPUT / row["local_checkpoint"], map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    losses = []
    for window, correction in zip(physical.split(24), increments.split(24)):
        input_layer, prefix_ld = prefix(window)
        output, learned_ld = model(input_layer)
        nll = -(prior.log_density(output) + prefix_ld + learned_ld + correction) / (data.LENGTH * 2)
        losses.append(nll)
    losses = torch.cat(losses)
    generator = torch.Generator(device="cpu").manual_seed(92041)
    start = physical[:24]
    original, fixed_ld = prefix(start)
    latent, direct_ld = model(original)
    decoded, inverse_ld = model.inverse(latent)
    back, inverse_fixed_ld = prefix.inverse(decoded)
    wind, inverse_chart_ld = chart.inverse(back)
    sample = torch.randn(latent.shape, dtype=torch.float64, generator=generator)
    decoded_draw, latent_inverse_ld = model.inverse(sample)
    physical_draw, inverse_fixed_draw_ld = prefix.inverse(decoded_draw)
    wind_draw, inverse_chart_draw_ld = chart.inverse(physical_draw)
    input_draw, chart_draw_ld = chart.forward(wind_draw)
    model_draw, fixed_draw_ld = prefix(input_draw)
    replay_draw, latent_direct_ld = model(model_draw)
    record = {"mean_nll_nats_per_coord": float(losses.mean()),
              "max_physical_roundtrip_m_s": float((wind - jittered[:24]).abs().max()),
              "max_latent_roundtrip": float((replay_draw - sample).abs().max()),
              "max_data_logdet_closure": float((increments[:24] + fixed_ld + direct_ld + inverse_ld
                                               + inverse_fixed_ld + inverse_chart_ld).abs().max()),
              "max_latent_logdet_closure": float((latent_inverse_ld + inverse_fixed_draw_ld + inverse_chart_draw_ld
                                                 + chart_draw_ld + fixed_draw_ld + latent_direct_ld).abs().max())}
    if not torch.isfinite(losses).all() or max(value for name, value in record.items() if name.startswith("max_")) >= 5e-8:
        raise FloatingPointError((row["budget"], row["name"], row["seed"], record))
    print(row["budget"], row["name"], row["seed"], record["mean_nll_nats_per_coord"], flush=True)
    return losses.numpy(), record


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
                "by_station": {station: float(delta[cohort["stations"] == station].mean()) for station in data.STATIONS},
                "by_year": {str(year): float(delta[np.char.startswith(month_strings, str(year))].mean())
                            for year in range(*fit.RELEASE)},
            }
        output[budget] = {"nll": {name: float(value.mean()) for name, value in means.items()}, "paired": paired}
    output["joint_advantage_at_600_updates"] = all(output["updates"]["paired"][name]["one_sided_95_upper"] < 0
                                                    for name in ("monomial_radial", "monomial_angle"))
    return output


def main():
    torch.set_num_threads(3)
    result_file = fit.OUTPUT / "confirmation.json"
    archive_path = fit.OUTPUT / "confirmation_scores.npz"
    if result_file.exists() or archive_path.exists():
        raise FileExistsError("preserve the existing prospective evidence")
    lock_checksum = verify_lock()
    cohort, release = read_release()
    raw = cohort["windows"]
    jittered = reference.jitter(raw, fit.RELEASE_JITTER)
    chart, prior, prefix = reference.restore_calibration(
        torch.load(fit.OUTPUT / "calibration.pt", map_location="cpu", weights_only=True))
    prior, prefix = prior.double().eval(), prefix.double().eval()
    with torch.no_grad():
        physical, corrections = chart.forward(jittered.double())
    indexed = {(row["budget"], row["name"], row["seed"]): row for row in fit.rows()}
    if set(indexed) != fit.expected_keys():
        raise ValueError("registered fit keys changed")
    scores, audits = {}, {}
    for budget in fit.BUDGETS:
        for name in fit.MODELS:
            fit_scores = []
            for seed in fit.SEEDS:
                row = indexed[budget, name, seed]
                score, audit = score_release(cohort, chart, prior, prefix, row, physical, corrections, jittered.double())
                fit_scores.append(score)
                audits[row["local_checkpoint"]] = audit
            scores[budget, name] = np.asarray(fit_scores)
    arrays = {f"{budget}__{name}": values for (budget, name), values in scores.items()}
    np.savez_compressed(archive_path, **arrays, station=cohort["stations"], utc=cohort["starts_utc"].astype(str))
    report = {"lock_sha256_lf": lock_checksum, "archive": release, "scores_sha256": file_sha256(archive_path),
              "raw_windows_sha256_le_f32": _array_sha256(raw.numpy(), "<f4"),
              "jittered_windows_sha256_le_f32": _array_sha256(jittered.numpy(), "<f4"),
              "adjudication": contrasts(scores, cohort), "checkpoint_audits": audits}
    reference.write(result_file, report)


if __name__ == "__main__":
    main()
