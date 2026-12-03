import json

import numpy as np
import torch

from experiments import monomial_noaa_availability as availability
from experiments import monomial_noaa_confirmation as confirm
from experiments import noaa_ndbc_data as data
from experiments import stage_e_monomial_noaa as fit
from experiments import stage_e_noaa_wind as reference
from experiments.noaa_ndbc_confirmation import _array_sha256, file_sha256


REPORT = fit.OUTPUT / "confirmation_corrected_fp64.json"
SCORES = fit.OUTPUT / "confirmation_corrected_fp64_scores.npz"
AUDIT = fit.OUTPUT / "scoring_direction_audit.json"


def build_checkpoint(row, checksums):
    if checksums[row["local_checkpoint"]] != row["checkpoint_sha256"]:
        raise ValueError("the registered checkpoint mapping changed")
    model = fit.build(row["name"]).double().eval()
    state = torch.load(fit.OUTPUT / row["local_checkpoint"], map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model


@torch.no_grad()
def scores(model, prior, latent_input, fixed):
    losses = []
    for window, score_chart in zip(latent_input.split(24), fixed.split(24)):
        base_state, learned = model.inverse(window)
        losses.append(-(prior.log_density(base_state) + learned + score_chart) / (data.LENGTH * 2))
    return torch.cat(losses)


@torch.no_grad()
def physical_controls(model, chart, prefix, jittered):
    sample_data = jittered[:24]
    wind, ld1 = chart.forward(sample_data)
    state, ld2 = prefix(wind)
    latent, ld3 = model.inverse(state)
    recovered, ld4 = model(latent)
    state_back, ld5 = prefix.inverse(recovered)
    data_back, ld6 = chart.inverse(state_back)
    generator = torch.Generator(device="cpu").manual_seed(92041)
    sample_latent = torch.randn(latent.shape, dtype=torch.float64, generator=generator)
    model_sample, li1 = model(sample_latent)
    raw_sample, li2 = prefix.inverse(model_sample)
    wind_sample, li3 = chart.inverse(raw_sample)
    checked, li4 = chart.forward(wind_sample)
    checked, li5 = prefix(checked)
    latent_back, li6 = model.inverse(checked)
    record = {"max_physical_roundtrip_m_s": float((data_back - sample_data).abs().max()),
              "max_latent_roundtrip": float((latent_back - sample_latent).abs().max()),
              "max_data_logdet_closure": float((ld1 + ld2 + ld3 + ld4 + ld5 + ld6).abs().max()),
              "max_latent_logdet_closure": float((li1 + li2 + li3 + li4 + li5 + li6).abs().max())}
    if max(record.values()) >= 5e-8:
        raise FloatingPointError(record)
    return record


@torch.no_grad()
def prepare(chart, prefix, raw, jitter_seed):
    jittered = reference.jitter(raw, jitter_seed).double()
    state, chart_ld = chart.forward(jittered)
    prefix_state, prefix_ld = prefix(state)
    return jittered, prefix_state, chart_ld + prefix_ld


def main():
    torch.set_num_threads(3)
    if REPORT.exists() or SCORES.exists():
        raise FileExistsError("preserve the existing corrected evidence")
    checksum = confirm.verify_lock()
    failure_hash = file_sha256(availability.SCORES)
    failure_report = json.loads(availability.REPORT.read_text(encoding="utf-8"))
    if failure_hash != failure_report["scores_sha256"]:
        raise ValueError("the preserved failed score archive changed")
    chart, prior, prefix = reference.restore_calibration(
        torch.load(fit.OUTPUT / "calibration.pt", map_location="cpu", weights_only=True))
    prior, prefix = prior.double().eval(), prefix.double().eval()
    registered = {(row["budget"], row["name"], row["seed"]): row for row in fit.rows()}
    if set(registered) != fit.expected_keys():
        raise ValueError("registered fit keys changed")
    state_hashes = json.loads((fit.OUTPUT / "lock.json").read_text(encoding="utf-8"))["checkpoints"]
    cohorts, _ = data.load_development()
    dev_raw = cohorts["development"]["windows"]
    _, dev_state, dev_ld = prepare(chart, prefix, dev_raw, reference.DEVELOPMENT_JITTER)
    parity = {}
    for row in registered.values():
        model = build_checkpoint(row, state_hashes)
        dev_loss = scores(model, prior, dev_state, dev_ld)
        historical_loss = torch.tensor(row["validation"]["window_losses"], dtype=torch.float64)
        discrepancy = dev_loss - historical_loss
        parity[row["local_checkpoint"]] = {"max_per_window": float(discrepancy.abs().max()),
                                           "mean_score_gap": float(discrepancy.mean().abs())}
    worst = max(entry["max_per_window"] for entry in parity.values())
    if worst >= 5e-6:
        raise FloatingPointError(("FP32-development-scoring-parity", worst))
    reference.write(AUDIT, {"all_runs": parity, "max_per_window": worst, "scoring_direction": "learned model.inverse",
                            "preserved_invalid_score_sha256": failure_hash})
    print("FP64 to recorded FP32 development max per-window discrepancy", worst, flush=True)
    cohort, release = availability.load_available()
    jittered, states, corrections = prepare(chart, prefix, cohort["windows"], fit.RELEASE_JITTER)
    all_scores, audits = {}, {}
    for budget in fit.BUDGETS:
        for name in fit.MODELS:
            seed_scores = []
            for seed in fit.SEEDS:
                row = registered[budget, name, seed]
                model = build_checkpoint(row, state_hashes)
                loss = scores(model, prior, states, corrections)
                if not torch.isfinite(loss).all():
                    raise FloatingPointError((budget, name, seed))
                seed_scores.append(loss.numpy())
                audits[row["local_checkpoint"]] = physical_controls(model, chart, prefix, jittered) | {
                    "mean_nll_nats_per_coord": float(loss.mean())}
                print(budget, name, seed, float(loss.mean()), flush=True)
            all_scores[budget, name] = np.asarray(seed_scores)
    arrays = {f"{budget}__{name}": values for (budget, name), values in all_scores.items()}
    np.savez_compressed(SCORES, **arrays, station=cohort["stations"], utc=cohort["starts_utc"].astype(str))
    report = {"lock_sha256_lf": checksum, "archive": release, "scores_sha256": file_sha256(SCORES),
              "preserved_invalid_score_sha256": failure_hash, "direction_audit_sha256": file_sha256(AUDIT),
              "raw_windows_sha256_le_f32": _array_sha256(cohort["windows"].numpy(), "<f4"),
              "jittered_windows_sha256_le_f32": _array_sha256(jittered.float().numpy(), "<f4"),
              "adjudication": availability.contrasts(all_scores, cohort), "checkpoint_audits": audits}
    reference.write(REPORT, report)


if __name__ == "__main__":
    main()
