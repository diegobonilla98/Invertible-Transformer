import hashlib
import json
import subprocess

import numpy as np
import torch

from experiments import stage_e_uci_electricity as study
from experiments import uci_electricity_data as data
from experiments import uci_electricity_release as release
from experiments.stage_e_jena_odds_transformer import FrozenOddsFlow
from experiments.stage_e_noaa_confirmation import file_hashes, git, relative


LOCK = study.OUTPUT / "confirmation_lock.json"
RESULT = study.OUTPUT / "confirmation.json"
DEVELOPMENT = ("config.json", "capture_audit.json", "runs.jsonl", "transfer_64.jsonl",
               "calibration_128.json", "calibration_64.json", "summary_128.json", "summary_64.json", "scoring_audit.json")
EXPERIMENTS = ("uci_electricity_data.py", "uci_electricity_release.py", "stage_e_uci_electricity.py",
               "stage_e_uci_electricity_confirmation.py", "stage_e_noaa_wind.py", "stage_e_noaa_confirmation.py",
               "noaa_ndbc_data.py", "noaa_ndbc_confirmation.py", "stage_e_jena_haar_residual.py",
               "stage_e_jena_odds_transformer.py", "stage_e_jena_signed_radial.py", "stage_e_jena_temporal.py",
               "stage_e_jena_wind.py", "stage_d_feature_backend.py", "captured_flow_update.py",
               "jena_phase_after_odds_diagnostic.py", "jena_wind_dependency_decomposition.py")


def checked_runs():
    rows = study.read_runs(study.OUTPUT / "runs.jsonl")
    transfer = study.read_runs(study.OUTPUT / "transfer_64.jsonl")
    expected = {(budget, name, seed) for budget in study.BUDGETS for name in study.MODELS for seed in study.SEEDS}
    for count, group in ((4160, rows), (8512, transfer)):
        keys = {(row["budget"], row["name"], row["seed"]) for row in group}
        if keys != expected or len(keys) != len(group):
            raise ValueError("the electricity study needs 30 unique complete runs at each evaluation length")
        for row in group:
            budget, name, seed = row["budget"], row["name"], row["seed"]
            nll = row["validation"]
            budget_correct = row["updates"] == 600 if budget == "updates" else row["training_seconds"] >= 8.0
            if (not budget_correct or row["local_checkpoint"] != f"{budget}_{name}_{seed}.pt"
                    or len(nll["window_losses"]) != count or not np.isfinite(nll["window_losses"]).all()
                    or not nll["state_closure_max"] < 2e-4 or not nll["logdet_closure_max"] < 1e-2):
                raise ValueError(f"invalid development result for {budget} {name} {seed} at window count {count}")
    return rows


def expected_sources(commit):
    entries = {f"experiments/{name}" for name in EXPERIMENTS}
    entries.update(path for path in git("ls-tree", "-r", "--name-only", commit, "--", "src", "experiments").splitlines()
                   if path.endswith(".py"))
    return entries


def expected_receipts():
    return ({relative(study.OUTPUT / name) for name in DEVELOPMENT}
            | {relative(data.OUTPUT), relative(study.PROTOCOL), "research/uci_electricity_data_protocol.md"})


def expected_checkpoints():
    return {relative(study.OUTPUT / f"{budget}_{name}_{seed}.pt")
            for budget in study.BUDGETS for name in study.MODELS for seed in study.SEEDS}


def expected_calibrations():
    return {relative(study.OUTPUT / f"calibration_{length}.pt") for length in data.LENGTHS}


def design():
    return {"candidate": study.wind.CANDIDATE, "primary_references": list(study.wind.PRIMARY),
            "seeds": list(study.SEEDS), "budgets": list(study.BUDGETS),
            "primary_length": data.LENGTHS[0], "sensitivity_length": data.LENGTHS[1],
            "bootstrap_draws": study.BOOTSTRAP_DRAWS, "bootstrap_seed": study.BOOTSTRAP_SEED,
            "one_sided_upper_margin": study.MARGIN}


def freeze():
    if LOCK.exists() or RESULT.exists():
        raise FileExistsError("the electricity confirmation is already locked or scored")
    eligibility = study.study_source()
    rows = checked_runs()
    source_commit = git("rev-parse", "HEAD")
    sources, receipts = expected_sources(source_commit), expected_receipts()
    tracked = set(git("ls-files").splitlines())
    changed = set(git("diff", "--name-only", "HEAD").splitlines())
    if not (sources | receipts) <= tracked or (sources | receipts) & changed:
        raise ValueError("commit the development data receipts, complete run results and source before the lock")
    capture = json.loads((study.OUTPUT / "capture_audit.json").read_text(encoding="utf-8"))
    if set(capture) != set(study.MODELS) or any(not max(row.values()) < 2e-4 for row in capture.values()):
        raise ValueError("captured and eager optimizer parity must pass for all locked arms")
    config = json.loads((study.OUTPUT / "config.json").read_text(encoding="utf-8"))
    if (config["protocol_sha256"] != study.file_sha256(study.PROTOCOL)
            or config["data_sha256"] != study.file_sha256(data.OUTPUT)
            or config["panel_archive_sha256"] != eligibility["archive_sha256"]
            or config["settings"] != {"seeds": list(study.SEEDS), "models": list(study.MODELS),
                                      "budgets": list(study.BUDGETS)}):
        raise ValueError("fitted configuration disagrees with the initial protocol or the data receipt")
    scoring = json.loads((study.OUTPUT / "scoring_audit.json").read_text(encoding="utf-8"))
    names = {row["local_checkpoint"] for row in rows}
    if (set(scoring) != set(map(str, data.LENGTHS))
            or any(set(length_rows) != names for length_rows in scoring.values())
            or any(not np.isfinite(list(row.values())).all() or not row["sampled_scoring_max_abs_nats_per_coord"] < 2e-5
                   for length_rows in scoring.values() for row in length_rows.values())):
        raise ValueError("physical scoring replay must cover every model at both lengths")
    checkpoint_paths = [study.OUTPUT / row["local_checkpoint"] for row in rows]
    for file in checkpoint_paths:
        arrays = torch.load(file, map_location="cpu", weights_only=True)
        if not arrays or any(not value.isfinite().all() for value in arrays.values()):
            raise ValueError(f"invalid trained checkpoint {file.name}")
    record = {"source_commit": source_commit, **design(),
              "raw_held_lines_sha256": eligibility["partitions"]["confirmation"]["raw_line_sha256"],
              "checkpoints": file_hashes(relative(file) for file in checkpoint_paths),
              "calibrations": file_hashes(expected_calibrations()),
              "sources": file_hashes(sources), "receipts": file_hashes(receipts)}
    study.wind.write(LOCK, record)
    print(LOCK, flush=True)


def verify_lock():
    archived = git("show", f"HEAD:{relative(LOCK)}")
    if archived != LOCK.read_text(encoding="utf-8").strip():
        raise ValueError("committed electricity lock and local file disagree")
    record = json.loads(archived)
    commit = git("log", "-1", "--format=%H", "--", relative(LOCK))
    subprocess.run(("git", "merge-base", "--is-ancestor", record["source_commit"], commit),
                   cwd=study.ROOT, check=True)
    if record["source_commit"] == commit:
        raise ValueError("the fitted source commit must precede the release lock")
    required = {"sources": expected_sources(record["source_commit"]), "receipts": expected_receipts(),
                "checkpoints": expected_checkpoints(), "calibrations": expected_calibrations()}
    if any(record[key] != value for key, value in design().items()) or any(
        set(record[key]) != paths for key, paths in required.items()
    ):
        raise ValueError("the committed lock is missing part of the registered design")
    expected = record["sources"] | record["receipts"] | record["checkpoints"] | record["calibrations"]
    if expected != file_hashes(expected):
        raise ValueError("a trained checkpoint, fitted calibration, source or receipt differs from the release lock")
    receipt = json.loads(data.OUTPUT.read_text(encoding="utf-8"))
    if record["raw_held_lines_sha256"] != receipt["partitions"]["confirmation"]["raw_line_sha256"]:
        raise ValueError("the locked held digest disagrees with the original eligibility receipt")
    return record, commit


def bytes_digest(values, dtype):
    return hashlib.sha256(np.ascontiguousarray(values, dtype=dtype).tobytes()).hexdigest()


class PhysicalFlow:
    def __init__(self, path, arm, chart, prior, prefix, length):
        model = study.wind.build(arm).to(study.DEVICE).eval()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.flow = FrozenOddsFlow(prefix, model).eval()
        self.chart, self.prior, self.length = chart, prior, length

    def encode(self, physical):
        whitened, correction = self.chart.forward(physical)
        latent, increment = self.flow.inverse(whitened.to(device=study.DEVICE, dtype=torch.float32))
        return latent, increment.cpu().double() + correction

    def decode(self, latent):
        whitened, increment = self.flow(latent)
        physical, correction = self.chart.inverse(whitened.cpu().double())
        return physical, increment.cpu().double() + correction

    def score(self, physical):
        latent, increment = self.encode(physical)
        return self.prior.log_density(latent).cpu().double() + increment

    def audit(self, physical):
        latent, first = self.encode(physical)
        recovered, second = self.decode(latent)
        generator = torch.Generator(device=study.DEVICE).manual_seed(24919)
        prior = self.prior.sample(len(physical), self.length, 2, generator=generator)
        generated, third = self.decode(prior)
        reverse, fourth = self.encode(generated)
        result = {"observed_state_max_abs_kw": float((recovered - physical).abs().max()),
                  "observed_state_max_relative": float(((recovered - physical).abs() / (1 + physical.abs())).max()),
                  "latent_state_max_abs": float((reverse - prior).abs().max()),
                  "observed_logdet_max_abs": float((first + second).abs().max()),
                  "latent_logdet_max_abs": float((third + fourth).abs().max())}
        if not all(np.isfinite(v) for v in result.values()):
            raise FloatingPointError(result)
        return result


@torch.no_grad()
def audit_development_scoring():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    checked_runs()
    audit = {}
    for length in data.LENGTHS:
        cohort = data.load_development(length=length)["development"]
        rows = study.read_runs(study.OUTPUT / ("runs.jsonl" if length == data.LENGTHS[0] else f"transfer_{length}.jsonl"))
        raw = data.jitter(cohort, data.DEVELOPMENT_JITTER_SEED)
        chart, prior, prefix = study.restore_calibration(torch.load(study.OUTPUT / f"calibration_{length}.pt",
                                                                   map_location="cpu", weights_only=True))
        prior, prefix = (module.to(device=study.DEVICE, dtype=torch.float32) for module in (prior, prefix))
        reports = {}
        for row in rows:
            expected = np.asarray(row["validation"]["window_losses"])
            file = row["local_checkpoint"]
            scorer = PhysicalFlow(study.OUTPUT / file, row["name"], chart, prior, prefix, length)
            samples = np.linspace(0, len(raw) - 1, 120, dtype=np.int64)
            observed = -scorer.score(raw[samples]).numpy() / (2 * length)
            gap = float(np.max(np.abs(observed - expected[samples])))
            assert gap < 2e-5, (length, file, gap)
            reports[file] = {"sampled_scoring_max_abs_nats_per_coord": gap, **scorer.audit(raw[:24])}
        audit[str(length)] = reports
    study.wind.write(study.OUTPUT / "scoring_audit.json", audit)
    print("electricity physical scorer agrees on 120 windows per checkpoint and length", flush=True)


def sensitivity(scores, months):
    full_months = np.arange(np.datetime64(data.HOLD_FROM, "M"), np.datetime64(data.HOLD_UNTIL, "M"),
                           np.timedelta64(1, "M")).astype(str)
    ix = np.searchsorted(full_months, months)
    count = np.bincount(ix, minlength=len(full_months))
    generator = np.random.default_rng(study.BOOTSTRAP_SEED)
    block_count = (len(full_months) + 1) // 2
    starts = generator.integers(len(full_months), size=(study.BOOTSTRAP_DRAWS, block_count))
    blocks = np.stack((starts, (starts + 1) % len(full_months)), axis=-1).reshape(len(starts), -1)
    valid = count[blocks].sum(axis=-1) > 0
    scores = {name: np.stack(list(arms.values())).mean(axis=0) for name, arms in scores.items()}
    profiles = {}
    for name in (*study.wind.PRIMARY, *study.wind.SECONDARY):
        diff = scores[study.wind.CANDIDATE] - scores[name]
        totals = np.bincount(ix, weights=diff, minlength=len(full_months))
        block_values = totals[blocks[valid]].sum(axis=-1) / count[blocks[valid]].sum(axis=-1)
        occupied = np.flatnonzero(count)
        all_but_one = []
        for omit in occupied:
            survivors = occupied[occupied != omit]
            draws = generator.choice(survivors, size=(study.BOOTSTRAP_DRAWS, len(survivors)))
            upper = np.quantile(totals[draws].sum(axis=-1) / count[draws].sum(axis=-1), 0.95)
            all_but_one.append({"omitted_month": full_months[omit], "one_sided_95_upper": float(upper)})
        profiles[name] = {"two_month_circular_95_upper": float(np.quantile(block_values, 0.95)),
                          "two_month_circular_two_sided_95": np.quantile(block_values, (0.025, 0.975)).tolist(),
                          "leave_one_month_out": all_but_one}
    return profiles


@torch.no_grad()
def evaluate(cohort, length):
    raw = data.jitter(cohort, data.CONFIRMATION_JITTER_SEED)
    chart, prior, prefix = study.restore_calibration(torch.load(study.OUTPUT / f"calibration_{length}.pt",
                                                               map_location="cpu", weights_only=True))
    prior, prefix = (module.to(device=study.DEVICE, dtype=torch.float32) for module in (prior, prefix))
    _, first_in_block, block_sizes = np.unique(cohort["starts_local"], return_index=True, return_counts=True)
    selected = np.linspace(0, len(first_in_block) - 1, min(24, len(first_in_block)), dtype=np.int64)
    within_block = (23 + 17 * np.arange(len(selected))) % block_sizes[selected]
    spaced = first_in_block[selected] + within_block
    metadata = {"eligible_windows": len(raw), "distinct_time_blocks": len(first_in_block),
                "pair_ids": cohort["pair_ids"].tolist(), "civil_hour": cohort["starts_local"].astype(str).tolist(),
                "closure_window_positions": spaced.tolist(),
                "raw_windows_sha256_le_f32": bytes_digest(cohort["windows"].numpy(), "<f4"),
                "jittered_windows_sha256_le_f32": bytes_digest(raw.numpy(), "<f4")}
    arrays = {}
    summaries = {}
    for budget in study.BUDGETS:
        per_arm = {}
        closure = {}
        detail = {}
        for name in study.MODELS:
            per_arm[name], closure[name], detail[name] = {}, {}, {}
            for seed in study.SEEDS:
                scorer = PhysicalFlow(study.OUTPUT / f"{budget}_{name}_{seed}.pt", name, chart, prior, prefix, length)
                log_density = torch.cat([scorer.score(batch) for batch in raw.split(96)]).numpy()
                if log_density.shape != (len(raw),) or not np.isfinite(log_density).all():
                    raise FloatingPointError((length, budget, name, seed))
                diagnostic = scorer.audit(raw[spaced])
                diagnostic["meets_numerical_tolerances"] = (
                    max(diagnostic["observed_state_max_relative"], diagnostic["latent_state_max_abs"]) < 2e-4
                    and max(diagnostic["observed_logdet_max_abs"], diagnostic["latent_logdet_max_abs"]) < 1e-2)
                closure[name][seed] = diagnostic
                per_arm[name][seed] = -log_density / (2 * length)
                detail[name][seed] = bytes_digest(log_density, "<f8")
                arrays[f"{budget}_{name}_{seed}"] = per_arm[name][seed]
        with_intervals = study.summarize_scores(per_arm, cohort["months"])
        with_intervals["sensitivities"] = sensitivity(per_arm, cohort["months"])
        with_intervals["closure"] = closure
        with_intervals["physical_log_density_sha256_le_f64"] = detail
        with_intervals["primary_margin_checks"] = {name: with_intervals["comparisons"][name]["one_sided_95_upper"] < study.MARGIN
                                                   for name in study.wind.PRIMARY} if length == data.LENGTHS[0] else {}
        summaries[budget] = with_intervals
    return {"windows": metadata, "budgets": summaries}, arrays


def evaluate_length(length, commit):
    journal = study.ROOT / "tmp" / "electricity_confirmation" / commit / f"length_{length}.json"
    journal.parent.mkdir(parents=True, exist_ok=True)
    path = study.OUTPUT / f"confirmation_losses_{length}.npz"
    pending = path.with_suffix(".npz.part")
    if journal.exists():
        report = json.loads(journal.read_text(encoding="utf-8"))
        digest = report["per_window_scores_sha256"]
        if not path.exists() and pending.exists() and study.file_sha256(pending) == digest:
            pending.replace(path)
        if not path.exists() or study.file_sha256(path) != digest:
            raise ValueError(f"saved confirmation scores at length {length} do not match the journal")
        return report
    if path.exists():
        raise FileExistsError(f"confirmation scores at length {length} already exist")
    cohort, receipt = release.load_confirmation(verify_lock=verify_lock, length=length)
    scores, arrays = evaluate(cohort, length)
    with pending.open("wb") as file:
        np.savez_compressed(file, **arrays)
    report = scores | {"release_receipt": receipt, "per_window_scores": relative(path),
                       "per_window_scores_sha256": study.file_sha256(pending)}
    study.wind.write(journal, report)
    pending.replace(path)
    return report


def main():
    if RESULT.exists():
        raise FileExistsError("the registered electricity confirmation has been scored")
    record, commit = verify_lock()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    reports = {}
    for length in data.LENGTHS:
        report = evaluate_length(length, commit)
        reports[str(length)] = report
        print("electricity held year", length, report["windows"]["eligible_windows"],
              {budget: value["primary_margin_checks"] for budget, value in report["budgets"].items()}, flush=True)
    decisions = reports[str(data.LENGTHS[0])]["budgets"]
    study.wind.write(RESULT, {"source_commit": record["source_commit"], "lock_commit": commit,
                              "raw_held_lines_sha256": record["raw_held_lines_sha256"], "lengths": reports,
                              "noninferiority_margin": study.MARGIN,
                              "passes_all_primary": all(all(value["primary_margin_checks"].values())
                                                        for value in decisions.values())})


if __name__ == "__main__":
    main()
