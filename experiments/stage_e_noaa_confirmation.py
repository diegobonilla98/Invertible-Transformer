import hashlib
import json
import math
import subprocess
from concurrent.futures import ThreadPoolExecutor

import torch

from experiments import noaa_ndbc_data as data
from experiments import stage_e_noaa_wind as study
from experiments.noaa_ndbc_confirmation import evaluate_confirmation, file_sha256, prepare_confirmation
from experiments.stage_e_jena_odds_transformer import FrozenOddsFlow


LOCK = study.OUTPUT / "confirmation_lock.json"
RESULT = study.OUTPUT / "confirmation.json"
RESERVE_CACHE = data.CACHE / "confirmation"
CALIBRATION = study.OUTPUT / "calibration.pt"
DEVELOPMENT_FILES = ("config.json", "calibration.json", "capture_audit.json", "runs.jsonl", "summary.json",
                     "scoring_audit.json")


def git(*command):
    result = subprocess.run(("git", *command), cwd=study.ROOT, check=True, capture_output=True, encoding="utf-8")
    return result.stdout.strip()


def relative(path):
    return path.resolve().relative_to(study.ROOT).as_posix()


def file_hashes(paths):
    hashes = {}
    for path in sorted(paths):
        source = study.ROOT / path
        hashes[path] = (file_sha256(source) if source.suffix == ".pt" else
                        hashlib.sha256(source.read_text(encoding="utf-8").encode("utf-8")).hexdigest())
    return hashes


def checkpoints():
    rows = study.read_runs()
    keys = [(row["budget"], row["name"], row["seed"]) for row in rows]
    if len(keys) != len(set(keys)) or set(keys) != study.expected_keys():
        raise ValueError("the development evidence must contain all 30 distinct prescribed runs")
    result = {budget: {name: {} for name in study.MODELS} for budget in study.BUDGETS}
    for row in rows:
        budget, name, seed = row["budget"], row["name"], row["seed"]
        expected = f"{budget}_{name}_{seed}.pt"
        report = row["validation"]
        valid_budget = row["updates"] == 600 if budget == "updates" else row["training_seconds"] >= 8.0
        if (row["local_checkpoint"] != expected or not valid_budget or row["updates"] <= 0
                or not math.isfinite(row["training_loss"]) or len(report["window_losses"]) != 311
                or not all(math.isfinite(x) for x in report["window_losses"])
                or not report["state_closure_max"] < 2e-4 or not report["logdet_closure_max"] < 1e-2):
            raise ValueError(f"invalid development evidence for {expected}")
        file = study.OUTPUT / expected
        loaded = torch.load(file, map_location="cpu", weights_only=True)
        if not loaded or any(not value.isfinite().all() for value in loaded.values()):
            raise ValueError(f"invalid model state for {expected}")
        result[budget][name][str(seed)] = {"path": relative(file), "sha256": file_sha256(file)}
    config = json.loads((study.OUTPUT / "config.json").read_text(encoding="utf-8"))
    if config["eligibility_sha256"] != file_sha256(data.AUDIT) or config["protocol_sha256"] != file_sha256(study.PROTOCOL):
        raise ValueError("development configuration disagrees with the initial protocol and archive receipt")
    audits = json.loads((study.OUTPUT / "capture_audit.json").read_text(encoding="utf-8"))
    if set(audits) != set(study.MODELS) or any(
        not max(report.values()) < 2e-4 for report in audits.values()
    ):
        raise ValueError("all five CUDA update-parity checks must pass before reserve access")
    return result


def freeze():
    if LOCK.exists() or RESULT.exists():
        raise FileExistsError("a study lock or confirmation result already exists")
    if RESERVE_CACHE.exists():
        raise FileExistsError("the confirmation cache must be absent at the prospective freeze")
    source = {path for path in git("ls-files", "src", "experiments").splitlines() if path.endswith(".py")}
    receipt = {relative(study.OUTPUT / name) for name in DEVELOPMENT_FILES}
    receipt.update((relative(data.AUDIT), relative(study.PROTOCOL)))
    tracked = set(git("ls-files").splitlines())
    changed = set(git("diff", "--name-only", "HEAD").splitlines())
    if (not receipt <= tracked or (source | receipt) & changed or not {
        relative(study.ROOT / "experiments" / name) for name in (
            "stage_e_noaa_wind.py", "stage_e_noaa_confirmation.py", "noaa_ndbc_data.py", "noaa_ndbc_confirmation.py")
    } <= source):
        raise ValueError("commit the implementation and complete development evidence before freezing")
    record = {"source_commit": git("rev-parse", "HEAD"), "study": "noaa_ndbc_wind_v1",
              "candidate": study.CANDIDATE, "primary_references": list(study.PRIMARY),
              "secondary_references": list(study.SECONDARY), "criterion": "all four one-sided upper limits < 0.005",
              "reserve_stations": list(data.STATIONS), "reserve_years": list(data.RESERVED_YEARS),
              "confirmation_cache_absent_at_freeze": True,
              "calibration": {"path": relative(CALIBRATION), "sha256": file_sha256(CALIBRATION)},
              "text_hash_line_endings": "LF", "checkpoints": checkpoints(),
              "receipts": file_hashes(receipt), "sources": file_hashes(source)}
    study.write(LOCK, record)
    print(LOCK, flush=True)


def verify_lock():
    tracked = git("show", f"HEAD:{relative(LOCK)}")
    if tracked != LOCK.read_text(encoding="utf-8").strip():
        raise ValueError("the lock must be committed and match its current file exactly")
    record = json.loads(tracked)
    lock_commit = git("log", "-1", "--format=%H", "--", relative(LOCK))
    subprocess.run(("git", "merge-base", "--is-ancestor", record["source_commit"], lock_commit),
                   cwd=study.ROOT, check=True)
    if record["source_commit"] == lock_commit:
        raise ValueError("frozen development evidence must precede the confirmation lock in git history")
    hashes = record["sources"] | record["receipts"]
    artifacts = [record["calibration"]]
    artifacts.extend(item for budget in record["checkpoints"].values() for group in budget.values() for item in group.values())
    hashes.update({item["path"]: item["sha256"] for item in artifacts})
    if hashes != file_hashes(hashes):
        raise ValueError("a frozen trained model, calibration, source or receipt has changed")
    return record, lock_commit


def _reserve_location(station, year):
    if station not in data.STATIONS or year not in data.RESERVED_YEARS:
        raise ValueError("invalid NOAA confirmation station or calendar year")
    return data._archive_location(station, year)


def _read_reserve(cache, station, year):
    return data._read_file(cache, year, *_reserve_location(station, year))


def _load_reserve():
    RESERVE_CACHE.mkdir(parents=True, exist_ok=True)
    archives = [_reserve_location(station, year) for station in data.STATIONS for year in data.RESERVED_YEARS]
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda item: data._download_file(RESERVE_CACHE, *item), archives))
    years = data.RESERVED_YEARS
    split, eligibility = data._load_cohorts(RESERVE_CACHE, {"confirmation": (years[0], years[-1] + 1)}, _read_reserve)
    return split["confirmation"], eligibility


class PhysicalFlow:
    def __init__(self, path, name, chart, density, prefix):
        model = study.build(name).to(study.DEVICE)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.flow = FrozenOddsFlow(prefix, model).eval()
        self.chart, self.density = chart, density

    def encode(self, physical):
        standardized, correction = self.chart.forward(physical)
        latent, increment = self.flow.inverse(standardized.float().to(study.DEVICE))
        return latent, increment.cpu().double() + correction

    def decode(self, latent):
        standardized, increment = self.flow(latent)
        physical, correction = self.chart.inverse(standardized.cpu().double())
        return physical, increment.cpu().double() + correction

    def __call__(self, physical):
        latent, increment = self.encode(physical)
        return self.density.log_density(latent).cpu().double() + increment

    @torch.no_grad()
    def closure(self, physical):
        latent, first = self.encode(physical)
        recovered, second = self.decode(latent)
        generator = torch.Generator(device=study.DEVICE).manual_seed(24919)
        prior = self.density.sample(len(physical), data.LENGTH, 2, generator=generator)
        generated, third = self.decode(prior)
        closed, fourth = self.encode(generated)
        report = {"observed_state_max_abs_m_s": float((recovered - physical).abs().max()),
                  "latent_state_max_abs": float((closed - prior).abs().max()),
                  "observed_logdet_max_abs": float((first + second).abs().max()),
                  "latent_logdet_max_abs": float((third + fourth).abs().max())}
        if not all(math.isfinite(x) for x in report.values()):
            raise FloatingPointError(report)
        return report


def build_scorers(calibration, checkpoints_for_budget):
    chart, density, prefix = study.restore_calibration(calibration)
    density, prefix = (module.to(device=study.DEVICE, dtype=torch.float32) for module in (density, prefix))
    return {name: {int(seed): PhysicalFlow(study.ROOT / model["path"], name, chart, density, prefix)
                   for seed, model in models.items()}
            for name, models in checkpoints_for_budget.items()}


@torch.no_grad()
def audit_development_scoring():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    cohorts, _ = data.load_development()
    held = study.jitter(cohorts["development"]["windows"], study.DEVELOPMENT_JITTER)
    calibration = torch.load(CALIBRATION, map_location="cpu", weights_only=True)
    models = checkpoints()
    rows = {(row["budget"], row["name"], row["seed"]): row for row in study.read_runs()}
    audit = {}
    for budget, model_rows in models.items():
        scorers = build_scorers(calibration, model_rows)
        audit[budget] = {}
        for name, seeds in scorers.items():
            for seed, flow in seeds.items():
                score = torch.cat([flow(batch) for batch in held.split(96)])
                expected = torch.tensor(rows[(budget, name, seed)]["validation"]["window_losses"], dtype=torch.float64)
                gap = float((-score / (2 * data.LENGTH) - expected).abs().max())
                if not gap < 2e-6:
                    raise FloatingPointError((budget, name, seed, gap))
                audit[budget][f"{name}_{seed}"] = {"max_abs_scoring_difference_nats_per_coord": gap,
                                                  **flow.closure(held[:24])}
    study.write(study.OUTPUT / "scoring_audit.json", audit)
    print(max(row["max_abs_scoring_difference_nats_per_coord"] for result in audit.values() for row in result.values()),
          flush=True)


def main():
    if RESULT.exists():
        raise FileExistsError("the confirmation has already been scored")
    record, commit = verify_lock()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    saved = torch.load(CALIBRATION, map_location="cpu", weights_only=True)
    cohort, eligibility = _load_reserve()
    jittered, _ = prepare_confirmation(cohort, jitter_seed=study.CONFIRMATION_JITTER)
    provenance = {"source_commit": record["source_commit"], "lock_commit": commit,
                  "lock_sha256": file_sha256(LOCK), "calibration_sha256": record["calibration"]["sha256"]}
    results = {}
    for budget in study.BUDGETS:
        artifacts = record["checkpoints"][budget]
        scorers = build_scorers(saved, artifacts)
        result = evaluate_confirmation(cohort, scorers, candidate=study.CANDIDATE, references=study.PRIMARY,
                                       secondary=study.SECONDARY, jitter_seed=study.CONFIRMATION_JITTER,
                                       bootstrap_seed=study.BOOTSTRAP_SEED, bootstrap_draws=study.BOOTSTRAP_DRAWS,
                                       jitter_half_width=study.JITTER_HALF_WIDTH, noninferiority_margin=study.MARGIN,
                                       provenance=provenance | {"budget": budget, "checkpoints": artifacts})
        result["closure"] = {name: {seed: flow.closure(jittered[:24]) for seed, flow in models.items()}
                             for name, models in scorers.items()}
        print(budget, {name: result["overall"]["comparisons"][name]["one_sided_95_upper"]
                       for name in study.PRIMARY}, flush=True)
        results[budget] = result
    if results[study.BUDGETS[0]]["data_audit"] != results[study.BUDGETS[1]]["data_audit"]:
        raise ValueError("the budgets must share the exact same confirmation windows and perturbations")
    if results[study.BUDGETS[0]]["bootstrap"] != results[study.BUDGETS[1]]["bootstrap"]:
        raise ValueError("the budgets must share the exact same calendar-month resamples")
    completed = {"provenance": provenance, "eligibility": eligibility, "budgets": results,
                 "passes_all_primary": all(result["passes_primary"] for result in results.values())}
    study.write(RESULT, completed)
    print("NOAA confirmation", eligibility["eligible_totals"], completed["passes_all_primary"], flush=True)


if __name__ == "__main__":
    main()
