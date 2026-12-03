import gc
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from experiments import noaa_ndbc_data as data
from experiments import stage_e_noaa_wind as reference
from experiments.noaa_ndbc_confirmation import file_sha256
from experiments.stage_d_feature_backend import use_fused_feature_evaluator
from src.architectures.fit import SequenceFlow
from src.architectures.fused_quadratic_spline import fused_quadratic_spline
from src.architectures.spline_transport import SplineFeatureTransport
from src.candidates.monomial_fibre import MonomialFibreTransport


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(__file__).parent / "results" / "stage_e_monomial_noaa_v1"
PROTOCOL = ROOT / "research" / "monomial_noaa_protocol.md"
MODELS = ("monomial_joint", "monomial_radial", "monomial_angle", "monomial_axis",
          "signed_fused", "shared_dense_spline")
BUDGETS = ("updates", "wall_time")
SEEDS = (6411, 6421, 6439)
RELEASE = (2024, 2026)
RELEASE_JITTER = 48109
BOOTSTRAP_SEED = 48119
BOOTSTRAP_DRAWS = 10000
STAGE = "fit"


def build(name):
    if name not in MODELS:
        raise ValueError(f"unknown arm {name}")
    if not name.startswith("monomial_"):
        return reference.build(name)
    modes = {"monomial_joint": "joint", "monomial_radial": "radial", "monomial_angle": "angle",
             "monomial_axis": "joint"}
    levels = iter(range(4))

    def mixer():
        level = next(levels)
        return MonomialFibreTransport(mode=modes[name], value_kind="axis" if name.endswith("_axis") else "signed",
                                      shift=level % 2, reverse_roles=level >= 2,
                                      spline_builder=fused_quadratic_spline)

    def feature(width):
        return SplineFeatureTransport(width, bins=8, bound=4.0)

    return use_fused_feature_evaluator(SequenceFlow(2, mixer, 4, feature_factory=feature))


def command(*args):
    return subprocess.check_output(("git", "-C", str(ROOT), *args))


def source_paths():
    return sorted(command("ls-files", "-z", "--", "*.py").decode().split("\0")[:-1])


def source_hash(paths):
    digest = hashlib.sha256()
    for path in paths:
        blob = (ROOT / path).read_bytes().replace(b"\r\n", b"\n")
        digest.update(path.encode() + b"\0" + hashlib.sha256(blob).digest())
    return digest.hexdigest()


def expected_keys():
    return {(budget, name, seed) for budget in BUDGETS for name in MODELS for seed in SEEDS}


def rows():
    runs = OUTPUT / "runs.jsonl"
    return [json.loads(row) for row in runs.read_text(encoding="utf-8").splitlines()] if runs.exists() else []


def fit():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cohorts, receipt = data.load_development()
    if json.loads(json.dumps(receipt)) != json.loads(data.AUDIT.read_text(encoding="utf-8")):
        raise ValueError("the training and development archives have changed")
    settings = reference.runner.CONFIG
    expected = {"steps": 600, "seconds": 8.0, "batch": 96, "lr": 0.0025}
    if {key: settings[key] for key in expected} != expected:
        raise ValueError("optimizer configuration changed")
    calibration_file = OUTPUT / "calibration.pt"
    if not calibration_file.exists():
        starting_view = reference.jitter(cohorts["train"]["windows"], reference.TRAIN_JITTER[0])
        torch.save(reference.fit_calibration(starting_view), calibration_file)
    training, validation, correction, prior, prefix, calibration = reference.prepare(
        cohorts, torch.load(calibration_file, map_location="cpu", weights_only=True))
    paths = source_paths()
    config = reference.configuration(cohorts) | {
        "seeds": list(SEEDS), "models": list(MODELS), "protocol_sha256": file_sha256(PROTOCOL),
        "fit_python_paths": paths, "fit_python_sha256": source_hash(paths), "prospective_years": list(range(*RELEASE)),
        "confirm_jitter_seed": RELEASE_JITTER, "bootstrap_draws": BOOTSTRAP_DRAWS, "bootstrap_seed": BOOTSTRAP_SEED,
    }
    config.pop("margin")
    config_file = OUTPUT / "config.json"
    if config_file.exists() and json.loads(config_file.read_text(encoding="utf-8")) != config:
        raise ValueError("cannot resume with a different registered design")
    reference.write(config_file, config)
    reference.write(OUTPUT / "calibration.json", calibration)
    audit_file = OUTPUT / "capture_audit.json"
    if not audit_file.exists():
        reference.write(audit_file, {name: reference.runner.audit(name, training, prior, factory=build) for name in MODELS})
    runs = rows()
    seen = {(row["budget"], row["name"], row["seed"]) for row in runs}
    if len(seen) != len(runs) or not seen <= expected_keys():
        raise ValueError("duplicate or unregistered fitted runs")
    for seed in SEEDS:
        offset = seed % len(MODELS)
        for budget in BUDGETS:
            for name in MODELS[offset:] + MODELS[:offset]:
                if (budget, name, seed) in seen:
                    continue
                result = reference.runner.fit(name, budget, seed, training, validation, correction, prior, prefix,
                                              factory=build, output=OUTPUT)
                result["checkpoint_sha256"] = file_sha256(OUTPUT / result["local_checkpoint"])
                with (OUTPUT / "runs.jsonl").open("a", encoding="utf-8") as file:
                    file.write(json.dumps(result, allow_nan=False) + "\n")
                runs.append(result)
                print(seed, budget, name, result["updates"], result["validation"]["mean_nll_nats_per_coord"], flush=True)
                gc.collect()
                torch.cuda.empty_cache()
    if len(runs) != len(expected_keys()):
        raise ValueError("incomplete fit")
    months = cohorts["development"]["months"]
    reference.write(OUTPUT / "development_summary.json",
                    reference.runner.summarize(runs, months, calibration, MODELS, BUDGETS))


def lock():
    local_fit = rows()
    if len(local_fit) != len(expected_keys()) or {(r["budget"], r["name"], r["seed"]) for r in local_fit} != expected_keys():
        raise ValueError("complete all registered fits before locking them")
    config = json.loads((OUTPUT / "config.json").read_text(encoding="utf-8"))
    paths = config["fit_python_paths"]
    if source_hash(paths) != config["fit_python_sha256"] or file_sha256(PROTOCOL) != config["protocol_sha256"]:
        raise ValueError("development source changed since fitting")
    checkpoints = {row["local_checkpoint"]: row["checkpoint_sha256"] for row in local_fit}
    if any(file_sha256(OUTPUT / path) != digest for path, digest in checkpoints.items()):
        raise ValueError("a fit checkpoint changed")
    calibration = file_sha256(OUTPUT / "calibration.pt")
    record = {"source_commit": command("rev-parse", "HEAD").decode().strip(),
              "paths": paths, "source_sha256": source_hash(paths), "protocol_sha256": config["protocol_sha256"],
              "checkpoints": checkpoints, "calibration": calibration, "release_years": list(range(*RELEASE))}
    output = OUTPUT / "lock.json"
    if output.exists():
        raise FileExistsError(output)
    reference.write(output, record)


def main():
    if STAGE == "fit":
        fit()
    elif STAGE == "lock":
        lock()
    else:
        raise ValueError(STAGE)


if __name__ == "__main__":
    main()
