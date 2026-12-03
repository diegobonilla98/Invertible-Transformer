import hashlib
import io
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from experiments import cross_site_prsa_data as data
from experiments import cross_site_prsa_fit as study
from experiments import cross_site_prsa_release as release


LOCK = study.OUTPUT / "confirmation_lock.json"
RESULT = study.OUTPUT / "confirmation.json"
LOSSES = study.OUTPUT / "confirmation_log_densities.npz"
DEV_AUDIT = study.OUTPUT / "physical_score_audit.json"
CLAIM = study.ROOT / "tmp" / "cross_site_prsa_confirmation" / "attempt.json"
DEVELOPMENT = ("config.json", "capture_audit.json", "runs.jsonl", "transfer_128.json", "summary_64.json", "summary_128.json",
               "physical_score_audit.json")
REQUIRED_SOURCE = ("cross_site_prsa_data.py", "cross_site_prsa_fit.py", "cross_site_prsa_release.py",
                   "cross_site_prsa_confirmation.py", "cross_site_prsa_replay.py")
SCHEMA = "cross_site_prsa_confirmation_v1"
MIN_SITE_WINDOWS = 24
MIN_MONTHS = 10
STATE_TOLERANCE = 2e-4
LOGDET_TOLERANCE = 1e-2
DEVELOPMENT_NLL_TOLERANCE = 2e-5


def git(command, input_data=None):
    return subprocess.run(("git", *command), cwd=study.ROOT, input=input_data, check=True, capture_output=True).stdout


def relative(path):
    return Path(path).resolve().relative_to(study.ROOT).as_posix()


def sha(content):
    return hashlib.sha256(content).hexdigest()


def normalized(content):
    return content.replace(b"\r\n", b"\n")


def text_hashes_from_git(commit, paths):
    ordered = sorted(paths)
    if any("\n" in path or "\r" in path for path in ordered):
        raise ValueError("the source lock cannot represent newline-bearing paths")
    requested = "".join(f"{commit}:{path}\n" for path in ordered).encode("utf-8")
    reply = io.BytesIO(git(("cat-file", "--batch"), requested))
    result = {}
    for path in ordered:
        header = reply.readline().split()
        if len(header) != 3 or header[1] != b"blob":
            raise ValueError(f"{path}: missing fitted Git blob")
        count = int(header[2])
        body = reply.read(count)
        if len(body) != count or reply.read(1) != b"\n":
            raise ValueError(f"{path}: incomplete fitted Git blob")
        result[path] = sha(normalized(body))
    if reply.read(1):
        raise ValueError("unexpected data after the fitted Git blobs")
    return result


def require_worktree(hashes, text):
    values = {}
    for path in sorted(hashes):
        body = (study.ROOT / path).read_bytes()
        values[path] = sha(normalized(body) if text else body)
    if values != hashes:
        raise ValueError("the checkout or local binary files differ from their prospective lock")


def expected_keys():
    return {(budget, name, seed) for budget in study.BUDGETS for name in study.MODELS for seed in study.SEEDS}


def checkpoint_name(budget, name, seed):
    return f"{budget}_{name}_{seed}.pt"


def required_paths(commit):
    entries = git(("ls-tree", "-r", "--name-only", commit, "--", "src", "experiments")).decode("utf-8").splitlines()
    sources = {path for path in entries if path.endswith(".py")}
    if not {f"experiments/{name}" for name in REQUIRED_SOURCE} <= sources:
        raise ValueError("the prospective sources must be tracked in the fitted source commit")
    receipts = {relative(study.OUTPUT / name) for name in DEVELOPMENT} | {relative(study.AUDIT), relative(data.OUTPUT),
                                                                           relative(study.PROTOCOL)}
    checkpoints = {relative(study.OUTPUT / checkpoint_name(*key)) for key in expected_keys()}
    return {"sources": sources, "receipts": receipts, "checkpoints": checkpoints,
            "calibrations": {relative(study.OUTPUT / "calibration.pt")}}


def design():
    return release.release_scope() | {"schema": SCHEMA, "candidate": study.MODEL, "primary_references": list(study.PRIMARY),
                                      "secondary_references": list(study.SECONDARY), "seeds": list(study.SEEDS),
                                      "budgets": list(study.BUDGETS), "features": study.FEATURES, "margin": study.MARGIN,
                                      "minimum_site_windows": MIN_SITE_WINDOWS, "minimum_occupied_months": MIN_MONTHS,
                                      "state_tolerance": STATE_TOLERANCE, "logdet_tolerance": LOGDET_TOLERANCE,
                                      "bootstrap_seed": study.BOOTSTRAP_SEED, "bootstrap_draws": study.BOOTSTRAP_DRAWS}


def checked_archive():
    config = json.loads((study.OUTPUT / "config.json").read_text(encoding="utf-8"))
    if any(config.get(name) != value for name, value in study.source_evidence().items()):
        raise ValueError("the completed fit configuration has changed")
    receipt = json.loads(data.OUTPUT.read_text(encoding="utf-8"))
    rows_by_length = {data.LENGTHS[0]: study.archive_rows(study.OUTPUT / "runs.jsonl"),
                      data.LENGTHS[1]: json.loads((study.OUTPUT / "transfer_128.json").read_text(encoding="utf-8"))}
    for length, rows in rows_by_length.items():
        eligible = sum(receipt["results"][str(length)]["cells"][cell]["eligible_windows"] for cell in study.CELLS)
        keys = {(row["budget"], row["name"], row["seed"]) for row in rows}
        if keys != expected_keys() or len(keys) != len(rows):
            raise ValueError(f"{length}: the development archive needs all unique registered runs")
        for row in rows:
            budget, name, seed = row["budget"], row["name"], row["seed"]
            status = row["validation"]
            elapsed = row["training_seconds"]
            correct_budget = row["updates"] == study.UPDATES if budget == "updates" else elapsed >= study.WALL_SECONDS
            scores = np.asarray(status["window_losses"])
            if (not correct_budget or row["updates"] <= 0 or not np.isfinite(elapsed)
                    or not np.isfinite(row["training_loss"]) or row["local_checkpoint"] != checkpoint_name(budget, name, seed)
                    or scores.shape != (eligible,) or not np.isfinite(scores).all()
                    or not status["state_closure_max"] < STATE_TOLERANCE
                    or not status["logdet_closure_max"] < LOGDET_TOLERANCE):
                raise ValueError(f"{length}: invalid fitted result for {budget}, {name}, {seed}")
    capture = json.loads((study.OUTPUT / "capture_audit.json").read_text(encoding="utf-8"))
    if set(capture) != set(study.MODELS) or any(set(row) != {"loss_max", "state_max", "logdet_max"}
                                                or not all(0 <= item < 2e-4 for item in row.values())
                                                for row in capture.values()):
        raise ValueError("every model must have finite eager/capture parity")
    return rows_by_length


def finite_calibration():
    path = study.OUTPUT / "calibration.pt"
    saved = torch.load(path, map_location="cpu", weights_only=True)
    fresh = study.fit_calibration(data.load_development(data.LENGTHS[0])["train"]["windows"])
    if set(saved) != set(fresh) or any(set(saved[key]) != set(fresh[key]) for key in fresh):
        raise ValueError("stored calibration has the wrong structure")
    for key in fresh:
        for name, reference in fresh[key].items():
            observed = saved[key][name]
            if not torch.allclose(observed, reference, rtol=5e-10, atol=5e-12):
                raise ValueError(f"saved calibration does not reproduce from training: {key}/{name}")
    return saved


def freeze():
    if any(path.exists() for path in (LOCK, CLAIM, RESULT, LOSSES)):
        raise FileExistsError("a lock, prospective attempt or result already exists")
    checked_archive()
    names = {checkpoint_name(*key) for key in expected_keys()}
    audit = json.loads(DEV_AUDIT.read_text(encoding="utf-8"))
    if (set(audit) != set(map(str, data.LENGTHS)) or any(set(cells) != names for cells in audit.values())
            or any(not 0 <= row["physical_score_gap"] < DEVELOPMENT_NLL_TOLERANCE or not row["closure_pass"]
                   for cells in audit.values() for row in cells.values())):
        raise ValueError("the independent CPU development audit is missing, incomplete or outside tolerance")
    finite_calibration()
    for key in expected_keys():
        path = study.OUTPUT / checkpoint_name(*key)
        state = torch.load(path, map_location="cpu", weights_only=True)
        if not state or not all(value.isfinite().all() for value in state.values()):
            raise ValueError(f"invalid model state {path.name}")
        study.build(key[1]).load_state_dict(state)
    commit = git(("rev-parse", "HEAD")).decode("ascii").strip()
    paths = required_paths(commit)
    source_hashes = {kind: text_hashes_from_git(commit, paths[kind]) for kind in ("sources", "receipts")}
    for values in source_hashes.values():
        require_worktree(values, text=True)
    binaries = {kind: {path: sha((study.ROOT / path).read_bytes()) for path in sorted(paths[kind])}
                for kind in ("checkpoints", "calibrations")}
    record = design() | {"source_commit": commit, "eligibility_sha256": sha(data.OUTPUT.read_bytes()),
                         **source_hashes, **binaries}
    study.write(LOCK, record)
    print(LOCK, flush=True)


def verify_lock():
    archived = git(("show", f"HEAD:{relative(LOCK)}"))
    if normalized(archived) != normalized(LOCK.read_bytes()):
        raise ValueError("the working lock differs from the committed lock")
    value = json.loads(archived)
    if any(value.get(key) != expected for key, expected in design().items()):
        raise ValueError("the committed lock is missing or changes the prospective design")
    commit = git(("log", "-1", "--format=%H", "--", relative(LOCK))).decode("ascii").strip()
    source = value["source_commit"]
    if source == commit:
        raise ValueError("an earlier fitted source commit is required before prospective release")
    git(("merge-base", "--is-ancestor", source, commit))
    for kind, expected in required_paths(source).items():
        manifest = value.get(kind)
        if not isinstance(manifest, dict) or set(manifest) != expected:
            raise ValueError(f"the committed lock lacks the complete registered {kind}")
        text = kind in ("sources", "receipts")
        if text and manifest != text_hashes_from_git(source, expected):
            raise ValueError(f"the locked {kind} do not match the fitted Git blobs")
        require_worktree(manifest, text=text)
    if value.get("eligibility_sha256") != sha(data.OUTPUT.read_bytes()):
        raise ValueError("the raw eligibility receipt differs from the committed lock")
    return value | {"lock_commit": commit, "lock_sha256": sha(normalized(archived))}


def array_sha(values):
    return sha(np.ascontiguousarray(values, dtype="<f8").tobytes())


def load_state(path, expected=None):
    payload = path.read_bytes()
    if expected is not None and sha(payload) != expected:
        raise ValueError(f"{path.name}: bytes read for evaluation differ from the committed lock")
    return torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)


class PhysicalScore:
    def __init__(self, path, arm, chart, prior, device, expected_checkpoint_sha=None):
        self.chart, self.prior, self.device = chart, prior, device
        self.model = study.build(arm).to(device).eval()
        self.model.load_state_dict(load_state(path, expected_checkpoint_sha))

    def encode(self, physical):
        u, ld = self.chart.forward(physical)
        z, adjustment = self.model.inverse(u.to(device=self.device, dtype=torch.float32))
        return z, ld + adjustment.cpu().double()

    def decode(self, latent):
        u, ld = self.model(latent)
        x, correction = self.chart.inverse(u.cpu())
        return x, ld.cpu().double() + correction

    def score(self, physical):
        encoded, correction = self.encode(physical)
        return self.prior.log_density(encoded).cpu().double() + correction

    def closure(self, physical):
        latent, a = self.encode(physical)
        reconstructed, b = self.decode(latent)
        generator = torch.Generator(device=self.device).manual_seed(24919)
        independent = self.prior.sample(len(physical), physical.shape[-2], study.FEATURES, generator=generator)
        reverse, c = self.decode(independent)
        inverse, d = self.encode(reverse)
        values = {"physical_relative": float(((reconstructed - physical).abs() / (1 + physical.abs())).max()),
                  "latent_absolute": float((inverse - independent).abs().max()),
                  "physical_logdet": float((a + b).abs().max()), "latent_logdet": float((c + d).abs().max())}
        if not np.isfinite(list(values.values())).all():
            raise FloatingPointError("the physical scorer produced a nonfinite closure check")
        return values | {"closure_pass": max(values["physical_relative"], values["latent_absolute"]) < STATE_TOLERANCE
                         and max(values["physical_logdet"], values["latent_logdet"]) < LOGDET_TOLERANCE}


def spaced_windows(cohort, limit=24):
    _, first, counts = np.unique(cohort["start"], return_index=True, return_counts=True)
    chosen = np.linspace(0, len(first) - 1, min(len(first), limit), dtype=np.int64)
    return first[chosen] + (11 + 17 * np.arange(len(chosen))) % counts[chosen]


@torch.no_grad()
def audit_development():
    torch.set_num_threads(2)
    archive = checked_archive()
    saved = torch.load(study.OUTPUT / "calibration.pt", map_location="cpu", weights_only=True)
    chart, prior = study.restore_calibration(saved)
    prior = prior.float()
    report = {}
    for length, rows in archive.items():
        cohorts = data.load_development(length)
        raw = torch.cat([data.jitter(cohorts[cell]["windows"], data.DEVELOPMENT_JITTER_SEED) for cell in study.CELLS])
        selected, checks, offset = [], [], 0
        for cell in study.CELLS:
            cohort = cohorts[cell]
            selected.extend((spaced_windows(cohort, 48) + offset).tolist())
            checks.extend((spaced_windows(cohort) + offset).tolist())
            offset += len(cohort["windows"])
        report[str(length)] = {}
        for row in rows:
            file = row["local_checkpoint"]
            scorer = PhysicalScore(study.OUTPUT / file, row["name"], chart, prior, "cpu")
            observed = -scorer.score(raw[selected]).numpy() / (length * study.FEATURES)
            expected = np.asarray(row["validation"]["window_losses"])[selected]
            gap = float(np.max(np.abs(observed - expected)))
            closure = scorer.closure(raw[checks])
            if not gap < DEVELOPMENT_NLL_TOLERANCE or not closure["closure_pass"]:
                raise FloatingPointError((length, file, gap, closure))
            report[str(length)][file] = {"physical_score_gap": gap, "score_samples": len(selected),
                                         "closure_samples": len(checks), **closure}
    study.write(DEV_AUDIT, report)
    print(DEV_AUDIT, flush=True)


def score_key(length, cell, budget, name, seed):
    return f"{length}__{cell}__{budget}__{name}__{seed}"


@torch.no_grad()
def evaluate(cohort, cell, length, chart, prior, device, checkpoint_hashes):
    raw = data.jitter(cohort["windows"], data.FUTURE_JITTER_SEEDS[cell])
    selected = spaced_windows(cohort)
    metadata = {"start": cohort["start"].astype(str).tolist(), "station": cohort["station"].tolist(),
                "months": cohort["months"].tolist(), "closure_positions": selected.tolist(),
                "jitter_seed": data.FUTURE_JITTER_SEEDS[cell], "raw_sha256_le_f64": array_sha(cohort["windows"].numpy()),
                "jittered_sha256_le_f64": array_sha(raw.numpy())}
    if not len(raw):
        return {"metadata": metadata, "summaries": {}, "closures": {}, "log_density_hashes": {}}, {}
    values, summaries, closures = {}, {}, {}
    for budget in study.BUDGETS:
        by_arm = {}
        for name in study.MODELS:
            arm = []
            for seed in study.SEEDS:
                path = study.OUTPUT / checkpoint_name(budget, name, seed)
                scorer = PhysicalScore(path, name, chart, prior, device, checkpoint_hashes[relative(path)])
                physical = torch.cat([scorer.score(batch) for batch in raw.split(study.BATCH)]).numpy()
                if physical.shape != (len(raw),) or not np.isfinite(physical).all():
                    raise FloatingPointError((cell, length, name, seed))
                key = score_key(length, cell, budget, name, seed)
                closures[key] = scorer.closure(raw[selected])
                values[key] = physical
                arm.append(-physical / (length * study.FEATURES))
            by_arm[name] = np.stack(arm)
        summaries[budget] = study.compare_cell(by_arm, cohort)
    return {"metadata": metadata, "summaries": summaries, "closures": closures,
            "log_density_hashes": {key: array_sha(value) for key, value in values.items()}}, values


def decide(results):
    primary = results[str(data.LENGTHS[0])]["cells"]["future_unseen"]
    sites = np.asarray(primary["metadata"]["station"])
    counts = {site: int((sites == site).sum()) for site in data.RESERVE_SITES}
    occupied_months = len(set(primary["metadata"]["months"]))
    coverage = min(counts.values()) >= MIN_SITE_WINDOWS and occupied_months >= MIN_MONTHS
    valid_numerics = bool(primary["closures"]) and all(row["closure_pass"] for row in primary["closures"].values())
    comparisons = {budget: {reference: primary["summaries"][budget]["comparisons"][reference]["one_sided_95_upper"] < study.MARGIN
                            for reference in study.PRIMARY} for budget in primary["summaries"]}
    return {"coverage_pass": coverage, "closure_pass": valid_numerics, "site_window_counts": counts,
            "occupied_months": occupied_months, "primary_margin_checks": comparisons,
            "passes_all_primary": coverage and valid_numerics and len(comparisons) == len(study.BUDGETS)
            and all(all(row.values()) for row in comparisons.values())}


def confirm():
    if any(path.exists() for path in (RESULT, LOSSES, LOSSES.with_suffix(".npz.part"), CLAIM)):
        raise FileExistsError("the confirmation has already started or completed")
    locked = verify_lock()
    if not torch.cuda.is_available():
        raise RuntimeError("the registered prospective evaluation needs CUDA")
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    calibration = study.OUTPUT / "calibration.pt"
    state = load_state(calibration, locked["calibrations"][relative(calibration)])
    chart, prior = study.restore_calibration(state)
    device = "cuda"
    prior = prior.to(device=device, dtype=torch.float32)
    CLAIM.parent.mkdir(parents=True, exist_ok=True)
    with CLAIM.open("x", encoding="utf-8") as file:
        file.write(json.dumps({key: locked[key] for key in ("source_commit", "lock_commit", "lock_sha256")}) + "\n")
    results, bundled = {}, {}

    def current_lock():
        verified = verify_lock()
        if verified != locked:
            raise ValueError("the prospective lock changed after the evaluation claim")
        return verified

    for length in data.LENGTHS:
        cohorts, receipt = release.load_prospective(verify_lock=current_lock, length=length)
        profiles = {}
        for cell, cohort in cohorts.items():
            profiles[cell], arrays = evaluate(cohort, cell, length, chart, prior, device, locked["checkpoints"])
            bundled.update(arrays)
        results[str(length)] = {"cells": profiles, "receipt": receipt}
    pending = LOSSES.with_suffix(".npz.part")
    with pending.open("xb") as file:
        np.savez_compressed(file, **bundled)
    current_lock()
    pending.replace(LOSSES)
    study.write(RESULT, {"design": design(), "provenance": locked, "cuda": torch.version.cuda,
                         "torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(),
                         "log_density_archive": relative(LOSSES), "log_density_archive_sha256": sha(LOSSES.read_bytes()),
                         "lengths": results, "decision": decide(results)})
    print(RESULT, flush=True)
