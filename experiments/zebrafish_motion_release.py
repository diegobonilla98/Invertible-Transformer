import hashlib
import json

import numpy as np
import torch

from experiments import stage_e_monomial_noaa as git_state
from experiments import stage_e_noaa_wind as io
from experiments import zebrafish_motion_data as data
from experiments import zebrafish_motion_fit as fit
from experiments.noaa_ndbc_confirmation import _array_sha256, file_sha256


RESULT = fit.OUTPUT / "held_results.json"
SCORES = fit.OUTPUT / "held_scores.npz"
SEED, DRAWS = 94111, 10000
PRIMARY = ("pre_phase_minus_post_phase", "pre_phase_minus_pre_affine")


def canonical(path):
    return path.read_bytes().replace(b"\r\n", b"\n")


def verify_lock():
    lock_file = fit.OUTPUT / "lock.json"
    locked = canonical(lock_file)
    if git_state.command("show", "HEAD:" + lock_file.relative_to(fit.ROOT).as_posix()) != locked:
        raise ValueError("commit the model and trial lock before parsing held tracks")
    receipt = json.loads(locked)
    fit.verify_config(receipt["settings"])
    if receipt["manifest_sha256"] != file_sha256(data.MANIFEST):
        raise ValueError("the top-level allocation lock disagrees with the verified configuration")
    for name in receipt["checkpoints"]:
        if file_sha256(fit.OUTPUT / name) != receipt["checkpoints"][name]:
            raise ValueError(f"{name} changed after fitting")
    source = fit.ROOT / "experiments" / "zebrafish_motion_release.py"
    relative = source.relative_to(fit.ROOT).as_posix()
    fixed_source = git_state.command("show", receipt["source_commit"] + ":" + relative)
    if fixed_source != canonical(source):
        raise ValueError("the held scorer changed after lock")
    if hashlib.sha256(canonical(fit.OUTPUT / "runs.jsonl")).hexdigest() != receipt["recorded_source_sha256_lf"]:
        raise ValueError("the fitted checkpoint ledger changed")
    return receipt, hashlib.sha256(locked).hexdigest(), hashlib.sha256(fixed_source).hexdigest()


def trial_design(batch):
    names, first, indexes, sizes = np.unique(batch.trial_ids, return_index=True, return_inverse=True,
                                            return_counts=True)
    groups, light = batch.group_sizes[first], batch.illuminations[first]
    if not (np.array_equal(groups[indexes], batch.group_sizes) and np.array_equal(light[indexes], batch.illuminations)):
        raise ValueError("a trial spanned multiple strata")
    strata = sorted({(int(g), str(s)) for g, s in zip(groups, light, strict=True)})
    if len(strata) != 6:
        raise ValueError("the six strata must be represented")
    cell_trials = {(g, s): np.flatnonzero((groups == g) & (light == s)) for g, s in strata}
    random = np.random.default_rng(SEED)
    draws = {cell: members[random.integers(len(members), size=(DRAWS, len(members)))]
             for cell, members in cell_trials.items()}
    return names, indexes, sizes, cell_trials, draws


def cells_of(values, members):
    return {f"{g}/{s}": float(values[selected].mean()) for (g, s), selected in members.items()}


def observed(values, members):
    by_cell = cells_of(values, members)
    return {"equal_strata_mean": float(np.mean(list(by_cell.values()))), "trial_weighted_mean": float(values.mean()),
            "by_stratum": by_cell}


def paired_statistic(values, members, draws, trials):
    result = observed(values, members)
    point = result["equal_strata_mean"]
    bootstrap = np.asarray([values[sample].mean(axis=-1) for sample in draws.values()]).mean(axis=0)
    removed = {}
    for cell, selected in members.items():
        if len(selected) < 2:
            continue
        own = result["by_stratum"][f"{cell[0]}/{cell[1]}"]
        for excluded in selected:
            rest = selected[selected != excluded]
            removed[str(trials[excluded])] = float(point + (values[rest].mean() - own) / len(members))
    return {"candidate_minus_reference": point, "trial_weighted_mean": result["trial_weighted_mean"],
            "two_sided_95": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
            "one_sided_95_upper": float(np.quantile(bootstrap, 0.95)),
            "by_stratum": result["by_stratum"],
            "by_trial": dict(zip(trials.tolist(), values.tolist(), strict=True)),
            "leave_one_trial_out": removed}


def adjudicate(scores, batch):
    trials, indexes, sizes, members, draws = trial_design(batch)
    result = {"trials": len(trials), "trial_window_counts": dict(zip(trials.tolist(), sizes.tolist(), strict=True)),
              "by_cell_trial_counts": {f"{g}/{s}": len(i) for (g, s), i in members.items()}}
    for budget in fit.BUDGETS:
        averages = {}
        for name in (*fit.NAMES, "frozen"):
            per_window = scores[budget, name].mean(axis=0)
            averages[name] = np.bincount(indexes, weights=per_window, minlength=len(sizes)) / sizes
        deltas = {f"pre_phase_minus_{name}": averages["pre_phase"] - mean for name, mean in averages.items()
                  if name != "pre_phase"}
        deltas["post_phase_minus_frozen"] = averages["post_phase"] - averages["frozen"]
        deltas["post_temporal_minus_post_dense_spline"] = averages["post_temporal"] - averages["post_dense_spline"]
        result[budget] = {"nll": {name: observed(values, members) for name, values in averages.items()},
                          "paired": {key: paired_statistic(delta, members, draws, trials) for key, delta in deltas.items()}}
    result["pre_phase_joint_advantage"] = all(result["updates"]["paired"][name]["one_sided_95_upper"] < 0
                                               for name in PRIMARY)
    return result


def load_correction(model, row, lock):
    key = f"{row['budget']}/{row['name']}/{row['seed']}"
    filename = row["local_checkpoint"]
    if lock["updates_name_seed"][key] != filename or lock["checkpoints"][filename] != row["checkpoint_sha256"]:
        raise ValueError("checkpoint identities changed")
    model.correction.load_state_dict(torch.load(fit.OUTPUT / filename, map_location="cpu", weights_only=True))


def main():
    torch.set_num_threads(3)
    if RESULT.exists() or SCORES.exists():
        raise FileExistsError("preserve the existing held evaluation")
    receipt, lock_sha, scorer_sha = verify_lock()
    batch = data.load_split("held", lock_path=fit.OUTPUT / "lock.json")
    manifest = data.load_manifest()
    frozen_ids = {row["trial_id"] for row in manifest["trials"] if row["split"] == "held"}
    if set(batch.trial_ids) != frozen_ids:
        raise ValueError("the held trial set changed")
    physical = fit.jitter(batch.velocities, "held")
    bundle = fit.read_bundle()
    keys = {(r["budget"], r["name"], r["seed"]): r for r in fit.ledger()}
    if set(keys) != fit.expected_keys():
        raise ValueError("the fit key set changed")
    scores, audits = {}, {}
    for budget in fit.BUDGETS:
        for name in (*fit.NAMES, "frozen"):
            batches = []
            for seed in fit.SEEDS:
                model, prior = fit.build(name, seed, bundle)
                if name != "frozen":
                    load_correction(model, keys[budget, name, seed], receipt)
                record = fit.evaluate(model, prior, physical)
                batches.append(record.pop("window_losses"))
                audits[f"{budget}/{name}/{seed}"] = record
                print(budget, name, seed, record["mean_nll_nats_per_vector"], flush=True)
            scores[budget, name] = np.asarray(batches)
    np.savez_compressed(SCORES, **{f"{b}__{n}": x for (b, n), x in scores.items()}, trial=batch.trial_ids,
                        fish=batch.fish_indices, start_frame=batch.start_frames, group_size=batch.group_sizes,
                        illumination=batch.illuminations)
    source = {"archive": manifest["source"], "manifest_sha256": receipt["manifest_sha256"], "trial_quality": batch.quality}
    report = {"fit_lock_sha256": lock_sha, "scorer_sha256_lf": scorer_sha, "data": source,
              "windows": len(physical), "seed_order": list(fit.SEEDS), "score_archive_sha256": file_sha256(SCORES),
              "raw_velocity_sha256_le_f64": _array_sha256(batch.velocities, "<f8"),
              "jittered_velocity_sha256_le_f64": _array_sha256(physical.numpy(), "<f8"),
              "checkpoint_audits": audits, "adjudication": adjudicate(scores, batch)}
    io.write(RESULT, report)


if __name__ == "__main__":
    main()
