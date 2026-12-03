import hashlib
import json

import numpy as np


def ordered_keys(trial_ids, start_frames, fish_indices):
    arrays = tuple(np.asarray(column) for column in (trial_ids, start_frames, fish_indices))
    if any(column.ndim != 1 for column in arrays) or len({len(column) for column in arrays}) != 1:
        raise ValueError("the score order must contain equally sized trial, frame and fish vectors")
    trials = arrays[0].astype(str)
    if any(column.dtype.kind not in "iu" for column in arrays[1:]):
        raise ValueError("frame and fish keys must be integers")
    frames, fish = arrays[1:]
    keys = list(zip(trials.tolist(), frames.tolist(), fish.tolist(), strict=True))
    if len(set(keys)) != len(keys) or keys != sorted(keys):
        raise ValueError("nonunique or noncanonical trial/frame/fish score order")
    return keys


def score_order_hash(keys):
    serialized = json.dumps(keys, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


class TrialDesign:
    def __init__(self, trials, trial_definitions, bootstrap_seed, bootstrap_draws):
        names = np.asarray(trials).astype(str)
        if names.ndim != 1 or names.size == 0:
            raise ValueError("the trial design needs one trial identifier for each scored window")
        if bootstrap_draws < 1:
            raise ValueError("the trial design needs at least one bootstrap draw")
        self.trial_ids, self.rows = np.unique(names, return_inverse=True)
        self.windows_per_trial = np.bincount(self.rows)
        if set(self.trial_ids) != set(trial_definitions):
            raise ValueError("scored trial IDs differ from the frozen eligible trial metadata")
        strata = {}
        self.stratum_by_trial = []
        for index, name in enumerate(self.trial_ids):
            group, illumination = trial_definitions[name]
            if group not in (1, 2, 3) or illumination not in ("bright", "dark"):
                raise ValueError(f"unrecognized experimental conditions for {name}")
            self.stratum_by_trial.append((group, illumination))
            strata.setdefault((group, illumination), []).append(index)
        self.strata = {key: np.asarray(indices) for key, indices in sorted(strata.items())}
        self.bootstrap_seed = bootstrap_seed
        self.bootstrap_draws = bootstrap_draws
        rng = np.random.default_rng(bootstrap_seed)
        self.replicas = {
            key: indices[rng.integers(len(indices), size=(bootstrap_draws, len(indices)))]
            for key, indices in self.strata.items()
        }

    def means_per_trial(self, losses):
        scores = np.asarray(losses, dtype=np.float64)
        if scores.ndim != 2 or scores.shape[1] != len(self.rows) or scores.shape[0] == 0 or not np.isfinite(scores).all():
            raise ValueError("losses must have finite seed-by-window shape matching the trial design")
        averaged = scores.mean(axis=0)
        return np.bincount(self.rows, weights=averaged) / self.windows_per_trial

    def arm(self, losses):
        scores = self.means_per_trial(losses)
        return {
            "trial_mean": float(scores.mean()),
            "equal_stratum_mean": float(np.mean([scores[indices].mean() for indices in self.strata.values()])),
            "window_mean": float(np.mean(losses)),
            "by_trial": dict(zip(self.trial_ids.tolist(), scores.tolist(), strict=True)),
        }

    def contrast(self, first, second):
        first_array, second_array = np.asarray(first, dtype=np.float64), np.asarray(second, dtype=np.float64)
        if first_array.shape != second_array.shape:
            raise ValueError("the paired score tables must use the same seed and window dimensions")
        delta = self.means_per_trial(first_array - second_array)
        draws = np.column_stack([delta[indices].sum(axis=1) for indices in self.replicas.values()])
        per_stratum_count = np.asarray([len(indices) for indices in self.strata.values()])
        pooled = draws.sum(axis=1) / len(delta)
        balanced = (draws / per_stratum_count).mean(axis=1)
        cell_means = {key: float(delta[indices].mean()) for key, indices in self.strata.items()}
        held_out = {}
        for key, indices in self.strata.items():
            if len(indices) > 1:
                other = sum(value for cell, value in cell_means.items() if cell != key)
                for position in indices:
                    held_out[self.trial_ids[position]] = float((other + delta[indices[indices != position]].mean()) / len(cell_means))
        summary = {
            "trial_mean": float(delta.mean()),
            "trial_weighted_two_sided_95": np.quantile(pooled, [0.025, 0.975]).tolist(),
            "trial_weighted_one_sided_95_upper": float(np.quantile(pooled, 0.95)),
            "equal_stratum_mean": float(np.mean([delta[indices].mean() for indices in self.strata.values()])),
            "equal_stratum_two_sided_95": np.quantile(balanced, [0.025, 0.975]).tolist(),
            "equal_stratum_one_sided_95_upper": float(np.quantile(balanced, 0.95)),
            "by_stratum": {f"{group}/{light}": value for (group, light), value in cell_means.items()},
            "by_trial": dict(zip(self.trial_ids.tolist(), delta.tolist(), strict=True)),
            "leave_one_trial_out": held_out,
        }
        return summary

    def metadata(self):
        return {"trials": len(self.trial_ids), "windows": len(self.rows), "bootstrap_draws": self.bootstrap_draws,
                "bootstrap_seed": self.bootstrap_seed,
                "strata": {f"{group}/{light}": indices.size for (group, light), indices in self.strata.items()},
                "windows_per_trial": dict(zip(self.trial_ids.tolist(), self.windows_per_trial.tolist(), strict=True)),
                "bootstrap_unit": "whole trials sampled within group-size-by-illumination strata"}


def synthetic_fixture():
    group = {"a": (1, "bright"), "b": (1, "bright"), "c": (2, "dark")}
    names = np.array(["a", "a", "b", "c"])
    a = np.array([[0, 0, 2, 8], [2, 2, 4, 10]], dtype=np.float64)
    b = np.ones_like(a)
    design = TrialDesign(names, group, bootstrap_seed=153, bootstrap_draws=10000)
    result = design.contrast(a, b)
    golden_population = np.array([8 / 3, 10 / 3, 4])
    assert np.isclose(result["trial_mean"], 10 / 3)
    np.testing.assert_allclose(result["trial_weighted_two_sided_95"], golden_population[[0, -1]], rtol=0, atol=1e-14)
    assert result["trial_weighted_one_sided_95_upper"] == 4
    assert result["equal_stratum_mean"] == 4.5
    assert result["equal_stratum_two_sided_95"] == [4., 5.]
    assert result["equal_stratum_one_sided_95_upper"] == 5
    duplicated_windows = np.array([0] * 100 + [1] * 100 + [2, 3])
    duplicate = TrialDesign(names[duplicated_windows], group, bootstrap_seed=153, bootstrap_draws=10000)
    assert duplicate.contrast(a[:, duplicated_windows], b[:, duplicated_windows]) == result
    finite_receipt = design.metadata()
    finite_receipt["synthetic_trial_scores"] = result
    finite_receipt["synthetic_checks"] = {
        "exact_three_point_bootstrap_support": golden_population.tolist(),
        "duplication_of_a_single_trial_windows_leaves_all_statistics_unchanged": True,
        "window_mean_would_change_under_same_duplication": bool(
            not np.isclose((a - b).mean(), (a[:, duplicated_windows] - b[:, duplicated_windows]).mean())),
    }
    return finite_receipt


if __name__ == "__main__":
    print(json.dumps(synthetic_fixture(), indent=2, allow_nan=False), flush=True)
