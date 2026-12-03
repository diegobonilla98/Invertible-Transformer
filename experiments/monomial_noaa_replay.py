import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).parent / "results" / "stage_e_monomial_noaa_v1"
CHECK = ROOT / "independent_corrected_replay.json"
ARMS = ("monomial_radial", "monomial_angle", "monomial_axis", "signed_fused", "shared_dense_spline")
BUDGETS = ("updates", "wall_time")


def percentile(month_sum, month_n, sampled):
    sizes = month_n[sampled].sum(axis=1)
    observed = sizes > 0
    replicas = month_sum[sampled[observed]].sum(axis=1) / sizes[observed]
    return np.percentile(replicas, [2.5, 95, 97.5])


def main():
    if CHECK.exists():
        raise FileExistsError(CHECK)
    summary = json.loads((ROOT / "confirmation_corrected_fp64.json").read_text(encoding="utf-8"))
    archive_path = ROOT / "confirmation_corrected_fp64_scores.npz"
    checksum = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    assert checksum == summary["scores_sha256"]
    rng = np.random.default_rng(48119)
    draws = rng.integers(24, size=(10000, 24))
    circular_first = rng.integers(24, size=(10000, 12))
    circular_draws = np.stack((circular_first, (circular_first + 1) % 24), axis=-1).reshape(10000, 24)
    result = {}
    with np.load(archive_path) as archive:
        station = archive["station"]
        utc = archive["utc"].astype("datetime64[h]")
        assert np.isin(station, ("46013", "46026")).all()
        assert len(station) == len(set(zip(station.tolist(), utc.tolist()))) == 153
        assert np.array_equal(np.lexsort((station, utc)), np.arange(len(utc)))
        calendar = np.arange("2024-01", "2026-01", dtype="datetime64[M]")
        numbers = (utc.astype("datetime64[M]") - calendar[0]).astype(int)
        assert numbers.min() >= 0 and numbers.max() < 24
        month_n = np.asarray([np.count_nonzero(numbers == index) for index in range(24)])
        expected = summary["adjudication"]
        assert month_n.tolist() == list(expected["month_counts"].values())
        for budget in BUDGETS:
            result[budget] = {}
            joint = archive[f"{budget}__monomial_joint"]
            for name in ARMS:
                delta = (joint - archive[f"{budget}__{name}"]).mean(axis=0)
                monthly = np.asarray([delta[numbers == index].sum() for index in range(24)])
                registered = percentile(monthly, month_n, draws)
                old = expected[budget]["paired"][name]
                assert abs(float(delta.mean()) - old["candidate_minus_reference"]) < 1e-14
                assert np.max(np.abs(registered - [old["two_sided_95"][0], old["one_sided_95_upper"],
                                                  old["two_sided_95"][1]])) < 1e-14
                sensitivity = [(delta[numbers != index]).mean() for index in np.unique(numbers)]
                result[budget][name] = {
                    "paired_mean": float(delta.mean()), "replayed_025_95_975": registered.tolist(),
                    "two_month_block_025_95_975": percentile(monthly, month_n, circular_draws).tolist(),
                    "leave_one_occupied_month_mean_range": [float(min(sensitivity)), float(max(sensitivity))],
                }
    report = {"score_archive_sha256": checksum, "all_registered_intervals_replayed": True,
              "occupied_months": int(np.count_nonzero(month_n)), "contrasts": result}
    CHECK.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(CHECK)


if __name__ == "__main__":
    main()
