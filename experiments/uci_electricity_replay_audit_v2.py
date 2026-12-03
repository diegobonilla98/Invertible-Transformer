import json
from unittest.mock import patch

import numpy as np

from experiments import uci_electricity_replay_audit as original


_NUMERIC_CLOSURE = original._closure_values
_TOLERANCE_FLAG = "meets_numerical_tolerances"
_PERCENTILES = (0, 10, 25, 50, 75, 90, 100)


def _closure_values(report, label):
    numeric = {}
    failures = []
    for arm, group in report.items():
        numeric[arm] = {}
        for seed, item in group.items():
            flag = item.get(_TOLERANCE_FLAG)
            original._require(type(flag) is bool, f"{label} {arm} {seed} closure flag")
            numeric[arm][seed] = {key: value for key, value in item.items() if key != _TOLERANCE_FLAG}
            recomputed = (max(item["observed_state_max_relative"], item["latent_state_max_abs"]) < 2e-4
                          and max(item["observed_logdet_max_abs"], item["latent_logdet_max_abs"]) < 1e-2)
            original._require(flag == recomputed, f"{label} {arm} {seed} tolerance calculation")
            if not flag:
                failures.append({"arm": arm, "seed": seed, **numeric[arm][seed]})
    return _NUMERIC_CLOSURE(numeric, label) | {
        "recorded_pass_count": sum(map(len, numeric.values())) - len(failures),
        "recorded_failure_cases": failures,
    }


def replay(record, archived_losses, *, expected_held_sha=original.PREFIT_RAW_HELD_SHA):
    with patch.object(original, "_closure_values", _closure_values):
        result = original.replay(record, archived_losses, expected_held_sha=expected_held_sha)
    for length in result["lengths"].values():
        for budget in length["budgets"].values():
            for contrast in budget["contrasts"].values():
                pairs = contrast["pair_heterogeneity"]
                values = np.asarray([entry["candidate_minus_reference"] for entry in pairs["by_pair"].values()
                                     if entry["candidate_minus_reference"] is not None])
                direction = np.sign(contrast["candidate_minus_reference"])
                pairs["pair_means_reversing_pooled_sign"] = int((np.sign(values) == -direction).sum()) if direction else None
                pairs["pair_point_means_above_pooled_ni_margin"] = int((values > original.MARGIN).sum())
                pairs["pair_mean_quantiles"] = dict(zip(map(str, _PERCENTILES), np.percentile(values, _PERCENTILES).tolist()))
    return result


def main():
    raw = original.SOURCE.read_bytes()
    payloads = {str(length): (original.ROOT / f"confirmation_losses_{length}.npz").read_bytes()
                for length in original.LENGTHS}
    audited = replay(json.loads(raw), payloads) | {"confirmation_json_sha256": original._sha(raw)}
    original.OUTPUT.write_text(json.dumps(audited, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print({"registered_passes_all_primary": audited["registered_passes_all_primary"],
           "windows_by_length": {key: item["windows"] for key, item in audited["lengths"].items()},
           "audit": str(original.OUTPUT)})


if __name__ == "__main__":
    main()
