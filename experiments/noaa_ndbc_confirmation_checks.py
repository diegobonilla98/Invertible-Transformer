import numpy as np
import torch

from experiments.noaa_ndbc_confirmation import evaluate_confirmation, prepare_confirmation, summarize_confirmation
from experiments.noaa_ndbc_data import GRID_EPOCH, LENGTH


JITTER_SEED = 91243
BOOTSTRAP_SEED = 91307
BOOTSTRAP_DRAWS = 10000


def _grid_start(value):
    desired = np.datetime64(value, "h")
    offset = int((desired - GRID_EPOCH).astype(np.int64))
    return GRID_EPOCH + np.timedelta64(((offset + LENGTH - 1) // LENGTH) * LENGTH, "h")


def fixture():
    bins = ("2022-01-03", "2022-02-01", "2023-02-01", "2023-04-04")
    time = [_grid_start(value) for value in bins]
    starts = np.asarray([time[0], time[0], time[1], time[2], time[2], time[3]])
    stations = np.asarray(["46013", "46026", "46013", "46026", "46042", "46042"])
    tensor = torch.arange(len(starts) * LENGTH * 2, dtype=torch.float32).reshape(-1, LENGTH, 2) / 100
    return {"windows": tensor, "stations": stations, "starts_utc": starts,
            "months": starts.astype("datetime64[M]").astype(str)}


def jitter_audit(cohort):
    output, audit = prepare_confirmation(cohort, jitter_seed=JITTER_SEED)
    repeat, repeated_audit = prepare_confirmation(cohort, jitter_seed=JITTER_SEED)
    generator = torch.Generator(device="cpu").manual_seed(JITTER_SEED)
    epsilon = torch.rand(cohort["windows"].shape, dtype=torch.float64, generator=generator) * 2 * 0.05 - 0.05
    independent = (cohort["windows"].double() + epsilon).float()
    assert torch.equal(output, independent) and torch.equal(output, repeat)
    assert audit == repeated_audit and audit["raw_windows_sha256_le_f32"] != audit["jittered_windows_sha256_le_f32"]
    return audit


def bootstrap_audit(cohort):
    base = np.asarray([0.75, 0.92, 0.67, 1.02, 0.89, 0.94])
    paired = np.array([-.006, -.004, .001, -.003, -.004, .001])
    worse = paired + 0.018
    seeds = (3511, 3527, 3541)
    losses = {
        "candidate": {seed: base + shift for seed, shift in zip(seeds, (-0.01, 0.0, 0.01))},
        "passing_control": {seed: base - paired + shift for seed, shift in zip(seeds, (-0.02, 0.0, 0.02))},
        "failing_control": {seed: base - worse + shift for seed, shift in zip(seeds, (0.02, 0.0, -0.02))},
    }
    summary = summarize_confirmation(losses, cohort, candidate="candidate",
                                     references=("passing_control", "failing_control"),
                                     bootstrap_seed=BOOTSTRAP_SEED, bootstrap_draws=BOOTSTRAP_DRAWS)
    occupied = sorted(set(cohort["months"]))
    random = np.random.default_rng(BOOTSTRAP_SEED)
    draws = random.choice(len(occupied), size=(BOOTSTRAP_DRAWS, len(occupied)), replace=True)
    groups = [paired[cohort["months"] == month] for month in occupied]
    expected = np.asarray([np.concatenate([groups[p] for p in draw]).mean() for draw in draws])
    actual = summary["overall"]["comparisons"]["passing_control"]
    assert np.isclose(actual["candidate_minus_reference"], paired.mean())
    assert np.isclose(actual["one_sided_95_upper"], np.quantile(expected, 0.95))
    assert actual["bootstrap_support"] == BOOTSTRAP_DRAWS
    assert summary["primary_by_reference"] == {"passing_control": True, "failing_control": False}
    assert not summary["passes_primary"] and len(summary["calendar_months_utc"]) == 24
    assert summary["bootstrap"]["occupied_months"] == 4
    assert summary["by_station"]["46026"]["windows"] == 2 and summary["by_year"]["2023"]["windows"] == 3
    return losses, summary


def stub_dispatch_audit(cohort, losses, expected, jitter):
    compared = ("passing_control", "failing_control")

    def stub(array):
        labels = []

        def exact_values(batch):
            offset = sum(labels)
            labels.append(len(batch))
            return torch.from_numpy(-array[offset:offset + len(batch)] * (2 * LENGTH))

        return exact_values

    scorers = {name: {seed: stub(value) for seed, value in group.items()} for name, group in losses.items()}
    result = evaluate_confirmation(cohort, scorers, candidate="candidate", references=compared,
                                   jitter_seed=JITTER_SEED, bootstrap_seed=BOOTSTRAP_SEED,
                                   bootstrap_draws=BOOTSTRAP_DRAWS, provenance={"fixture": True}, batch_size=2)
    assert result["data_audit"] == jitter and result["overall"] == expected["overall"]
    assert result["bootstrap"] == expected["bootstrap"] and result["by_station"] == expected["by_station"]
    assert result["by_year"] == expected["by_year"] and result["upstream_provenance"] == {"fixture": True}
    assert result["window_nll_nats_per_coord"] == {
        name: {seed: values.tolist() for seed, values in group.items()} for name, group in losses.items()
    }
    return result


def main():
    cohort = fixture()
    jitter = jitter_audit(cohort)
    losses, expected = bootstrap_audit(cohort)
    result = stub_dispatch_audit(cohort, losses, expected, jitter)
    print({"scope": "invented windows and fixed numeric fixture stubs", "data_audit": result["data_audit"],
           "occupied_months": result["bootstrap"]["occupied_months"], "primary": result["primary_by_reference"]})


if __name__ == "__main__":
    main()
