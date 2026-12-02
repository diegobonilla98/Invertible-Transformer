import json
import time
from pathlib import Path

import numpy as np
import torch

from experiments.extensive_phase_moment_checks import evaluate, fit_table, hidden_permutation, score_contrasts, set_layout
from src.evaluators.extensive_phase_cycle_teacher import ExtensivePhaseCycleTeacher
from src.evaluators.projected_cycle_moments import align_cycle, infer_projected_cycle


OUTPUT = Path(__file__).parent / "results" / "projected_cycle_moment_checks.json"
CONFIG = {"seeds": [2371, 2377, 2381], "tokens": [32, 64, 128, 256], "fixed_examples": 10240,
          "proportional_examples_per_plane": 500, "held_examples": 4096, "axis_local_scale": 0.37,
          "timing_largest_tokens": 96, "timing_examples": 2048}


def brute_alignment(first, second, strata, path):
    n = len(path)
    ordered = torch.arange(n)
    output = []
    for candidate in (path, path.flip(0)):
        for polarity in (1, -1):
            signs = polarity * (1 - 2 * (ordered % 2))
            for offset in range(n):
                perm = candidate[(ordered + offset) % n]
                reordered = second[:, perm]
                contrast = reordered * reordered.roll(1, dims=-1).conj()
                contrast = first * torch.where(signs < 0, contrast.conj(), contrast)
                value = sum(int((strata == i).sum()) / len(strata) * (contrast[strata == i][:, ::2].mean().abs().square()
                            + contrast[strata == i][:, 1::2].mean().abs().square()) for i in range(4))
                output.append((float(value.sqrt()), perm, signs))
    return max(output, key=lambda row: row[0])


def check_alignment():
    rng = torch.Generator().manual_seed(41103)
    results = []
    for n in (6, 8, 24):
        first = torch.randn(77, n, dtype=torch.complex128, generator=rng)
        second = torch.randn(77, n, dtype=torch.complex128, generator=rng)
        strata = torch.arange(len(first)) % 4
        path = torch.randperm(n, generator=rng)
        value, expected, sign = brute_alignment(first, second, strata, path)
        perm, chirality, diagnostics = align_cycle(first, second, strata, path, chunk=11)
        gap = abs(value - diagnostics["alignment_score"])
        assert torch.equal(perm, expected) and torch.equal(chirality, sign) and gap < 1e-12
        results.append({"bank_length": n, "fft_vs_direct_score_error": gap})
    return results


def assess(teacher, tokens, seed, count, hidden, cohort):
    sample = set_layout(teacher.sample(count, tokens, seed + 3111, dtype=torch.float32), hidden)
    start = time.perf_counter()
    model = infer_projected_cycle(sample)
    runtime = time.perf_counter() - start
    targets = torch.stack((hidden, hidden.roll(1, dims=-1)), dim=-1).sort(dim=-1).values
    hits = (model["edges"].sort(dim=-1).values[:, None, :] == targets).all(dim=-1).any(dim=-1)
    row = {"tokens": tokens, "calibration_examples": count, "cohort": cohort, "seed": seed,
           "calibration_seconds": runtime, "edge_recall": float(hits.double().mean()),
           "calibration_populations": model["populations"], "single_cycle_found": model["permutation"] is not None,
           "cut_pilot_examples": model["cut_pilot_examples"]}
    if model["permutation"] is None:
        return row
    model["table"] = fit_table(sample, model["permutation"], model["chirality"], model["cuts"])
    canonical = teacher.sample(CONFIG["held_examples"], tokens, seed + 8903, dtype=torch.float32)
    result = evaluate(teacher, model, canonical, hidden)
    return row | {"table_shape": list(model["table"].shape), **result, "alignment_score": model["alignment_score"],
                  "alignment_gap": model["alignment_gap"]}


def timing_case(tokens):
    teacher = ExtensivePhaseCycleTeacher(axes=(1.67, -0.5), local_axis_scale=CONFIG["axis_local_scale"])
    sample = teacher.sample(CONFIG["timing_examples"], tokens, 8117 + tokens, dtype=torch.float32)
    duration = {}
    for method in ("projected", "exhaustive"):
        rows = []
        for _ in range(3):
            start = time.perf_counter()
            if method == "projected":
                infer_projected_cycle(sample)
            else:
                powers = sample.square().sum(dim=-1)
                cuts = (powers / (1 + powers)).unflatten(-1, (2, -1)).mean(dim=-1).median(dim=0).values
                score_contrasts(sample, cuts)
            rows.append(time.perf_counter() - start)
        duration[method] = float(np.median(rows))
    return {"tokens": tokens, "calibration_examples": len(sample), "median_seconds": duration}


def main():
    torch.set_num_threads(2)
    numerical = check_alignment()
    rows = []
    for base_seed in CONFIG["seeds"]:
        for tokens in CONFIG["tokens"]:
            seed = base_seed + 31 * tokens
            axes = np.random.default_rng(seed + 711).uniform(-np.pi, np.pi, 2).tolist()
            teacher = ExtensivePhaseCycleTeacher(axes=axes, local_axis_scale=CONFIG["axis_local_scale"])
            hidden = hidden_permutation(tokens // 2, seed + 1229)
            amounts = (CONFIG["fixed_examples"], CONFIG["proportional_examples_per_plane"] * tokens)
            for index, (cohort, count) in enumerate(zip(("fixed", "proportional"), amounts)):
                row = assess(teacher, tokens, seed + index * 1597, count, hidden, cohort)
                rows.append(row)
                print(tokens, cohort, base_seed, row["edge_recall"], row.get("active_permutation_recall"), flush=True)
    timings = [timing_case(tokens) for tokens in (32, 64, CONFIG["timing_largest_tokens"])]
    output = {"config": CONFIG, "torch": torch.__version__, "cycle_alignment": numerical,
              "fresh_arrangements": rows, "timings": timings}
    OUTPUT.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(timings)


if __name__ == "__main__":
    main()
