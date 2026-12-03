import json
from statistics import median

import numpy as np
import torch

from experiments import stage_e_uci_electricity as study
from experiments import stage_e_uci_electricity_confirmation as confirmation
from experiments import uci_electricity_data as data
from experiments import uci_electricity_release as release
from experiments.uci_electricity_precision_audit import residual_error
from experiments.uci_electricity_rounding_attribution import precision_plans


OUTPUT = study.OUTPUT / "mixed_cuda_roundtrips.json"
MODES = ("all_fp32", "only_learned_features_computed_in_fp64", "only_learned_mixers_computed_in_fp64",
         "learned_fp64_every_stage_stored_fp32", "prefix_fp32_learned_fp64", "all_fp64")
TIMED_CHECKPOINT = "wall_time_signed_fused_7331"
LENGTH = 128


def move(state, plan, inverse):
    ordered, dtypes, force_fp32 = plan
    logdet = state.new_zeros(state.shape[:-2], dtype=torch.float64)
    iterator = tuple(zip(ordered, dtypes, strict=True))
    for (_, encode, decode), dtype in (reversed(iterator) if inverse else iterator):
        state, increment = (decode if inverse else encode)(state.to(dtype))
        logdet = logdet + increment.double()
        if force_fp32:
            state = state.float()
    return state, logdet


@torch.no_grad()
def observe(plan, chart, normalized, correction, physical, independent):
    encoded, change = move(normalized, plan, False)
    decoded, inverse_change = move(encoded, plan, True)
    recovered, opposite = chart.inverse(decoded.cpu().double())
    latent_dtype = torch.float32 if plan[2] else plan[1][-1]
    independent = independent.to(latent_dtype)
    generated, first = move(independent, plan, True)
    other, second = chart.inverse(generated.cpu().double())
    recharted, third = chart.forward(other)
    back, fourth = move(recharted.to(device=study.DEVICE), plan, False)
    observed_error = residual_error(physical, recovered)
    latent_error = residual_error(independent, back)
    observed_logdet = float((change.cpu() + inverse_change.cpu() + correction + opposite).abs().max())
    latent_logdet = float((first.cpu() + second + third + fourth.cpu()).abs().max())
    return {"physical": observed_error, "latent": latent_error, "observed_logdet_max_abs": observed_logdet,
            "latent_logdet_max_abs": latent_logdet,
            "passes": max(observed_error["max_relative_to_1_plus_abs"], latent_error["max_abs"]) < 2e-4
            and max(observed_logdet, latent_logdet) < 1e-2}


@torch.no_grad()
def benchmark(plan, x, z):
    output = {}
    for inverse, source in ((False, x), (True, z)):
        for _ in range(3):
            move(source, plan, inverse)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            hold = move(source, plan, inverse)
        values = []
        graph.replay()
        for _ in range(6):
            started, stopped = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            started.record()
            for _ in range(64):
                graph.replay()
            stopped.record()
            stopped.synchronize()
            values.append(started.elapsed_time(stopped) / 64)
        assert hold[0].isfinite().all() and hold[1].isfinite().all()
        output["decode" if inverse else "encode"] = {"median_cuda_ms_per_batch": median(values),
                                                        "cuda_ms_per_batch": values}
    return output


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    _, commit = confirmation.verify_lock()
    archived = json.loads(confirmation.RESULT.read_text(encoding="utf-8"))
    if commit != archived["lock_commit"]:
        raise ValueError("the completed registered study is required")
    panel = archived["lengths"][str(LENGTH)]
    cohort, receipt = release.load_confirmation(verify_lock=confirmation.verify_lock, length=LENGTH)
    raw = data.jitter(cohort, data.CONFIRMATION_JITTER_SEED)
    if (confirmation.bytes_digest(raw.numpy(), "<f4") != panel["windows"]["jittered_windows_sha256_le_f32"]
            or receipt != panel["release_receipt"]):
        raise ValueError("the audit windows differ from the frozen sample")
    indices = np.asarray(panel["windows"]["closure_window_positions"], dtype=np.int64)
    physical = raw[indices]
    saved = torch.load(study.OUTPUT / f"calibration_{LENGTH}.pt", map_location="cpu", weights_only=True)
    chart, prior, prefix64 = study.restore_calibration(saved)
    _, _, prefix32 = study.restore_calibration(saved)
    standardized, correction = chart.forward(physical)
    normalized = standardized.to(study.DEVICE)
    prefix32 = prefix32.to(device=study.DEVICE, dtype=torch.float32).eval()
    prefix64 = prefix64.to(device=study.DEVICE, dtype=torch.float64).eval()
    prior = prior.to(device=study.DEVICE, dtype=torch.float32)
    draw = torch.Generator(device=study.DEVICE).manual_seed(24919)
    independent = prior.sample(len(physical), LENGTH, 2, generator=draw)
    rows = {}
    timings = {}
    for budget in study.BUDGETS:
        for name in study.MODELS:
            for seed in study.SEEDS:
                tag = f"{budget}_{name}_{seed}"
                weights = torch.load(study.OUTPUT / f"{tag}.pt", map_location="cpu", weights_only=True)
                model32, model64 = (study.wind.build(name).to(device=study.DEVICE, dtype=dtype).eval()
                                    for dtype in (torch.float32, torch.float64))
                model32.load_state_dict(weights)
                model64.load_state_dict(weights)
                plans = precision_plans(prefix32, prefix64, model32, model64)
                rows[tag] = {mode: observe(plans[mode], chart, normalized, correction, physical, independent)
                             for mode in MODES}
                original = panel["budgets"][budget]["closure"][name][str(seed)]
                measured = rows[tag]["all_fp32"]["physical"]["max_relative_to_1_plus_abs"]
                if abs(measured - original["observed_state_max_relative"]) > 1e-12:
                    raise ValueError((tag, "FP32 baseline differs from the original audit", measured))
                if tag == TIMED_CHECKPOINT:
                    timings = {mode: benchmark(plans[mode], normalized, independent) for mode in MODES}
                print(tag, [round(rows[tag][mode]["physical"]["max_relative_to_1_plus_abs"], 8) for mode in MODES],
                      flush=True)
    study.wind.write(OUTPUT, {"scope": "post-release CUDA precision stress; no likelihood scores, training or refits",
                             "lock_commit": commit, "length": LENGTH, "window_positions": indices.tolist(),
                             "gpu": torch.cuda.get_device_name(), "timed_checkpoint": TIMED_CHECKPOINT,
                             "timing_scope": "captured CUDA device event time for prefix plus learned map, physical chart excluded",
                             "timing": timings, "checkpoints": rows})


if __name__ == "__main__":
    main()
