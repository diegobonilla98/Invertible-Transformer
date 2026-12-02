import copy
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from experiments.benchmark import benchmark_environment
from experiments.captured_flow_update import CapturedFlowUpdate, apply_training_update
from experiments.stage_d_gram_lift import OUTPUT as BASE_OUTPUT
from experiments.stage_d_gram_lift import build_model as base_model
from experiments.stage_d_grouped_fibre import OUTPUT as GROUPED_OUTPUT
from experiments.stage_d_grouped_fibre import build_model as grouped_model
from src.baselines.coupling import AttentionCoupling


ROOT = Path(__file__).parent / "results"
MODELS = (("spline_coupling", base_model, BASE_OUTPUT), ("grouped_rqs", grouped_model, GROUPED_OUTPUT))
STEPS = 6
WARMUP = 3
REPEATS = 5
DIMENSION = 49 * 16


def verify_training(eager, captured_model, eager_optimizer, captured, examples):
    parameter_errors = []
    effective_parameter_errors = []
    loss_errors = []
    for batch in examples:
        eager_optimizer.zero_grad(set_to_none=True)
        expected = apply_training_update(eager, eager_optimizer, batch, DIMENSION)
        actual = captured(batch)
        torch.cuda.synchronize()
        loss_errors.append(float((expected - actual).abs()))
        errors, effective_errors = [], []
        for (name, p), q in zip(eager.named_parameters(), captured_model.parameters()):
            difference = (p - q).detach()
            errors.append(float(difference.abs().max()))
            if name.endswith(".mixer.project.bias"):
                module = eager.get_submodule(name.removesuffix(".project.bias"))
                if isinstance(module, AttentionCoupling):
                    query, _, value = difference.chunk(3)
                    difference = torch.cat((query, value))
            effective_errors.append(float(difference.abs().max()))
        parameter_errors.append(max(errors))
        effective_parameter_errors.append(max(effective_errors))
    actual_steps = sorted({int(item["step"].item()) for item in captured.optimizer.state.values()})
    assert actual_steps == [len(examples)]
    assert max(loss_errors) < 3e-5
    assert max(effective_parameter_errors) < 5e-5, (parameter_errors, effective_parameter_errors)
    return {"loss_absolute_error": loss_errors, "parameter_max_absolute_error": parameter_errors,
            "parameter_max_error_excluding_softmax_key_bias": effective_parameter_errors,
            "optimizer_step_counters": actual_steps}


def timing(function, x):
    for _ in range(WARMUP):
        function(x)
    torch.cuda.synchronize()
    elapsed = []
    events = []
    for _ in range(REPEATS):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        before = time.perf_counter()
        start.record()
        for _ in range(STEPS):
            function(x)
        end.record()
        torch.cuda.synchronize()
        elapsed.append(1000 * (time.perf_counter() - before) / STEPS)
        events.append(start.elapsed_time(end) / STEPS)
    return {"wall_ms_median": statistics.median(elapsed), "device_ms_median": statistics.median(events),
            "wall_ms_samples": elapsed, "device_ms_samples": events}


def compare(name, factory, folder, batch_size):
    model = factory(name).cuda()
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        data = torch.load(folder / f"{name}_227.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(data["model"])
    clone = copy.deepcopy(model)
    rng = torch.Generator(device="cuda").manual_seed(42021)
    inputs = torch.randn(STEPS + 1, batch_size, 49, 16, device="cuda", generator=rng)
    eager_optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4, capturable=True)
    captured = CapturedFlowUpdate(clone, inputs[0], lr=1e-3, weight_decay=1e-4, dimension=DIMENSION)
    numerical = verify_training(model, clone, eager_optimizer, captured, inputs[1:])

    def eager_step(state):
        eager_optimizer.zero_grad(set_to_none=True)
        return apply_training_update(model, eager_optimizer, state, DIMENSION)

    return {"model": name, "batch_size": batch_size, "equivalence": numerical,
            "eager": timing(eager_step, inputs[0]), "replay": timing(captured, inputs[0]),
            "cuda_capture_setup_seconds": captured.setup_seconds}


def main():
    environment = benchmark_environment("cuda", 2)
    records = []
    for size in (64, 256):
        for name, factory, folder in MODELS:
            row = compare(name, factory, folder, size)
            records.append(row)
            print(name, size, row["eager"]["wall_ms_median"], row["replay"]["wall_ms_median"],
                  row["cuda_capture_setup_seconds"], row["equivalence"], flush=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = ROOT / f"benchmark_captured_training_cuda_{stamp}.json"
    payload = {"environment": environment, "paths": "post-preprocessing optimiser update and exact flow objective",
               "steps_per_repeat": STEPS, "repeats": REPEATS, "records": records}
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path, flush=True)


if __name__ == "__main__":
    main()
