import json
import statistics
import time
from pathlib import Path

import torch

from experiments.benchmark import benchmark_environment, benchmark_one
from experiments.benchmark_adaptive_overlap_cycle_cuda import FixedAllocationCycle, build_pair, inverse_backward
from src.architectures.captured_phase_graph import CapturedPhaseGraph
from src.candidates.adaptive_overlap_cycle_phase import AdaptiveOverlapCyclePhase
from src.candidates.fused_adaptive_overlap_cycle import ImplicitFusedAdaptiveOverlapCyclePhase, PreparedCycleSign


OUTPUT = Path(__file__).parent / "results" / "benchmark_fused_adaptive_overlap_cycle_v1.json"
SHAPES = ((16, 64, 2), (8, 259, 2), (1, 8192, 2), (4, 1024, 16))
OPERATIONS = ("forward", "inverse", "forward_backward", "inverse_backward")
SEED = 64277


class PreparedAdaptiveCycle(PreparedCycleSign, AdaptiveOverlapCyclePhase):
    pass


class PreparedFixedCycle(PreparedCycleSign, FixedAllocationCycle):
    pass


def build():
    pair = build_pair()
    models = {name: cls(width=8, limit=0.9, floor=0.15, damping=0.1,
                        positional=False, context="factored", geometry="adjacent")
              for name, cls in (("adaptive", PreparedAdaptiveCycle), ("matched_fixed", PreparedFixedCycle),
                                ("fused", ImplicitFusedAdaptiveOverlapCyclePhase))}
    for model in models.values():
        model.load_state_dict(pair["adaptive"].state_dict())
    return models


def signatures(model, inputs, inverse, state_probe, det_probe):
    state = inputs.detach().requires_grad_(True)
    mapped, det = model.inverse(state) if inverse else model(state)
    vjp = torch.autograd.grad((mapped, det), (state, *model.parameters()), (state_probe, det_probe))
    return (mapped.detach(), det.detach(), *vjp)


def difference(reference, actual):
    return float(((reference.double() - actual.double()).abs() / (1 + reference.double().abs())).max())


def parity():
    random = torch.Generator(device="cuda").manual_seed(SEED)
    models = {name: model.cuda() for name, model in build().items() if name != "matched_fixed"}
    entries = []
    for tokens in (4, 6, 14, 256, 259, 1024):
        state = torch.randn((4, tokens, 2), device="cuda", generator=random)
        state[1, 3::7] = 0
        state[2] *= torch.logspace(-8, 8, tokens, device="cuda").unsqueeze(-1)
        state[3, ::2] *= 0.2
        state[3, 1::2] *= 1e12
        probe = torch.randn(state.shape, device="cuda", generator=random) / tokens
        ld_probe = torch.randn(4, device="cuda", generator=random) / tokens
        for inverse in (False, True):
            a, b = [signatures(model, state, inverse, probe, ld_probe) for model in models.values()]
            errors = [difference(value, result) for value, result in zip(a, b, strict=True)]
            assert max(errors[:2]) < 3e-6 and max(errors[2:]) < 4e-5, (tokens, inverse, errors)
            entries.append({"tokens": tokens, "inverse": inverse, "mapped_state": errors[0], "logdet": errors[1],
                            "input_vjp": errors[2], "parameter_vjp": max(errors[3:])})
    return entries


def modes(name, model, shape):
    batch, tokens, features = shape
    native = benchmark_one(name, model, batch, tokens, features, 1, "cuda", profile_sdpa=False)
    native["measurements"]["inverse_backward"] = inverse_backward(model, shape, "cuda")
    template = torch.randn(shape, device="cuda")
    resident = torch.cuda.memory_allocated()
    torch.cuda.synchronize()
    start = time.perf_counter()
    prepared = CapturedPhaseGraph(model).prepare(template, capture_backward=True)
    torch.cuda.synchronize()
    setup = time.perf_counter() - start
    retained = (torch.cuda.memory_allocated() - resident) / 1024**2
    probe = torch.randn_like(template) / (tokens * features)
    det_probe = torch.ones(batch, device="cuda") / (tokens * features)
    captured_error = 0
    for inverse in (False, True):
        for inputs in (template, -template):
            direct = signatures(model, inputs, inverse, probe, det_probe)
            replayed = signatures(prepared, inputs, inverse, probe, det_probe)
            error = max(difference(a, b) for a, b in zip(direct, replayed, strict=True))
            assert error < 1e-5
            captured_error = max(captured_error, error)
    captured = benchmark_one(name, prepared, batch, tokens, features, 1, "cuda", profile_sdpa=False)
    captured["measurements"]["inverse_backward"] = inverse_backward(prepared, shape, "cuda")
    prepared.release()
    return {"engine": name, "eager": native["measurements"], "capture": captured["measurements"],
            "capture_setup_seconds": setup, "capture_retained_live_mib": retained,
            "capture_state_logdet_vjp_error": captured_error}


def ratios(records):
    comparisons = []
    for mode in ("eager", "capture"):
        for operation in OPERATIONS:
            measurements = [(row["engines"]["adaptive"][mode][operation], row["engines"]["fused"][mode][operation],
                             row["engines"]["matched_fixed"][mode][operation]) for row in records]
            values = [(native["wall_ms_median"] / fused["wall_ms_median"], fused["wall_ms_median"] / fixed["wall_ms_median"])
                      for native, fused, fixed in measurements if all(trial["status"] == "ok" for trial in (native, fused, fixed))]
            comparisons.append({"mode": mode, "operation": operation,
                                "native_over_fused": statistics.median(a for a, _ in values),
                                "fused_over_matched_fixed": statistics.median(b for _, b in values)})
    return comparisons


def run():
    if OUTPUT.exists():
        raise FileExistsError(f"existing v1 evidence at {OUTPUT}")
    environment = benchmark_environment("cuda", None)
    torch.manual_seed(SEED)
    numerical = parity()
    result = []
    for shape in SHAPES:
        engines = {name: modes(name, model.cuda(), shape) for name, model in build().items()}
        result.append({"shape": shape, "engines": engines})
        print(shape, {name: {"eager_ms": values["eager"]["forward"]["wall_ms_median"],
                             "capture_ms": values["capture"]["forward"]["wall_ms_median"]}
                      for name, values in engines.items()}, flush=True)
    output = {"environment": environment, "parity": numerical, "records": result, "summary": ratios(result)}
    OUTPUT.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    run()
