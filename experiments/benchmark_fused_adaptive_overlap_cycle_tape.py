import json
from pathlib import Path

import torch

from experiments.benchmark import benchmark_environment
from experiments.benchmark_fused_adaptive_overlap_cycle import SHAPES, build, difference, modes, ratios, signatures
from src.candidates.fused_adaptive_overlap_cycle import FusedAdaptiveOverlapCyclePhase


OUTPUT = Path(__file__).parent / "results" / "benchmark_fused_adaptive_overlap_cycle_tape_v2.json"
SEED = 64279


def build_tape():
    models = build()
    fused = FusedAdaptiveOverlapCyclePhase(width=8, limit=0.9, floor=0.15, damping=0.1,
                                         positional=False, context="factored", geometry="adjacent")
    fused.load_state_dict(models["adaptive"].state_dict())
    return {**models, "fused": fused}


def check_parity():
    random = torch.Generator(device="cuda").manual_seed(SEED)
    models = {name: model.cuda() for name, model in build_tape().items() if name != "matched_fixed"}
    records = []
    for tokens in (4, 6, 14, 256, 259, 1024):
        state = torch.randn((8, tokens, 2), device="cuda", generator=random)
        state[1, 3::7] = 0
        state[2] *= torch.logspace(-8, 8, tokens, device="cuda").unsqueeze(-1)
        state[3, ::2] *= 0.2
        state[3, 1::2] *= 1e12
        state[4, ::2] *= 1e35
        state[5, 1::2] *= 1e35
        state[6, tokens // 3:2 * tokens // 3] *= 1e35
        state[7] *= 1e35
        probe = torch.randn(state.shape, device="cuda", generator=random) / tokens
        ld_probe = torch.randn(len(state), device="cuda", generator=random) / tokens
        for inverse in (False, True):
            reference, fused = [signatures(model, state, inverse, probe, ld_probe) for model in models.values()]
            errors = [difference(value, result) for value, result in zip(reference, fused, strict=True)]
            assert max(errors[:2]) < 3e-6 and max(errors[2:]) < 5e-5, (tokens, inverse, errors)
            records.append({"tokens": tokens, "inverse": inverse, "mapped_state": errors[0], "logdet": errors[1],
                            "input_vjp": errors[2], "parameter_vjp": max(errors[3:])})
    return records


def run():
    if OUTPUT.exists():
        raise FileExistsError(f"existing v2 evidence at {OUTPUT}")
    environment = benchmark_environment("cuda", None)
    torch.manual_seed(SEED)
    numerical = check_parity()
    print("stable tape VJP parity passed", flush=True)
    result = []
    for shape in SHAPES:
        engines = {name: modes(name, model.cuda(), shape) for name, model in build_tape().items()}
        result.append({"shape": shape, "engines": engines})
        print(shape, {name: {"eager_ms": values["eager"]["forward"]["wall_ms_median"],
                             "capture_ms": values["capture"]["forward"]["wall_ms_median"],
                             "capture_grad_ms": values["capture"]["forward_backward"]["wall_ms_median"]}
                      for name, values in engines.items()}, flush=True)
    output = {"environment": environment, "parity": numerical, "records": result, "summary": ratios(result)}
    OUTPUT.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    run()
