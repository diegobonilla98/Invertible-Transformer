import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from experiments.benchmark import benchmark_environment, benchmark_one, measure
from experiments.benchmark_gram_lift import numerical_check
from experiments.stage_b_adaptive_cycle_transfer import FixedAllocationCycle, character_angles, circle_error
from src.candidates.adaptive_overlap_cycle_phase import AdaptiveOverlapCyclePhase


OUTPUT = Path(__file__).parent / "results" / "benchmark_adaptive_overlap_cycle_cuda_v1.json"
SHAPES = ((16, 64, 2), (8, 256, 2), (8, 259, 2), (8, 512, 2), (4, 2048, 2),
          (4, 4096, 2), (1, 8192, 2), (4, 1024, 16))
MODELS = ("adaptive", "matched_fixed")
WIDTH = 8
SEED = 66217


def build_pair():
    settings = {"width": WIDTH, "limit": 0.9, "floor": 0.15, "damping": 0.1,
                "positional": False, "context": "factored", "geometry": "adjacent"}
    state = torch.Generator(device="cpu").manual_seed(SEED)
    adaptive = AdaptiveOverlapCyclePhase(**settings)
    fixed = FixedAllocationCycle(**settings)
    with torch.no_grad():
        adaptive.project.weight.normal_(0, 0.5, generator=state)
        adaptive.project.bias.normal_(0, 0.2, generator=state)
        adaptive.readout.weight.normal_(0, 0.45, generator=state)
        adaptive.readout.bias.copy_(torch.tensor((0.6, -0.5)))
    fixed.load_state_dict(adaptive.state_dict())
    return {"adaptive": adaptive, "matched_fixed": fixed}


def gradient_probe(model, inputs, inverse):
    x = inputs.detach().requires_grad_(True)
    transformed, logdet = model.inverse(x) if inverse else model(x)
    loss = transformed.sin().mean() + logdet.mean() / (x.shape[-2] * x.shape[-1])
    inputs_grad, *parameters_grad = torch.autograd.grad(loss, (x, *model.parameters()))
    finite = bool(inputs_grad.isfinite().all() and all(grad.isfinite().all() for grad in parameters_grad))
    assert finite
    return {"input_gradient_rms": float(inputs_grad.double().square().mean().sqrt()),
            "parameter_gradient_max": max(float(grad.abs().max()) for grad in parameters_grad)}


@torch.no_grad()
def matched_invariants(models, inputs, inverse):
    states = {}
    for name, model in models.items():
        states[name] = model.inverse(inputs) if inverse else model(inputs)
    native, native_ld = states["adaptive"]
    fixed, fixed_ld = states["matched_fixed"]
    gap = (native - fixed).double().flatten(-2).norm(dim=-1)
    scale = inputs.double().flatten(-2).norm(dim=-1).clamp_min(1e-30)
    common = {"same_logdet_max_error": float((native_ld - fixed_ld).abs().max()),
              "matched_allocation_relative_mean": float((gap / scale).mean()),
              "matched_allocation_relative_max": float((gap / scale).max())}
    if inputs.shape[-1] == 2:
        last = inputs.shape[-2] - inputs.shape[-2] % 2
        head_native, _ = character_angles(native[..., :last, :].double())
        head_fixed, _ = character_angles(fixed[..., :last, :].double())
        present = inputs[..., :last, :].ne(0).any(dim=-1).unflatten(-1, (-1, 2)).all(dim=-1)
        valid = present & present.roll(1, dims=-1)
        common["same_quotient_max_chord_error"] = float(torch.where(valid, circle_error(head_native - head_fixed), 0).max())
    return common


def audit_batches():
    torch.set_num_threads(2)
    random = torch.Generator(device="cpu").manual_seed(SEED + 100)
    models, references = build_pair(), build_pair()
    for name in MODELS:
        references[name].double().load_state_dict(models[name].state_dict())
    records = []
    for tokens in (254, 256, 259):
        x = torch.randn(4, tokens, 2, generator=random)
        arc = x[2].double()
        angles = torch.atan2(arc[:, 1], arc[:, 0])
        exponent = torch.linspace(-8, 8, tokens, dtype=angles.dtype)
        x[2] = (torch.stack((angles.cos(), angles.sin()), dim=-1) * (10**exponent).unsqueeze(-1)).float()
        x[1, 3::9] = 0
        x[3, ::2] *= 0.2
        x[3, 1::2] *= 1e5
        directions = []
        for inverse in (False, True):
            checks = matched_invariants(models, x, inverse)
            assert checks["same_logdet_max_error"] < 1e-6
            assert checks["same_quotient_max_chord_error"] < 1e-5
            for name in MODELS:
                current, baseline = models[name], references[name]
                with torch.no_grad():
                    result, ld = current.inverse(x) if inverse else current(x)
                    exact, exact_ld = baseline.inverse(x.double()) if inverse else baseline(x.double())
                    rebuilt, reverse_ld = current(result) if inverse else current.inverse(result)
                    point_error = (result.double() - exact).abs() / (1 + exact.abs())
                    roundtrip = (rebuilt - x).double().abs() / (1 + x.double().abs())
                    values = {"max_fp64_reference_relative_error": float(point_error.max()),
                              "max_scaled_roundtrip_error": float(roundtrip.max()),
                              "max_logdet_reference_error": float((ld - exact_ld).abs().max()),
                              "max_logdet_closure_error": float((ld + reverse_ld).abs().max())}
                    assert max(values.values()) < 2e-5
                checks[name] = {**values, **gradient_probe(current, x, inverse)}
            directions.append({"direction": "inverse" if inverse else "forward", **checks})
        records.append({"tokens": tokens, "cycle_heads": tokens // 2, "scenarios": ["iid", "zeros", "log_span", "bank_imbalance"],
                        "directions": directions})
    return records


def inverse_backward(model, shape, device):
    seed_offset = 100000 * shape[0] + 100 * shape[1] + shape[2]
    generator = torch.Generator(device=device).manual_seed(SEED + seed_offset)
    y = torch.randn(shape, device=device, generator=generator, requires_grad=True)
    probe = torch.randn(shape, device=device, generator=generator)

    def operation():
        model.zero_grad(set_to_none=True)
        y.grad = None
        output, logdet = model.inverse(y)
        loss = (output * probe).mean() + logdet.mean() / (shape[1] * shape[2])
        loss.backward()
        return loss

    return measure(operation, model, y, y.is_cuda)


def ratios(rows):
    by_name = {row["implementation"]: row["measurements"] for row in rows}
    result = {}
    for operation, trial in by_name["adaptive"].items():
        control = by_name["matched_fixed"][operation]
        if trial["status"] == "ok" and control["status"] == "ok":
            result[operation] = {"wall_adaptive_over_fixed": trial["wall_ms_median"] / control["wall_ms_median"],
                                 "cuda_event_adaptive_over_fixed": trial["cuda_event_ms_median"] / control["cuda_event_ms_median"],
                                 "additional_adaptive_allocator_peak_mib": trial["peak_cuda_tensor_extra_mib"] - control["peak_cuda_tensor_extra_mib"]}
    return result


def run():
    if OUTPUT.exists():
        raise FileExistsError(f"existing v1 evidence at {OUTPUT}")
    cpu_audit = audit_batches()
    device = "cuda"
    environment = benchmark_environment(device, None)
    records = []
    for index, shape in enumerate(SHAPES):
        batch, tokens, features = shape
        models = {name: model.to(device) for name, model in build_pair().items()}
        rows = []
        order = MODELS if index % 2 == 0 else MODELS[::-1]
        rng = torch.Generator(device=device).manual_seed(SEED + tokens + features)
        example = torch.randn((min(batch, 2), tokens, features), device=device, generator=rng)
        targets = torch.randn(example.shape, device=device, generator=rng)
        matched = {"forward": matched_invariants(models, example, False),
                   "inverse": matched_invariants(models, targets, True)}
        for name in order:
            model = models[name]
            row = benchmark_one(name, model, batch, tokens, features, 1, device, profile_sdpa=False)
            row["measurements"]["inverse_backward"] = inverse_backward(model, shape, device)
            when = row["measurements"]
            if when["forward"]["status"] == "ok" and when["inverse"]["status"] == "ok":
                row["numerical"] = numerical_check(model, min(batch, 2), tokens, features, device)
                row["gradient_probes"] = {"forward": gradient_probe(model, example, False),
                                          "inverse": gradient_probe(model, targets, True)}
            rows.append(row)
        comparisons = ratios(rows)
        records.append({"batch": batch, "tokens": tokens, "features": features, "cycle_heads": (tokens * features) // 4,
                        "matched_invariants": matched, "implementations": rows, "comparisons": comparisons})
        print(batch, tokens, features, comparisons, flush=True)
    result = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "environment": environment,
              "scope": "Eager FP32 standalone layers with identical nonidentity weights, radius guard, and angular law. The fixed control replaces only weighted allocation.",
              "wall_cuda_notes": "Benchmark helper measures five bursts of four calls and peak live PyTorch allocator memory in a separate call. Both gradient paths include a state probe and per-coordinate logdet. No optimizer or fused kernels were added.",
              "cpu_fp32_guard_checks": cpu_audit, "records": records}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    run()
