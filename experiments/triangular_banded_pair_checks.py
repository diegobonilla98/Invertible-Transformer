from pathlib import Path
from statistics import median

import torch

from experiments.banded_pair_polar_checks import repeated_frames
from experiments.stage_e_noaa_wind import write
from src.architectures.fused_quadratic_spline import fused_quadratic_spline
from src.candidates.banded_pair_polar_transport import BandedPairPolarTransport
from src.candidates.triangular_banded_pair import TriangularBandedPairTransport, triangular_frame
from src.evaluators.mathematics import directional_check, examine, jacobian


OUTPUT = Path(__file__).parent / "results" / "triangular_banded_pair_checks.json"
SHAPES = ((16, 49, 16, 2), (16, 49, 16, 4), (8, 196, 16, 4), (2, 1024, 16, 4))
CASES = ("one_band", "cross_band", "odd_shift", "singular_band", "large_band", "zero", "near_outer")
RUN_CUDA = True


def build(kind, features, bands, shift=0, device="cpu"):
    model = kind(features, bands=bands, heads=2, width=9, bins=6, positional=True, shift=shift)
    if device == "cuda":
        model.flow.spline_builder = fused_quadratic_spline
    with torch.no_grad():
        random = torch.Generator(device="cpu").manual_seed(85081)
        model.flow.projection.weight.normal_(0, 0.6, generator=random)
        model.flow.readout.weight.normal_(0, 0.65, generator=random)
        model.flow.base_table.normal_(0, 0.3, generator=random)
    return model.to(device)


def frame_error(model, source, mapped):
    part = model.flow
    _, a = part._pair_layout(model._split(source))
    _, b = part._pair_layout(model._split(mapped))
    coord_a, guards, regular, _ = part._coordinates(a)
    coord_b, new_guards, new_regular, _ = part._coordinates(b)
    frame_a = triangular_frame(a, coord_a, regular)
    frame_b = triangular_frame(b, coord_b, new_regular)
    return float((frame_a - frame_b).abs().max()), float((guards - new_guards).abs().max())


def cpu_audit():
    torch.manual_seed(85051)
    reports = {}
    for label in CASES:
        bands, width = (1, 4) if label == "one_band" else (2, 3)
        model = build(TriangularBandedPairTransport, bands * width, bands, 1 if label == "odd_shift" else 0).double()
        source = repeated_frames(bands, width) + 0.11 * torch.randn(4, bands * width, dtype=torch.float64)
        if label == "odd_shift":
            source = torch.cat((source, torch.randn_like(source[:1])))
        if label == "singular_band":
            source[3, width:] = source[2, width:]
        if label == "large_band":
            source[2:, width:] *= 1e100
        if label == "zero":
            source.zero_()
        if label == "near_outer":
            source = repeated_frames(bands, width)
            c = 1.49
            source[1, 0], source[1, 1] = torch.tanh(torch.tensor(c, dtype=source.dtype)), 1 / torch.cosh(torch.tensor(c, dtype=source.dtype))
        target = torch.randn_like(source)
        comprehensive = examine(model, source, target)
        checks = {name: comprehensive[name] for name in (
            "inverse_forward_relative", "forward_inverse_independent_relative", "forward_logdet_error", "inverse_logdet_error",
            "logdet_closure", "inverse_jacobian_product_error", "sigma_min", "sigma_max", "condition")}
        inverse_fd = jacobian(model.inverse, target).slogdet()[1]
        checks["independent_inverse_logdet_error"] = float((inverse_fd - model.inverse(target)[1]).abs().detach())
        with torch.no_grad():
            checks["triangular_frame_error"], checks["guard_error"] = frame_error(model, source, model(source)[0])
        errors = [value for name, value in checks.items() if name not in ("sigma_min", "sigma_max", "condition")]
        assert max(errors) < 1e-10, (label, checks)
        if label == "cross_band":
            checks["forward_derivative"] = directional_check(model, source)
            checks["inverse_derivative"] = directional_check(model, target, -1)
            assert max(*checks["forward_derivative"].values(), *checks["inverse_derivative"].values()) < 2e-6
        reports[label] = checks
    return reports


def event_times(invoke):
    for _ in range(3):
        invoke()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = invoke()
    graph.replay()
    values = []
    for _ in range(5):
        low, high = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        low.record()
        for _ in range(50):
            graph.replay()
        high.record()
        high.synchronize()
        values.append(low.elapsed_time(high) / 50)
    assert all(value.isfinite().all() for value in outputs)
    return {"millisecond_median": median(values), "millisecond_repeats": values}


def execution(model, state, inverse, backward):
    function = model.inverse if inverse else model
    if backward:
        inputs = state.detach().requires_grad_(True)
        parameters = tuple(model.parameters())

        def weighted_gradient():
            mapped, change = function(inputs)
            loss = mapped.square().mean() + change.mean() / inputs[0].numel()
            return torch.autograd.grad(loss, (inputs, *parameters))

        return event_times(weighted_gradient)

    @torch.no_grad()
    def values():
        return function(state)

    return event_times(values)


def gpu_audit():
    random = torch.Generator(device="cuda").manual_seed(85039)
    results = []
    for batch, tokens, features, bands in SHAPES:
        state = torch.randn((batch, tokens, features), device="cuda", generator=random)
        target = torch.randn(state.shape, device="cuda", generator=random)
        baseline = build(BandedPairPolarTransport, features, bands, 1, "cuda")
        alternative = build(TriangularBandedPairTransport, features, bands, 1, "cuda")
        alternative.load_state_dict(baseline.state_dict())
        group = {}
        for label, model in (("symmetric", baseline), ("triangular", alternative)):
            with torch.no_grad():
                z, first = model(state)
                recovered, second = model.inverse(z)
                x, third = model.inverse(target)
                closed, fourth = model(x)
                closure = {"state_normalized_max": max(float(((recovered - state).abs() / (1 + state.abs())).max()),
                                                       float(((closed - target).abs() / (1 + target.abs())).max())),
                           "logdet_max_abs": max(float((first + second).abs().max()), float((third + fourth).abs().max()))}
                assert closure["state_normalized_max"] < 6e-5 and closure["logdet_max_abs"] < 0.006, closure
            measurements = {}
            for operation, inverse, backward in (("forward", False, False), ("inverse", True, False),
                                                   ("forward_backward", False, True), ("inverse_backward", True, True)):
                measurements[operation] = execution(model, target if inverse else state, inverse, backward)
            group[label] = {"measurements": measurements, "closure": closure}
        results.append({"shape": [batch, tokens, features], "bands": bands, "paths": group})
    return {"device": torch.cuda.get_device_name(), "shape_evidence": results,
            "scope": "one pair transport, invented FP32 arrays, same parameter tensors, CUDA graph device event medians"}


def main():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    report = {"cpu_twosided": cpu_audit()}
    if RUN_CUDA:
        report["gpu"] = gpu_audit()
    write(OUTPUT, report)
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
