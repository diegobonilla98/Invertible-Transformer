import copy
import json
import time
from datetime import datetime, timezone
from types import MethodType

import torch

from experiments.benchmark import benchmark_environment
from experiments.benchmark_captured_training import DIMENSION, timing
from experiments.benchmark_fused_knots import flow_parity, use_fused_knots
from experiments.captured_flow_update import CapturedFlowUpdate, flow_objective
from experiments.stage_d_positional_spline import OUTPUT, ROOT, build_model
from src.architectures.fused_feature_rqs import fused_feature_rqs
from src.architectures.spline_transport import (
    SplineTransport,
    rational_quadratic_spline,
    spline_derivatives,
    spline_knots,
)


SEED = 64057
BOUND = 3.0
SHAPES = ((16, 3136), (16, 12544), (32, 8192))
MODELS = ("position_coupling", "position_grouped_rqs")


def _fused_warp(self, x, direction):
    features = self.features
    x_knots = self._knots(self.log_widths.to(x))
    y_knots = self._knots(self.log_heights.to(x))
    derivatives = spline_derivatives(self.log_derivatives.to(x))
    values = x.reshape(-1, features).mT.contiguous()
    mapped, logdet = fused_feature_rqs(values, x_knots, y_knots, derivatives, self.bound, direction)
    return mapped.mT.reshape(x.shape), logdet.mT.reshape(x.shape).sum(dim=(-2, -1))


def apply_feature_kernel(model):
    for module in model.modules():
        if isinstance(module, SplineTransport):
            module._warp = MethodType(_fused_warp, module)
    return model


def _args(random, features, points, bins, dtype, scale, include_knots=False, direction=1):
    logits = [
        scale * torch.randn(features, count, device="cuda", dtype=dtype, generator=random)
        for count in (bins, bins, bins - 1)
    ]
    knots = (spline_knots(logits[0], BOUND), spline_knots(logits[1], BOUND), spline_derivatives(logits[2]))
    values = (torch.rand(features, points, device="cuda", dtype=dtype, generator=random) - 0.5) * (3 * BOUND)
    if include_knots:
        controls = knots[0 if direction == 1 else 1]
        selected = controls[:, 1:-1]
        values = torch.cat((values, controls, selected + 1e-6, selected - 1e-6,
                            controls[:, :1] - BOUND, controls[:, -1:] + BOUND), dim=1)
    return tuple(value.requires_grad_() for value in (values, *knots))


def _cotangents(values, random):
    return tuple(torch.randn(values.shape, device=values.device, dtype=values.dtype, generator=random) for _ in range(2))


def parity():
    random = torch.Generator(device="cuda").manual_seed(SEED)
    names = ("state", "logdet", "input_vjp", "x_knots_vjp", "y_knots_vjp", "derivative_knots_vjp")
    rows = []
    for dtype in (torch.float32, torch.float64):
        for bins in (2, 4, 7, 8, 16, 32):
            for scale in (0.0, 1.0, 16.0):
                for direction in (1, -1):
                    args = _args(random, 4, 277, bins, dtype, scale, True, direction)
                    cotangents = _cotangents(args[0], random)
                    native = rational_quadratic_spline(*args, BOUND, direction)
                    fused = fused_feature_rqs(*args, BOUND, direction)
                    native_grad = torch.autograd.grad(native, args, cotangents)
                    fused_grad = torch.autograd.grad(fused, args, cotangents)
                    tolerances = (3e-6, 8e-4) if dtype == torch.float32 else (2e-12, 2e-10)
                    errors = {}
                    for index, (key, reference, actual) in enumerate(zip(names, native + native_grad, fused + fused_grad)):
                        difference = (actual.detach() - reference.detach()).abs()
                        absolute = float(difference.max())
                        normalized = float((difference / (1 + reference.detach().abs())).max())
                        assert normalized < tolerances[index >= 2], (dtype, bins, scale, direction, key, normalized)
                        errors[key] = {"absolute": absolute, "normalized": normalized}
                    rows.append({"dtype": str(dtype), "bins": bins, "logit_scale": scale, "direction": direction,
                                 "errors": errors})
    return rows


def _capture(function):
    torch.cuda.synchronize()
    started = time.perf_counter()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(4):
            function()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        outputs = function()
    torch.cuda.synchronize()

    def replay(_):
        graph.replay()
        return outputs

    return replay, time.perf_counter() - started


def benchmark_scalar():
    rows = []
    random = torch.Generator(device="cuda").manual_seed(SEED + 1)
    engines = {"native": rational_quadratic_spline, "fused": fused_feature_rqs}
    for features, points in SHAPES:
        inputs = _args(random, features, points, 8, torch.float32, 1.0)
        cotangents = _cotangents(inputs[0], random)
        for direction in (1, -1):
            for backward in (False, True):
                record = {"features": features, "points_per_feature": points, "direction": direction,
                          "forward_and_backward": backward}
                for name, engine in engines.items():
                    def work():
                        if backward:
                            outputs = engine(*inputs, BOUND, direction)
                            return torch.autograd.grad(outputs, inputs, cotangents)
                        with torch.no_grad():
                            return engine(*inputs, BOUND, direction)

                    replay, setup = _capture(work)
                    record[name] = {"capture_setup_seconds": setup, "eager": timing(lambda _: work(), None),
                                    "replay": timing(replay, None)}
                rows.append(record)
                print("scalar", features, points, direction, backward,
                      *(record[key]["replay"]["wall_ms_median"] for key in engines), flush=True)
    return rows


def model_gradient_parity(native, fused, state):
    models = (native, fused)
    objectives = [flow_objective(model, state, DIMENSION) for model in models]
    reference, optimized = [
        torch.autograd.grad(objective, tuple(model.parameters()))
        for objective, model in zip(objectives, models)
    ]
    differences = [
        ((a.detach() - b.detach()).abs(), a.detach().abs())
        for a, b in zip(reference, optimized)
    ]
    maximum = max(float(difference.max()) for difference, _ in differences)
    normalized = max(float((difference / (1 + scale)).max()) for difference, scale in differences)
    assert normalized < 0.0002, (maximum, normalized)
    return {"objective": float((objectives[0] - objectives[1]).detach().abs()), "parameter_vjp_absolute": maximum,
            "parameter_vjp_normalized": normalized}


@torch.no_grad()
def trajectory_difference(native, fused, state):
    results = {}
    for label, engines in (("forward", (native, fused)), ("inverse", (native.inverse, fused.inverse))):
        first, first_ld = engines[0](state)
        second, second_ld = engines[1](state)
        results[f"{label}_state"] = float((first - second).abs().max())
        results[f"{label}_logdet"] = float((first_ld - second_ld).abs().max())
    differences = [
        (name, float((a - b).abs().max()))
        for (name, a), b in zip(native.named_parameters(), fused.parameters())
    ]
    results["largest_parameter_differences"] = sorted(differences, key=lambda pair: pair[1], reverse=True)[:5]
    return results


def compare(model_name, batch):
    native = build_model(model_name).cuda()
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        trained = torch.load(OUTPUT / f"{model_name}_227.pt", map_location="cpu", weights_only=True)
    native.load_state_dict(trained["model"])
    use_fused_knots(native)
    fused = apply_feature_kernel(copy.deepcopy(native))
    random = torch.Generator(device="cuda").manual_seed(SEED + 2)
    state = torch.randn(batch, 49, 16, device="cuda", generator=random)
    forward_inverse = flow_parity(native, fused, state)
    trained_gradient = model_gradient_parity(native, fused, state)
    native_update = CapturedFlowUpdate(native, state, lr=1e-3, weight_decay=1e-4, dimension=DIMENSION)
    fused_update = CapturedFlowUpdate(fused, state, lr=1e-3, weight_decay=1e-4, dimension=DIMENSION)
    loss_errors, state_errors = [], []
    for _ in range(6):
        x = torch.randn(state.shape, device=state.device, generator=random)
        native_loss, fused_loss = native_update(x), fused_update(x)
        loss_errors.append(float((native_loss - fused_loss).abs()))
        paired = [(a - b).detach().abs().max() for a, b in zip(native.parameters(), fused.parameters())]
        state_errors.append(float(torch.stack(paired).max()))
    assert max(loss_errors) < 1e-4 and max(state_errors) < 5e-4, (loss_errors, state_errors)
    post_update_drift = trajectory_difference(native, fused, state)
    fused_at_native_weights = apply_feature_kernel(copy.deepcopy(native))
    native_at_fused_weights = copy.deepcopy(native)
    native_at_fused_weights.load_state_dict(fused.state_dict())
    at_native_weights = flow_parity(native, fused_at_native_weights, state)
    at_fused_weights = flow_parity(native_at_fused_weights, fused, state)
    return {
        "model": model_name, "batch": batch, "native": timing(native_update, state), "fused": timing(fused_update, state),
        "native_setup_seconds": native_update.setup_seconds, "fused_setup_seconds": fused_update.setup_seconds,
        "pre_update_flow_equivalence": forward_inverse, "pre_update_gradient_equivalence": trained_gradient,
        "post_update_trajectory_drift": post_update_drift, "post_update_parity_at_native_weights": at_native_weights,
        "post_update_parity_at_fused_weights": at_fused_weights,
        "six_update_loss_errors": loss_errors, "six_update_max_parameter_errors": state_errors,
    }


def main():
    environment = benchmark_environment("cuda", 2)
    scalar_parity = parity()
    print("scalar parity", len(scalar_parity), flush=True)
    scalar_timing = benchmark_scalar()
    models = []
    for batch in (64, 256):
        for name in MODELS:
            row = compare(name, batch)
            models.append(row)
            print("model", name, batch, row["native"]["wall_ms_median"], row["fused"]["wall_ms_median"], flush=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = ROOT / f"benchmark_fused_feature_rqs_cuda_{stamp}.json"
    payload = {"environment": environment, "scalar_parity": scalar_parity, "scalar_timing": scalar_timing,
               "four_block_updates": models}
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path, flush=True)


if __name__ == "__main__":
    main()
