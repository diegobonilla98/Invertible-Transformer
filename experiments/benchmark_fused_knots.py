import copy
import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from experiments.benchmark import benchmark_environment
from experiments.benchmark_captured_training import DIMENSION, timing
from experiments.captured_flow_update import CapturedFlowUpdate
from experiments.stage_d_positional_spline import OUTPUT, build_model
from src.architectures.fused_spline_knots import fused_spline_knots
from src.architectures.spline_transport import SplineTransport, spline_knots
from src.candidates.grouped_moving_fibre_spline import GroupedMovingFibreSpline


ROOT = Path(__file__).parent / "results"


def use_fused_knots(model):
    for module in model.modules():
        if isinstance(module, (SplineTransport, GroupedMovingFibreSpline)):
            module.knot_builder = fused_spline_knots
    return model


def parity():
    rows = []
    for dtype in (torch.float32, torch.float64):
        tol = 2e-6 if dtype == torch.float32 else 2e-13
        for bins in (4, 7, 8, 16):
            x = torch.randn(2, 5, 37, bins, device="cuda", dtype=dtype, requires_grad=True)
            gate = torch.rand(5, 37, 1, device="cuda", dtype=dtype, requires_grad=True)
            for value in (None, gate):
                native = spline_knots(x, 3.0, gate=value)
                fused = fused_spline_knots(x, 3.0, gate=value)
                upstream = torch.randn_like(native)
                variables = (x,) if value is None else (x, gate)
                difference = float((native - fused).detach().abs().max())
                g_native = torch.autograd.grad(native, variables, upstream)
                g_fused = torch.autograd.grad(fused, variables, upstream)
                grad_difference = max(float((a - b).abs().max()) for a, b in zip(g_native, g_fused))
                torch.testing.assert_close(native, fused, rtol=tol, atol=tol)
                for a, b in zip(g_native, g_fused):
                    torch.testing.assert_close(a, b, rtol=4 * tol, atol=4 * tol)
                rows.append({"dtype": str(dtype), "bins": bins, "gated": value is not None, "knot_error": difference,
                             "vjp_error": grad_difference})
    return rows


@torch.no_grad()
def flow_parity(native, fused, state):
    a, la = native(state)
    b, lb = fused(state)
    inv, li = fused.inverse(b)
    inverse_a, lia = native.inverse(state)
    inverse_b, lib = fused.inverse(state)
    errors = {"state_forward": float((a - b).abs().max()), "forward_logdet": float((la - lb).abs().max()),
              "state_inverse": float((inverse_a - inverse_b).abs().max()),
              "inverse_logdet": float((lia - lib).abs().max()),
              "roundtrip": float((inv - state).abs().max()), "logdet_closure": float((lb + li).abs().max())}
    for name in ("state_forward", "state_inverse", "roundtrip"):
        assert errors[name] < 2e-4, errors
    for name in ("forward_logdet", "inverse_logdet", "logdet_closure"):
        assert errors[name] < 4e-3, errors
    return errors


def compare(name, size):
    native = build_model(name).cuda()
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        weights = torch.load(OUTPUT / f"{name}_227.pt", map_location="cpu", weights_only=True)
    native.load_state_dict(weights["model"])
    fused = use_fused_knots(copy.deepcopy(native))
    generator = torch.Generator(device="cuda").manual_seed(420211)
    state = torch.randn(size, 49, 16, device="cuda", generator=generator)
    errors = flow_parity(native, fused, state)
    native_update = CapturedFlowUpdate(native, state, lr=1e-3, weight_decay=1e-4, dimension=DIMENSION)
    fused_update = CapturedFlowUpdate(fused, state, lr=1e-3, weight_decay=1e-4, dimension=DIMENSION)
    loss_errors = []
    for _ in range(6):
        x = torch.randn(state.shape, device=state.device, generator=generator)
        reference = native_update(x)
        optimized = fused_update(x)
        loss_errors.append(float((reference - optimized).abs()))
    assert max(loss_errors) < 1e-4
    return {"model": name, "batch": size, "flow_equivalence": errors, "six_update_loss_errors": loss_errors,
            "native_knots": timing(native_update, state), "fused_knots": timing(fused_update, state),
            "native_setup_seconds": native_update.setup_seconds, "fused_setup_seconds": fused_update.setup_seconds}


def main():
    environment = benchmark_environment("cuda", 2)
    raw_parity = parity()
    print(max(item["knot_error"] for item in raw_parity), max(item["vjp_error"] for item in raw_parity), flush=True)
    rows = []
    for size in (64, 256):
        for name in ("position_coupling", "position_grouped_rqs"):
            result = compare(name, size)
            rows.append(result)
            print(name, size, result["native_knots"]["wall_ms_median"], result["fused_knots"]["wall_ms_median"],
                  result["flow_equivalence"], flush=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = ROOT / f"benchmark_fused_knots_cuda_{stamp}.json"
    payload = {"environment": environment, "scalar_knot_parity": raw_parity, "four_block_updates": rows}
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path, flush=True)


if __name__ == "__main__":
    main()
