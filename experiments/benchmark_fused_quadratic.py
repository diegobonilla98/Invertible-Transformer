import copy
import json
from datetime import datetime, timezone

import torch

from experiments.benchmark import benchmark_environment
from experiments.benchmark_captured_training import timing
from experiments.benchmark_fused_knots import flow_parity
from experiments.captured_flow_update import CapturedFlowUpdate
from experiments.stage_d_pair_polar import OUTPUT, ROOT, build_model
from src.architectures.fused_quadratic_spline import fused_quadratic_spline
from src.candidates.grouped_quadratic_fibre import quadratic_spline_displacement
from src.candidates.pair_polar_transport import PairPolarTransport


MODELS = ("position_pair_polar", "position_pair_polar_torus")
SHAPES = ((64, 49), (256, 49), (8, 1024))


def use_fused_quadratic(model):
    for module in model.modules():
        if isinstance(module, PairPolarTransport):
            module.spline_builder = fused_quadratic_spline
    return model


def parity():
    random = torch.Generator(device="cuda").manual_seed(627323)
    records = []
    bound, modes = 1.5, (0.8, 0.99)
    for dtype in (torch.float32, torch.float64):
        for bins in (3, 4, 6, 8, 17, 32):
            for deviation in modes:
                shape = (2, 31, 3)
                values = torch.randn(shape, dtype=dtype, device="cuda", generator=random).requires_grad_()
                logits = torch.randn((*shape, bins - 1), dtype=dtype, device="cuda", generator=random)
                logits = (logits * (1 if deviation == 0.8 else 12)).requires_grad_()
                gate = torch.rand((*shape[:-1], 1, 1), dtype=dtype, device="cuda", generator=random)
                gate = torch.where(gate < 0.2, 0, torch.where(gate >= 0.8, 1, gate)).requires_grad_()
                variables = (values, logits, gate)
                for direction in (1, -1):
                    native = quadratic_spline_displacement(*variables, bound, deviation, direction)
                    fused = fused_quadratic_spline(*variables, bound, deviation, direction)
                    upstream = tuple(torch.randn(t.shape, dtype=dtype, device="cuda", generator=random) for t in fused)
                    native_grad = torch.autograd.grad(native, variables, upstream)
                    fused_grad = torch.autograd.grad(fused, variables, upstream)
                    tolerance = 2e-6 if dtype == torch.float32 else 2e-13
                    for lhs, rhs in zip(native, fused):
                        torch.testing.assert_close(lhs, rhs, rtol=12 * tolerance, atol=tolerance)
                    for lhs, rhs in zip(native_grad, fused_grad):
                        torch.testing.assert_close(lhs, rhs, rtol=40 * tolerance, atol=40 * tolerance)
                    errors = [float((a - b).detach().abs().max()) for a, b in zip(native + native_grad, fused + fused_grad)]
                    records.append({"dtype": str(dtype), "bins": bins, "deviation": deviation, "direction": direction,
                                    **dict(zip(("displacement", "logdet", "value_vjp", "table_vjp", "guard_vjp"), errors))})
    return records


def compare(name, batch, tokens):
    native = build_model(name).cuda()
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        state = torch.load(OUTPUT / f"{name}_227.pt", weights_only=True, map_location="cpu")["model"]
    native.load_state_dict(state)
    fused = use_fused_quadratic(copy.deepcopy(native))
    random = torch.Generator(device="cuda").manual_seed(626317)
    state = torch.randn(batch, tokens, 16, device="cuda", generator=random)
    errors = flow_parity(native, fused, state)
    native_update = CapturedFlowUpdate(native, state, lr=1e-3, weight_decay=1e-4, dimension=tokens * 16)
    fused_update = CapturedFlowUpdate(fused, state, lr=1e-3, weight_decay=1e-4, dimension=tokens * 16)
    losses, param_errors = [], []
    for _ in range(6):
        state = torch.randn(state.shape, device="cuda", generator=random)
        native_loss, fused_loss = native_update(state), fused_update(state)
        losses.append(float((native_loss - fused_loss).abs()))
        differences = [(first - second).detach().abs().max() for first, second in zip(native.parameters(), fused.parameters())]
        param_errors.append(float(torch.stack(differences).max()))
    assert max(losses) < 1e-4 and max(param_errors) < 5e-4, (losses, param_errors)
    return {"model": name, "batch": batch, "tokens": tokens, "flow_equivalence": errors,
            "six_update_loss_errors": losses, "six_update_max_parameter_errors": param_errors,
            "native": timing(native_update, state), "fused": timing(fused_update, state),
            "native_setup_seconds": native_update.setup_seconds, "fused_setup_seconds": fused_update.setup_seconds}


def main():
    environment = benchmark_environment("cuda", 2)
    gradients = parity()
    print({key: max(row[key] for row in gradients) for key in ("displacement", "logdet", "value_vjp", "table_vjp", "guard_vjp")},
          flush=True)
    rows = []
    for batch, tokens in SHAPES:
        for name in MODELS:
            row = compare(name, batch, tokens)
            rows.append(row)
            print(name, batch, tokens, row["native"]["wall_ms_median"], row["fused"]["wall_ms_median"], flush=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = ROOT / f"benchmark_fused_quadratic_cuda_{stamp}.json"
    payload = {"environment": environment, "scalar_parity": gradients, "four_block_updates": rows}
    output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(output, flush=True)


if __name__ == "__main__":
    main()
