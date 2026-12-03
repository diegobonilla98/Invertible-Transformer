import hashlib
import json
import math
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from src.candidates.addressed_matern import guarded_transport
from src.candidates.stable_slot_transport import StableSlotFlow, hyperbolic_stretch, slot_transport, slot_weights


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "src/candidates/stable_slot_transport.py"
OUTPUT = Path(__file__).with_suffix(".json")
DTYPE = torch.float64
REACH = 3.
SPACING = 12.


def memberships(address, centers):
    log_probability = -np.hypot(1., address[..., None] - centers)
    weights = np.exp(log_probability - log_probability.max(axis=-1, keepdims=True))
    weights /= weights.sum(axis=-1, keepdims=True)
    return weights / (1 + weights.sum(axis=-2, keepdims=True))


def reference(q, k, v, centers, inverse):
    q_weight = memberships(q, centers)
    k_weight = memberships(k, centers)
    dense = q_weight @ np.swapaxes(k_weight, 1, 2)
    p, r = np.split(v, 2, axis=1)
    g = -4. if inverse else 4.
    for side in range(3):
        source = p if side == 1 else r
        mapped = REACH * source / np.sqrt(REACH ** 2 + np.sum(source * source, axis=-1, keepdims=True))
        if side == 1:
            r = r - g * (np.swapaxes(dense, 1, 2) @ mapped)
        else:
            p = p + g * (dense @ mapped)
    return np.concatenate([p, r], axis=1)


def split_flat(full, n, p):
    q, k, v = full.split((n, n, 2 * n * p))
    return q[None], k[None], v.reshape(1, 2 * n, p)


def put_flat(q, k, v):
    return torch.cat([q.flatten(), k.flatten(), v.flatten()])


def finite_grad(function, point, epsilon=2e-6):
    basis = torch.eye(point.numel(), dtype=point.dtype).reshape(-1, *point.shape)
    return torch.stack([(function(point + epsilon * d) - function(point - epsilon * d)) / (2 * epsilon)
                        for d in basis]).reshape_as(point)


def primitive_check():
    n, p = 3, 2
    centers = torch.tensor([-1.9, -.1, 2.8], dtype=DTYPE, requires_grad=True)
    result = []
    for inverse in (False, True):
        for case in ("ordinary", "all_collide", "zero_payload", "repeated_absmax"):
            q = torch.randn(1, n, dtype=DTYPE)
            k = torch.randn(1, n, dtype=DTYPE)
            v = torch.randn(1, 2 * n, p, dtype=DTYPE)
            if case == "all_collide":
                q.fill_(.07)
                k.fill_(.07)
            if case == "zero_payload":
                v.zero_()
            if case == "repeated_absmax":
                v[..., 0] = REACH
                v[..., 1] = -REACH
            point = put_flat(q, k, v).requires_grad_()
            def ambient(t, locations=centers):
                q_in, k_in, v_in = split_flat(t, n, p)
                out, _ = slot_transport(q_in, k_in, v_in, locations, REACH, inverse)
                return put_flat(q_in, k_in, out)
            output, ld = slot_transport(q, k, v, centers, REACH, inverse)
            roundtrip, ild = slot_transport(q, k, output, centers, REACH, not inverse)
            truth = reference(q.numpy(), k.numpy(), v.numpy(), centers.detach().numpy(), inverse)
            jacobian = torch.autograd.functional.jacobian(ambient, point, vectorize=True)
            sign, exact_ld = torch.linalg.slogdet(jacobian)
            direction = torch.randn_like(point)
            objective = (ambient(point) * direction).sum()
            automatic = torch.autograd.grad(objective, (point, centers))
            approx_input = finite_grad(lambda x: (ambient(x) * direction).sum(), point.detach())
            approx_center = finite_grad(lambda t: (ambient(point, t) * direction).sum(), centers.detach())
            row = {"case": case, "inverse": inverse, "numpy_state": float(np.max(np.abs(truth - output.detach().numpy()))),
                   "composition": float((roundtrip - v).abs().max().detach()), "sign": float(sign),
                   "ambient_ld_error": float((exact_ld - ld).abs().max()), "ld_cycle": float((ld + ild).abs().max()),
                   "input_fd_error": float((approx_input - automatic[0]).abs().max().detach()),
                   "centers_fd_error": float((approx_center - automatic[1]).abs().max().detach())}
            assert row["sign"] == 1 and max(row[k] for k in ("ambient_ld_error", "composition", "numpy_state")) < 1e-12
            assert max(row["input_fd_error"], row["centers_fd_error"]) < 1e-7
            result.append(row)
    return result


def complete_checks():
    model = StableSlotFlow(6, reach=REACH, spacing=2.3).double()
    params = list(model.named_parameters())
    result = []
    for inverse in (False, True):
        for scale in (.3, 2., 12.):
            x = (scale * torch.randn(1, 3, 6, dtype=DTYPE)).requires_grad_()
            out, ld = model(x, inverse)
            reread, ild = model(out, not inverse)
            jac = torch.autograd.functional.jacobian(lambda v: model(v, inverse)[0], x, vectorize=True).reshape(18, 18)
            sign, exact = torch.linalg.slogdet(jac)
            tangent = torch.randn_like(x)
            def objective(v):
                state, determinant = model(v, inverse)
                return (state * tangent).sum() + .23 * determinant.sum()
            gx, *gradients = torch.autograd.grad(objective(x), (x, *[value for _, value in params]))
            actual_fd = finite_grad(objective, x.detach())
            err = {}
            with torch.no_grad():
                for (name, value), gradient in zip(params, gradients, strict=True):
                    origin = value.clone()
                    d = torch.randn_like(value)
                    d /= d.norm()
                    value.copy_(origin + 2e-6 * d)
                    above = objective(x)
                    value.copy_(origin - 2e-6 * d)
                    below = objective(x)
                    value.copy_(origin)
                    err[name] = float(((above - below) / 4e-6 - (d * gradient).sum()).abs())
            row = {"scale": scale, "inverse": inverse, "roundtrip": float((reread - x).abs().max().detach()),
                   "ld_cycle": float((ld + ild).abs().max().detach()), "sign": float(sign),
                   "ambient_logdet": float((ld - exact).abs().max().detach()),
                   "input_fd": float((actual_fd - gx).abs().max().detach()), "parameter_fd": err,
                   "condition": float(torch.linalg.cond(jac))}
            assert sign == 1 and max(row[k] for k in ("roundtrip", "ld_cycle", "ambient_logdet")) < 1e-10
            assert max(row["input_fd"], max(err.values())) < 1e-6
            result.append(row)
    return result


def kernel_timing(action, device):
    synchronize = torch.cuda.synchronize if device.type == "cuda" else lambda: None
    for _ in range(3):
        action()
    synchronize()
    samples = []
    for _ in range(7):
        start = time.perf_counter()
        for _ in range(4):
            action()
        synchronize()
        samples.append(250 * (time.perf_counter() - start))
    return statistics.median(samples)


def metrics(x, y):
    difference = y - x
    return {"rms_move": float(difference.square().mean().sqrt()),
            "receive_rms": float(y[:, :y.shape[1] // 2].square().mean().sqrt()),
            "absolute_l2": float(difference.norm()), "max_vector_move": float(difference.norm(dim=-1).max())}


@torch.no_grad()
def scaling():
    result = []
    for n in (4, 8, 16, 32, 64, 128, 256):
        centers = (torch.arange(n, dtype=DTYPE) - (n - 1) / 2) * SPACING
        donors = torch.ones(1, n, 4, dtype=DTYPE) / 2
        signs = 1 - 2 * (torch.arange(n) % 2)
        for mode in ("separate", "bounded", "one_slot"):
            q = centers if mode == "separate" else torch.linspace(-2., 2., n, dtype=DTYPE)
            if mode == "one_slot":
                q = torch.ones_like(q) * (SPACING / 2)
            q, k = q[None], q.flip(0)[None]
            weight = slot_weights(q, centers)
            dense = weight @ slot_weights(k, centers).mT
            for kind in ("constant", "alternating"):
                r = donors if kind == "constant" else signs[None, :, None] * donors
                v = torch.cat((torch.zeros_like(r), r), dim=1)
                out, _ = slot_transport(q, k, v, centers, REACH)
                original, _ = slot_transport(q, k, out, centers, REACH, inverse=True)
                row = {"n": n, "addresses": mode, "payload": kind, "row_mass": float(dense.sum(-1).max()),
                       "slot": metrics(v, out), "roundtrip": float((original - v).abs().max())}
                if mode == "separate":
                    guarded, _ = guarded_transport(q, k, v, v.new_tensor(1.), v.new_tensor(0.), guard_radius=1.)
                    row["whole_sequence_guard"] = metrics(v, guarded)
                    row["retrieval_alignment"] = float(torch.nn.functional.cosine_similarity(
                        out[:, :n].flatten(), r.flip(1).flatten(), dim=0))
                if mode == "one_slot" and kind == "alternating":
                    assert row["slot"]["rms_move"] < 1e-12
                assert row["roundtrip"] < 1e-12
                result.append(row)
    return result


@torch.no_grad()
def timings():
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    result = []
    for device in devices:
        for n in (8, 32, 128, 256):
            q = torch.randn(4, n, device=device)
            k = torch.randn_like(q)
            v = torch.randn(4, 2 * n, 8, device=device)
            c = (torch.arange(n, device=device) - (n - 1) / 2) * SPACING
            for inverse in (False, True):
                def apply():
                    return slot_transport(q, k, v, c, REACH, inverse)
                identity, ld = slot_transport(q, k, apply()[0], c, REACH, not inverse)
                result.append({"device": str(device), "tokens": n, "batch": 4, "payload_width": 8, "inverse": inverse,
                               "mean_of_four_median_ms": kernel_timing(apply, device),
                               "fp32_roundtrip": float((identity - v).abs().max()), "ld": float(ld.abs().max())})
    return result


def scalar_boundaries():
    x = torch.tensor([-1000., -4.00000001, -4., -3.99999999, 0., 3.99999999, 4., 4.00000001, 1000.],
                     dtype=DTYPE, requires_grad=True)
    gain = torch.tensor(-.47, dtype=DTYPE)
    out, ld = hyperbolic_stretch(x, gain)
    reread = hyperbolic_stretch(out, -gain)[0]
    slopes = torch.autograd.grad(out.sum(), x)[0]
    return {"state_closure": float((reread - x).abs().max().detach()), "ld_vs_gradient": float((ld - slopes.log()).abs().max().detach())}


def main():
    torch.manual_seed(932721)
    torch.set_num_threads(2)
    result = {"sha256_source": hashlib.sha256(SOURCE.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
              "torch": str(torch.__version__), "cpu": platform.processor(), "cpu_threads": torch.get_num_threads(),
              "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
              "primitive": primitive_check(), "complete": complete_checks(), "hyperbolic_switch": scalar_boundaries(),
              "scaling": scaling(), "timing": timings()}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
