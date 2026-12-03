import json
import math
from pathlib import Path

import numpy as np
import torch

from src.candidates.isolated_pair import isolated_pair_transport, isolation_strength


OUTPUT = Path(__file__).with_suffix(".json")
DTYPE = torch.float64


def numpy_oracle(q, k, u, v, reach, inverse):
    def gate(t, low, high):
        x = np.clip((t - low) / (high - low), 0., 1.)
        return 1 - 10 * x ** 3 + 15 * x ** 4 - 6 * x ** 5

    def eligible(points):
        return [gate(sum(math.exp(-math.sqrt(1 + np.sum((a - b) ** 2)))
                         for j, b in enumerate(points) if j != i), .04, .09) for i, a in enumerate(points)]

    qg, kg = eligible(q), eligible(k)
    x, y = u.copy(), v.copy()
    for i, a in enumerate(q):
        for j, b in enumerate(k):
            proximity = gate(np.sum((a - b) ** 2), 1 / 16, 1.)
            energy = np.dot(u[i], u[i]) + np.dot(v[j], v[j])
            angle = math.pi / 2 * qg[i] * kg[j] * proximity / math.hypot(1., max(0., energy / reach ** 2 - 1) ** 2)
            if angle:
                alpha = -angle if inverse else angle
                x[i] = math.cos(alpha) * u[i] + math.sin(alpha) * v[j]
                y[j] = math.cos(alpha) * v[j] - math.sin(alpha) * u[i]
    return x, y


def split(t, shapes):
    return [v.reshape(shape) for v, shape in zip(t.split([math.prod(s) for s in shapes]), shapes, strict=True)]


def ambient_tests():
    result = []
    for case in ("transition", "collision", "zero_with_plateau"):
        for inverse in (False, True):
            q = torch.tensor([[0., .1], [3.3, .11], [7., -.1]], dtype=DTYPE)[None]
            k = torch.tensor([[.45, .05], [3.64, .18], [7.09, -.12], [13., -.3]], dtype=DTYPE)[None]
            u = 2.8 * torch.randn(1, 3, 3, dtype=DTYPE)
            v = 2.8 * torch.randn(1, 4, 3, dtype=DTYPE)
            if case == "collision":
                q[:, 1] = q[:, 0]
                k[:, 1] = k[:, 0]
            if case == "zero_with_plateau":
                q *= 2
                k[:, :3] = q
                k[:, 3] = 90
                u.zero_()
                v.zero_()
            shapes = [t.shape for t in (q, k, u, v)]
            flattened = torch.cat([t.flatten() for t in (q, k, u, v)]).requires_grad_()
            def production(t):
                a, b, x, y = split(t, shapes)
                ox, oy, _ = isolated_pair_transport(a, b, x, y, inverse=inverse)
                return torch.cat((a.flatten(), b.flatten(), ox.flatten(), oy.flatten()))
            def reference(t):
                a, b, x, y = [s[0].numpy() for s in split(t.detach(), shapes)]
                ox, oy = numpy_oracle(a, b, x, y, 3., inverse)
                return np.concatenate([w.ravel() for w in (a, b, ox, oy)])
            jac = torch.autograd.functional.jacobian(production, flattened, vectorize=True)
            basis = torch.eye(len(flattened), dtype=DTYPE)
            eps = 2e-6
            fd = np.stack([(reference(flattened + eps * direction) - reference(flattened - eps * direction)) / (2 * eps)
                           for direction in basis], axis=-1)
            true = reference(flattened)
            moved = production(flattened)
            a, b, ox, oy = split(moved, shapes)
            rx, ry, ild = isolated_pair_transport(a, b, ox, oy, inverse=not inverse)
            sign, determinant = torch.linalg.slogdet(jac)
            row = {"case": case, "inverse": inverse, "numpy_state_error": float(np.max(np.abs(true - moved.detach().numpy()))),
                   "ambient_jacobian_fd_error": float(np.max(np.abs(fd - jac.detach().numpy()))),
                   "ambient_logdet_error": float(determinant.abs()), "orientation": float(sign), "inverse_ld": float(ild),
                   "two_sided_state": max(float((rx - u).abs().max().detach()), float((ry - v).abs().max().detach())),
                   "condition": float(torch.linalg.cond(jac)), "dimension": jac.size(0)}
            assert row["orientation"] == 1 and max(row[k] for k in ("ambient_logdet_error", "numpy_state_error", "two_sided_state")) < 2e-12
            assert row["ambient_jacobian_fd_error"] < 2e-7
            result.append(row)
    return result


def oracle_validation():
    result = []
    for dtype in (torch.float32, torch.float64):
        for n in (4, 16, 64, 256):
            rotation = torch.linalg.qr(torch.randn(5, 5, dtype=dtype)).Q
            axis = torch.zeros(n, 5, dtype=dtype)
            axis[:, 0] = 9 * (torch.arange(n, dtype=dtype) - n / 2)
            axis[:, 1:] = torch.rand(n, 4, dtype=dtype)
            queries = axis @ rotation + torch.tensor([100., -737., 552., 26., -13.], dtype=dtype)
            perm = torch.randperm(n)
            keys = queries[perm] + .04 * torch.tanh(torch.randn_like(queries))
            u = torch.nn.functional.normalize(torch.randn(1, n, 16, dtype=dtype), dim=-1)
            v = torch.nn.functional.normalize(torch.randn_like(u), dim=-1)
            ox, oy, _ = isolated_pair_transport(queries[None], keys[None], u, v)
            rx, ry, _ = isolated_pair_transport(queries[None], keys[None], ox, oy, inverse=True)
            assert torch.equal(ox, v[:, perm.argsort()]) and torch.equal(oy, -u[:, perm])
            assert torch.equal(rx, u) and torch.equal(ry, v)
            diff = torch.cat((ox - u, oy - v), dim=-2)
            result.append({"tokens": n, "dtype": str(dtype), "address_width": 5, "payload_width": 16,
                           "rms_displacement": float(diff.square().mean().sqrt()),
                           "exact_swap": True, "exact_recovery": True, "address_diameter": float(torch.pdist(queries).max())})
    return result


def degeneracies():
    q = (.05 * torch.randn(1, 16, 3, dtype=DTYPE)).requires_grad_()
    k = (.05 * torch.randn_like(q)).requires_grad_()
    u = torch.randn(1, 16, 5, dtype=DTYPE)
    v = torch.randn_like(u)
    ox, oy, _ = isolated_pair_transport(q, k, u, v)
    gx, gy = torch.autograd.grad((ox * v + oy * u).sum(), (q, k))
    report = {"crowded_unchanged": torch.equal(ox, u) and torch.equal(oy, v),
              "crowded_address_gradient": float(max(gx.abs().max(), gy.abs().max()))}
    for dtype, large in ((torch.float32, 3e38), (torch.float64, 1e308)):
        addresses = torch.tensor([[[large], [-large], [20.]]], dtype=dtype)
        key = addresses.flip(1)
        left = torch.full((1, 3, 2), large, dtype=dtype)
        right = -left
        out_left, out_right, ld = isolated_pair_transport(addresses, key, left, right)
        assert torch.isfinite(out_left).all() and torch.isfinite(out_right).all() and torch.isfinite(ld).all()
        left_small = torch.tensor([[[.25], [-.5], [.75]]], dtype=dtype, requires_grad=True)
        right_small = torch.tensor([[[-.75], [.25], [1.]]], dtype=dtype, requires_grad=True)
        q_test, k_test = addresses.requires_grad_(), key.requires_grad_()
        gate = isolation_strength(q_test)
        ox, oy, _ = isolated_pair_transport(q_test, k_test, left_small, right_small)
        swapped = torch.equal(ox, right_small.flip(1)) and torch.equal(oy, -left_small.flip(1))
        grads = torch.autograd.grad((ox + 2 * oy).sum(), (q_test, k_test, left_small, right_small))
        assert bool(torch.isinf(q_test[:, 0] - q_test[:, 1]).all()) and swapped and gate.min() == 1
        assert all(torch.isfinite(gradient).all() for gradient in grads)
        assert torch.equal(grads[2], torch.full_like(left_small, -2.)) and torch.equal(grads[3], torch.ones_like(right_small))
        report[str(dtype)] = {"extreme_input": large, "tail_bitwise_identity": torch.equal(left, out_left) and torch.equal(right, out_right),
                             "raw_subtraction_overflow": True, "minimum_isolation_gate": float(gate.min().detach()),
                             "small_payload_bitwise_swap": swapped, "all_gradients_finite": True,
                             "max_extreme_address_gradient": float(max(grads[0].abs().max(), grads[1].abs().max()))}
    assert report["crowded_unchanged"] and report["crowded_address_gradient"] == 0
    return report


def main():
    torch.manual_seed(889137)
    torch.set_num_threads(2)
    result = {"torch": str(torch.__version__), "ambient": ambient_tests(), "exact_swap": oracle_validation(),
              "degeneracies": degeneracies()}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
