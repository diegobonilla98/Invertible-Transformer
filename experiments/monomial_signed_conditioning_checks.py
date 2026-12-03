import json
from pathlib import Path

import torch


ROOT = Path(__file__).parent / "results"
LOWER = 0.6
UPPER = 1.5
Q_MAX = 0.8
PLATEAU = 8.0
DTYPE = torch.float64


def _step(x):
    t = x.clamp(0, 1)
    return t.square() * (3 - 2 * t)


def _divide(q):
    return q / (1 + q.abs().square()).sqrt()


def _signature(z, w, q, guarded):
    if not guarded:
        return _divide(q)
    gate = _step(PLATEAU + 1 - z.abs().square() - w.abs().square())
    return gate * _divide(q)


def _odd_even(h, signed):
    return h if signed else h.square() / (0.04 + h.abs().square()).sqrt()


def _radial(z, w, strength):
    radius = z.abs()
    active = (radius > LOWER) & (radius < UPPER)
    t = torch.where(active, (radius - LOWER) / (UPPER - LOWER), 0.5)
    potential = t.reciprocal().neg() + (1 - t).reciprocal()
    displaced = potential + strength
    transformed = 0.5 + displaced / (2 * (2 + torch.hypot(displaced, torch.full_like(displaced, 2))))
    new_radius = LOWER + (UPPER - LOWER) * transformed
    safe_radius = torch.where(active, radius, 1)
    scale = torch.where(active, new_radius / safe_radius, 1)
    derivative = t.reciprocal().square() + (1 - t).reciprocal().square()
    inverse_derivative = transformed.reciprocal().square() + (1 - transformed).reciprocal().square()
    logdet = torch.where(active, derivative.log() - inverse_derivative.log() - 3 * scale.log(), 0)
    return scale * z, w / scale.square(), logdet


def _angular(z, w, context, enable, direction):
    t = ((z.abs() - LOWER) / (UPPER - LOWER)).clamp(0, 1)
    region = 16 * (t * (1 - t)).square()
    coefficient = direction * 0.55 * context * region * enable / (1 + z.abs().square())
    denominator = 1 + coefficient.conj() * z
    spin = denominator.conj() / denominator
    logdet = torch.log1p(-(coefficient * z).abs().square()) - 2 * denominator.abs().log()
    return spin * z, spin.square() * w, logdet


def _transport(state, direction=1, signed=True, guarded=True):
    z, w = torch.view_as_complex(state.contiguous()).unbind(-1)
    q = z.square() * w.conj()
    h = _signature(z, w, q, guarded)
    remote = _odd_even(h, signed).roll(1, dims=-1)
    enable = _step(1 - q.abs().square() / Q_MAX**2)
    coefficient = 0.9 * remote + 0.1 * h
    tau = direction * enable * (0.42 * remote.real + 0.13 * h.imag)
    if direction == 1:
        z, w, angular_ld = _angular(z, w, coefficient, enable, direction)
        z, w, radial_ld = _radial(z, w, tau)
    else:
        z, w, radial_ld = _radial(z, w, tau)
        z, w, angular_ld = _angular(z, w, coefficient, enable, direction)
    return torch.view_as_real(torch.stack((z, w), -1)), angular_ld + radial_ld


def _target(state, signed=True, guarded=True, direction=1):
    return _transport(state, direction=direction, signed=signed, guarded=guarded)[0][1]


def _jacobian(function, state):
    return torch.autograd.functional.jacobian(function, state, vectorize=True)


def _audit(state):
    output, ld = _transport(state)
    recovered, inverse_ld = _transport(output, direction=-1)
    jd = _jacobian(lambda x: _transport(x)[0], state).reshape(state.numel(), state.numel())
    jp = _jacobian(lambda x: _transport(x, direction=-1)[0], output.detach()).reshape(state.numel(), state.numel())
    determinant = torch.linalg.slogdet(jd)
    parity = {
        "state_closure": float((recovered - state).abs().max()),
        "logdet_closure": float((ld + inverse_ld).abs().max()),
        "forward_full_jacobian_logdet_error": float((ld.sum() - determinant.logabsdet).abs()),
        "inverse_full_jacobian_error": float((jp @ jd - torch.eye(state.numel(), dtype=DTYPE)).abs().max()),
    }
    assert determinant.sign == 1
    assert max(parity.values()) < 2e-13
    return parity


def _sign_test(state):
    flipped = state.clone()
    flipped[0] = -flipped[0]
    comparison = {}
    for signed in (True, False):
        baseline, ld = _transport(state, signed=signed)
        modified, modified_ld = _transport(flipped, signed=signed)
        comparison[str(signed)] = {
            "recipient_state_max_abs": float((baseline[1] - modified[1]).abs().max()),
            "recipient_logdet_abs": float((ld[1] - modified_ld[1]).abs()),
        }
    assert all(value == 0 for value in comparison["False"].values())
    assert all(value > 1e-4 for value in comparison["True"].values())
    return comparison


def _tail_test():
    rows = []
    for radius in (0.8, 0.4, 0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625):
        donor = [[radius, 0.0], [0.26 / radius**2, 0.1 / radius**2]]
        state = torch.tensor([donor, [[0.91, 0.2], [0.37, -0.24]]], dtype=DTYPE)
        row = {"z_norm": radius, "w_norm": float(state[0, 1].norm())}
        for guarded in (True, False):
            for direction in (1, -1):
                result = _jacobian(lambda x: _target(x, guarded=guarded, direction=direction), state)
                block = result[:, :, 0, 0, :].reshape(4, 2)
                row[f"{guarded}_{direction}"] = float(torch.linalg.matrix_norm(block, ord=2))
        rows.append(row)
    assert rows[-1]["True_1"] == rows[-1]["True_-1"] == 0
    for direction in (1, -1):
        products = [row[f"False_{direction}"] * row["z_norm"] for row in rows]
        assert max(products) - min(products) < 1e-12
    return rows


def main():
    torch.set_num_threads(1)
    state = torch.tensor([[[0.8, 0.24], [0.36, 0.21]], [[0.91, 0.2], [0.37, -0.24]]], dtype=DTYPE)
    boundary = state.clone()
    boundary[0, 0] = torch.tensor([LOWER, 0], dtype=DTYPE)
    boundary[1, 0] = torch.tensor([UPPER, 0], dtype=DTYPE)
    singular = state.clone()
    singular[0, 0] = 0
    singular[1, 1] = 0
    report = {
        "ambient_audits": {name: _audit(value) for name, value in (("interior", state), ("annulus_boundary", boundary), ("singular", singular))},
        "remote_sign_intervention": _sign_test(state),
        "donor_fibre_tail": _tail_test(),
    }
    (ROOT / "monomial_signed_conditioning_checks.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
