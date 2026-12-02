import json
import math
from pathlib import Path

import numpy as np
import torch

from experiments.adaptive_hyperedge_phase_checks import audited_case, jacobian, max_error


OUTPUT = Path(__file__).parent / "results" / "extensive_character_conditioning_checks.json"
LIMIT = 0.8
SEED = 64341


def haar_matrix(planes):
    rows = []
    for level in range(1, planes.bit_length()):
        span = 2**level
        for start in range(0, planes, span):
            row = np.zeros(planes)
            row[start:start + span // 2] = 1
            row[start + span // 2:start + span] = -1
            rows.append(row)
    return np.stack(rows)


def dyadic_transform(inputs, raw, direction, dynamic=False):
    peak = inputs.detach().abs().amax(dim=-1, keepdim=True)
    live = peak.squeeze(-1) > 0
    scale = torch.where(live.unsqueeze(-1), peak, 1)
    scaled = inputs / scale
    norm = torch.where(live, scaled.square().sum(dim=-1), 1).sqrt()
    unit_real, unit_imaginary = (scaled / norm.unsqueeze(-1)).unbind(-1)
    unit = torch.complex(torch.where(live, unit_real, 1), torch.where(live, unit_imaginary, 0))
    mass = 2 * (scale.squeeze(-1).log() + norm.log())
    plus, minus = mass, -mass
    energy = torch.where(live, mass.sigmoid(), 0)
    increments = []
    logdet = inputs.new_zeros(inputs.shape[:-2])
    count = 0
    span = 1
    while unit.shape[-1] > 1:
        span *= 2
        left, right = unit.unflatten(-1, (-1, 2)).unbind(-1)
        phase = left * right.conj()
        unit = left * right
        f, g = plus.unflatten(-1, (-1, 2)).unbind(-1)
        plus = torch.logaddexp(f, g)
        f, g = minus.unflatten(-1, (-1, 2)).unbind(-1)
        minus = torch.logaddexp(f, g)
        live = live.unflatten(-1, (-1, 2)).all(dim=-1)
        energy = energy.unflatten(-1, (-1, 2)).mean(dim=-1)
        log_a, log_b = plus - math.log(span), minus - math.log(span)
        guard = (math.log(4) - 2 * torch.logaddexp(torch.zeros_like(log_a), log_a) - log_b).exp()
        guard = torch.where(live, guard, 0)
        raw_level = raw[count:count + left.shape[-1]]
        if dynamic:
            raw_level = raw_level + torch.stack((0.3 * energy, -0.5 * energy.square()), dim=-1)
        center = raw_level * (1 + raw_level.square().sum(dim=-1, keepdim=True)).rsqrt()
        amplitude = torch.complex(*center.unbind(-1)) * (direction * LIMIT * guard)
        offset = amplitude.conj() * phase
        increments.append((-2 / span) * torch.atan2(offset.imag, 1 + offset.real))
        power = amplitude.abs().square()
        logdet = logdet + (torch.log1p(-power) - torch.log1p(2 * offset.real + power)).sum(-1)
        count += left.shape[-1]
    movement = torch.zeros_like(increments[-1])
    for increment in reversed(increments):
        movement = torch.stack((movement + increment, movement - increment), dim=-1).flatten(-2)
    x, y = inputs.unbind(-1)
    cosine_delta = -2 * (0.5 * movement).sin().square()
    sine = movement.sin()
    return torch.stack((x + cosine_delta * x - sine * y, y + sine * x + cosine_delta * y), dim=-1), logdet


class DyadicAudit(torch.nn.Module):
    def __init__(self, planes, dynamic=False):
        super().__init__()
        self.raw = torch.nn.Parameter(torch.randn(planes - 1, 2, dtype=torch.float64) * 0.45)
        self.dynamic = dynamic

    def forward(self, inputs):
        return dyadic_transform(inputs, self.raw, 1, self.dynamic)

    def inverse(self, outputs):
        return dyadic_transform(outputs, self.raw, -1, self.dynamic)


def dense_reference(inputs, raw, direction):
    state = inputs.numpy()
    z = state[:, 0] + 1j * state[:, 1]
    radius = abs(z)
    unit = z / radius
    matrix = haar_matrix(len(z))
    span = (matrix**2).sum(axis=-1)
    support = abs(matrix)
    assert np.array_equal(matrix @ matrix.T, np.diag(span))
    head = np.exp(1j * (matrix @ np.angle(unit)))
    a = support @ (radius**2) / span
    b = support @ (radius**-2) / span
    guard = 4 / (b * (1 + a)**2)
    base = raw.detach().numpy()
    amp = direction * LIMIT * (base[:, 0] + 1j * base[:, 1]) / np.sqrt(1 + (base**2).sum(-1)) * guard
    offset = np.conj(amp) * head
    angle = matrix.T @ ((-2 * np.angle(1 + offset)) / span)
    output = z * np.exp(1j * angle)
    logdet = (np.log1p(-abs(amp)**2) - 2 * np.log(abs(1 + offset))).sum()
    return torch.from_numpy(np.stack((output.real, output.imag), axis=-1)), logdet


def dyadic_ambient():
    cases = []
    for size in (4, 16, 64, 256):
        module = DyadicAudit(size)
        x, y = (torch.randn(size, 2, dtype=torch.float64) for _ in range(2))
        result = audited_case(module, x, y)
        for name, state, direction, transform in (("forward", x, 1, module), ("inverse", y, -1, module.inverse)):
            expected, expected_ld = dense_reference(state, module.raw, direction)
            actual, ld = transform(state)
            error = max(max_error(expected, actual), abs(float(ld.detach()) - expected_ld))
            assert error < 1e-12
            result[name + "_dense_reference_error"] = error
        cases.append({"planes": size, "ambient": result})
    dynamic = DyadicAudit(16, dynamic=True)
    x, y = (torch.randn(16, 2, dtype=torch.float64) for _ in range(2))
    nonconstant = audited_case(dynamic, x, y)
    zero = x.clone()
    zero[2] = 0
    zero[6] = 0
    at_zero = audited_case(dynamic, zero, y)
    matrix = jacobian(dynamic, zero)
    identity = torch.eye(zero.numel(), dtype=zero.dtype)
    indices = torch.tensor([4, 5, 12, 13])
    zero_columns = max_error(matrix[:, indices], identity[:, indices])
    assert zero_columns < 1e-12
    return {"cases": cases, "dynamic_context": nonconstant, "zero_planes": at_zero,
            "zero_input_jacobian_columns_error": zero_columns}


@torch.no_grad()
def top_character():
    width = 512
    raw = torch.zeros(width - 1, 2, dtype=torch.float64)
    raw[-1] = torch.tensor([1.5, 0.7], dtype=torch.float64)
    angle = 2 * math.pi * torch.rand(415, width, dtype=torch.float64)
    x = torch.stack((angle.cos(), angle.sin()), dim=-1)
    y, logdet = dyadic_transform(x, raw, 1)
    complex_y = torch.complex(*y.unbind(-1))
    complex_x = torch.complex(*x.unbind(-1))
    first, second = complex_x.unflatten(-1, (2, width // 2)).unbind(-2)
    source = first.prod(-1) * second.prod(-1).conj()
    first, second = complex_y.unflatten(-1, (2, width // 2)).unbind(-2)
    actual = first.prod(-1) * second.prod(-1).conj()
    coefficient = LIMIT * torch.complex(*raw[-1].unbind()) / (1 + raw[-1].square().sum()).sqrt()
    expected = (source + coefficient) / (1 + coefficient.conj() * source)
    head_error = max_error(actual, expected)
    condition = max_error(logdet, (1 - coefficient.abs().square()).log() - 2 * (1 + coefficient.conj() * source).abs().log())
    assert max(head_error, condition) < 1e-12
    return {"planes": width, "sample_sequences": len(x), "amplitude": float(coefficient.abs()),
            "KL_per_sequence_nats": float(-(1 - coefficient.abs().square()).log()),
            "character_error": head_error, "logdet_error": condition}


def conditioning_matrices():
    rng = np.random.default_rng(SEED + 100)
    rows = []
    for size in (16, 64, 128, 256):
        matrix = haar_matrix(size)
        support = abs(matrix)
        span = support.sum(-1)
        orthogonal = matrix / np.sqrt(span[:, None])
        for distribution in ("smooth", "heterogeneous", "single_spike"):
            if distribution == "smooth":
                radius = np.exp(rng.normal(scale=0.25, size=size))
            elif distribution == "heterogeneous":
                radius = np.exp(rng.uniform(-15, 15, size=size))
            else:
                radius = np.ones(size)
                radius[0], radius[-1] = 1e-25, 1e25
            a = (support @ (radius**2)) / span
            b = (support @ (radius**-2)) / span
            u = 1 / (1 + a)
            v = u / b
            signed = rng.choice((-1, 1), len(span))
            left = (orthogonal * radius) * u[:, None]
            right = (orthogonal / radius) * v[:, None]
            correction = left.T @ (4 * signed[:, None] * right)
            plus = support * (-16 * v / (span**1.5 * (1 + a)))[:, None] * radius
            minus = support * (8 * v / (span**1.5 * b))[:, None] / radius**3
            observed = {"analysis_u": np.linalg.norm(left, 2), "analysis_v": np.linalg.norm(right, 2),
                        "angular_guarded": np.linalg.norm(correction, 2), "plus_guard_derivative": np.linalg.norm(plus, 2),
                        "minus_guard_derivative": np.linalg.norm(minus, 2)}
            assert observed["analysis_u"] < math.sqrt(129 / 2)
            assert observed["analysis_v"] < math.sqrt(129 / 2)
            assert observed["plus_guard_derivative"] < 8 / math.sqrt(3)
            assert observed["minus_guard_derivative"] < math.sqrt(64 / (1 - 2**-0.5))
            rows.append({"planes": size, "radii": distribution, **{k: float(v) for k, v in observed.items()}})
    return rows


def cycle_controls():
    rng = np.random.default_rng(SEED + 101)
    rows = []
    for heads in (8, 64, 256, 4096):
        radius = rng.rayleigh(size=(256, heads, 2))
        edge_r = np.concatenate((radius, np.roll(radius, 1, axis=-2)), axis=-1)
        a = (edge_r**2).mean(-1)
        b = (edge_r**-2).mean(-1)
        harmonic = 4 / (b * (1 + a)**2)
        soft = (edge_r / np.sqrt(0.15**2 + edge_r**2)).prod(-1) / np.sqrt(1 + 0.1 * (edge_r**2).sum(-1))
        bonus_h = -0.5 * np.log1p(-(0.7 * harmonic)**2).mean(axis=-1)
        bonus_s = -0.5 * np.log1p(-(0.7 * soft)**2).mean(axis=-1)
        rows.append({"heads": heads, "draws": len(radius), "harmonic_guard_median": float(np.median(harmonic)),
                     "soft_guard_median": float(np.median(soft)),
                     "harmonic_mean_gain_nats_per_plane": float(bonus_h.mean()),
                     "soft_mean_gain_nats_per_plane": float(bonus_s.mean()),
                     "harmonic_per_plane_sd_across_radius_vectors": float(bonus_h.std()),
                     "soft_per_plane_sd_across_radius_vectors": float(bonus_s.std())})
    partitions = []
    for size in (8, 64, 256):
        identity = np.eye(size)
        shifted = np.roll(identity, 1, axis=0)
        assert np.linalg.matrix_rank(identity + shifted) == np.linalg.matrix_rank(identity - shifted) == size - 1
        shifted[:, 0] *= -1
        matrix = identity + shifted
        sigma = np.linalg.svd(matrix, compute_uv=False)[-1]
        measured = 2 * np.sin(np.pi / (2 * size))
        assert abs(sigma - measured) < 1e-12
        dense_count = int(np.count_nonzero(np.linalg.inv(matrix)))
        assert dense_count == size**2
        partitions.append({"heads": size, "least_singular": float(sigma), "closed_form": float(measured),
                           "nonzero_inverse_entries": dense_count})
    return {"guard_comparison": rows, "bank_partitions": partitions}


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    payload = {"seed": SEED, "device": "cpu", "torch": torch.__version__, "numpy": np.__version__,
               "dyadic_ambient": dyadic_ambient(), "top_character": top_character(),
               "conditioning_matrices": conditioning_matrices(), "cycle_controls": cycle_controls()}
    OUTPUT.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
