import json
import math
from pathlib import Path

import numpy as np
import torch

from experiments.adaptive_hyperedge_phase_checks import audited_case, jacobian
from experiments.extensive_character_conditioning_checks import haar_matrix
from src.candidates.dyadic_character_phase import DyadicCharacterPhase


OUTPUT = Path(__file__).parent / "results" / "dyadic_guard_exponents_checks.json"
SEED = 64092
BETAS = (0.5, 0.51, 0.6, 0.75, 1.0)
BIAS = 0.7
LIMIT = 0.9
CENTER = LIMIT * math.tanh(BIAS) / math.hypot(1, math.tanh(BIAS))


class ExponentPhase(DyadicCharacterPhase):
    def __init__(self, exponent, min_span=2):
        super().__init__(include_global=False, limit=LIMIT, guard_exponent=exponent if exponent > 0.5 else None)
        self.min_span = min_span
        self.double()
        with torch.no_grad():
            self.readout.bias[0] = BIAS

    def _guard(self, positive, negative, live, span):
        if span < self.min_span:
            return torch.zeros_like(positive)
        if self.guard_exponent is not None:
            return super()._guard(positive, negative, live, span)
        log_span = math.log(span)
        positive = torch.logaddexp(torch.zeros_like(positive), positive - log_span)
        negative = torch.logaddexp(torch.zeros_like(negative), negative - log_span)
        log_guard = 0.5 * (math.log(4) - positive - negative)
        return torch.where(live, log_guard.clamp_max(0).exp(), 0)


def closure():
    x, y = (torch.randn(32, 2, dtype=torch.float64) for _ in range(2))
    simultaneous_zeros = x.clone()
    simultaneous_zeros[2:4] = 0
    result = []
    for exponent in BETAS[1:]:
        chart = ExponentPhase(exponent)
        result.append({"exponent": exponent, "normal": audited_case(chart, x, y),
                       "zero_stratum": audited_case(chart, simultaneous_zeros, y)})
    return result


def rayleigh():
    generator = np.random.default_rng(SEED + 100)
    report = []
    for size in (64, 256, 1024, 4096, 16384):
        energies = generator.exponential(size=(256, size))
        a = energies.mean(axis=-1)
        b = np.reciprocal(energies).mean(axis=-1)
        basic = 4 / ((1 + a) * (1 + b))
        guards = {str(exponent): float(np.median(basic**exponent)) for exponent in BETAS}
        report.append({"planes": size, "vectors": len(a), "median_inv_energy_over_log": float(np.median(b) / math.log(size)),
                       "median_exponent_guards": guards, "median_harmonic_guard": float(np.median(4 / (b * (1 + a)**2)))})
    assert report[-1]["median_exponent_guards"]["0.6"] > 1.5 * report[-1]["median_harmonic_guard"]
    return report


def corrective_column(exponent, planes):
    epsilon = 1 / planes
    column = np.zeros(planes)
    for level in range(1, planes.bit_length()):
        s = 2**level
        a = 1 + (epsilon**2 - 1) / s
        b = 1 + (epsilon**-2 - 1) / s
        amplitude = CENTER * (4 / ((1 + a) * (1 + b)))**exponent
        coefficient = (2 * amplitude / (1 - amplitude)) / (s * epsilon)
        column[:s // 2] += coefficient
        column[s // 2:s] -= coefficient
    column[0] *= epsilon
    return float(np.linalg.norm(column))


def outlier():
    result = []
    for planes in (8, 32, 128, 512, 2048, 8192, 32768, 131072):
        reference = {str(exponent): corrective_column(exponent, planes) for exponent in BETAS}
        record = {"planes": planes, "depth": planes.bit_length() - 1, "correction_norms": reference}
        if planes <= 32:
            matrix = haar_matrix(planes)
            span = (matrix**2).sum(axis=-1)
            angles = torch.from_numpy(matrix.T @ (math.pi / span))
            unit = torch.stack((angles.cos(), angles.sin()), dim=-1)
            radii = torch.ones_like(angles)
            radii[0] = 1 / planes
            x = unit * radii.unsqueeze(-1)
            direction = torch.zeros_like(x)
            direction[0] = torch.stack((-unit[0, 1], unit[0, 0]))
            for exponent in BETAS:
                matrix = jacobian(ExponentPhase(exponent), x)
                displacement = matrix @ direction.flatten() - direction.flatten()
                assert abs(float(torch.linalg.vector_norm(displacement)) - reference[str(exponent)]) < 2e-13
        result.append(record)
    endpoint = [row["correction_norms"]["0.5"] for row in result]
    assert endpoint[-1] > 3 * endpoint[0]
    return result


@torch.no_grad()
def zero_directions():
    base = torch.tensor(((0, 0), (0, 0), (1, 0), (1, 0)), dtype=torch.float64)
    result = []
    for exponent in BETAS:
        chart = ExponentPhase(exponent, min_span=4)
        joint = []
        for size in (1e-4, 1e-8, 1e-12, 1e-16):
            first = base.clone()
            first[0, 0] = size
            second = base.clone()
            second[1, 1] = size
            both = first + second - base
            assert chart(first)[0][2, 1] == 0 and chart(second)[0][2, 1] == 0
            predicted = float(chart(both)[0][2, 1]) / size
            joint.append(predicted)
        result.append({"exponent": exponent, "joint_derivative_quotients": joint})
    assert result[0]["joint_derivative_quotients"][-1] > 0.5
    assert result[-1]["joint_derivative_quotients"][-1] < 1e-15
    return result


def run():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    result = {"seed": SEED, "device": "cpu", "closure": closure(), "rayleigh": rayleigh(),
              "single_outlier_column": outlier(), "two_zero_directions": zero_directions()}
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    run()
