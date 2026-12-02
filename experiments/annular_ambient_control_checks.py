import json
import math
from pathlib import Path

import numpy as np
import sympy as sp
import torch
from scipy.integrate import solve_ivp

from src.candidates.compact_pair_radial import CompactPairRadialTransport
from src.candidates.periodic_mobius import PeriodicMobius


ROOT = Path(__file__).parent / "results"
FEATURES = 3
INNER = (0.25, 7.85)
OUTER = (0.125, 8.5)
W = (INNER[1] - INNER[0]) / 4
SLOPE = 0.3
DEVIATION = 0.72
LIMIT = 0.85
STEPS = (0.04, 0.02, 0.01, 0.005)


def radial_gain(radius):
    return DEVIATION * (radius - INNER[0])**2 / (4 * W)


def radial_gain_derivative(radius):
    return DEVIATION * (radius - INNER[0]) / (2 * W)


def phase_gate(radius):
    return 4 * radius**2 / (1 + radius**2)**2


def phase_gate_derivative(radius):
    return 8 * radius * (1 - radius**2) / (1 + radius**2)**3


def fixture():
    radii = torch.tensor([[0.5, 0.85, 1.4], [1.7, 0.55, 1.2], [1.4, 1.75, 0.65],
                          [1.1, 1.5, 1.84], [0.8, 0.65, 1.52]], dtype=torch.float64)
    angles = torch.tensor([[-2.2, 0.3, 1.4], [0.7, -1.75, -0.5], [2.3, 0.4, 1.15],
                           [1.1, 1.2, -2.0], [0, math.pi / 2, math.pi]], dtype=torch.float64)
    return radii, angles, torch.stack((radii * angles.cos(), radii * angles.sin()), dim=-2)


def radial_module(feature, reader, strength):
    module = CompactPairRadialTransport(FEATURES, heads=1, width=1, bins=4, inner=INNER, outer=OUTER,
                                        max_deviation=DEVIATION).double()
    with torch.no_grad():
        module.project.weight.zero_()
        module.project.bias.zero_()
        if reader == "constant":
            module.base_table[feature, 0] = strength
            module.base_table[feature, 2] = -strength
        else:
            coordinate = feature if reader == "cos" else feature + FEATURES
            module.project.weight[2, coordinate] = math.atanh(SLOPE * math.sqrt(2 * FEATURES))
            module.readout.weight[3 * feature, 0] = strength
            module.readout.weight[3 * feature + 2, 0] = -strength
    return module


def angular_module(feature, strength):
    module = PeriodicMobius(FEATURES, orders=(1,), heads=1, width=1, limit=LIMIT).double()
    with torch.no_grad():
        module.project.weight.zero_()
        module.project.bias.zero_()
        module.base[feature, 0, 0] = strength
    return module


def radius(state):
    return torch.hypot(state[..., 0, :], state[..., 1, :])


def angular_difference(first, second):
    z = torch.complex(first[..., 0, :], first[..., 1, :])
    w = torch.complex(second[..., 0, :], second[..., 1, :])
    return torch.angle(z * w.conj())


def symbolic_checks():
    f, f_r, q, c, dc_1, dc_2, h = sp.symbols("f f_r q c dc_1 dc_2 h", real=True)
    angular_then_radial = sp.Matrix([q * f * dc_1, 0])
    radial_then_angular = sp.Matrix([0, q * c * f_r])
    bracket = angular_then_radial - radial_then_angular
    assert bracket == sp.Matrix([q * f * dc_1, -q * c * f_r])
    controls = tuple(h * dc / (q * (dc_1**2 + dc_2**2)) for dc in (dc_1, dc_2))
    combined = sp.simplify(sum(q * f_k * dc for f_k, dc in zip(controls, (dc_1, dc_2))))
    assert combined == h
    return {"radial_bracket_coefficient": str(bracket[0]), "vertical_bracket_coefficient": str(bracket[1]),
            "two_reader_reconstruction": str(combined)}


def evaluate_radial_control(feature, reader, radii, phases, state):
    step = 1e-5
    positive = radial_module(feature, reader, step)
    negative = radial_module(feature, reader, -step)
    with torch.no_grad():
        difference = (radius(positive(state)[0]) - radius(negative(state)[0])) / (2 * step)
        expected = torch.zeros_like(difference)
        weight = torch.ones_like(radii[:, feature])
        if reader != "constant":
            harmonic = phases[:, feature].cos() if reader == "cos" else phases[:, feature].sin()
            weight = torch.tanh(SLOPE * harmonic) / math.sqrt(FEATURES)
        expected[:, feature] = radial_gain(radii[:, feature]) * weight
        tangent_error = float((difference - expected).abs().max())
        strength = 0.65
        finite = radial_module(feature, reader, strength)
        mapped = finite(state)[0]
        u = strength if reader == "constant" else math.tanh(strength) * weight
        u = radii.new_tensor(u) if reader == "constant" else u
        displacement_error = float((radius(mapped)[:, feature] - radii[:, feature]
                                    - radial_gain(radii[:, feature]) * torch.tanh(u)).abs().max())
        phase_error = float(angular_difference(mapped, state).abs().max())
    assert tangent_error < 5e-10
    assert displacement_error < 1e-12
    assert phase_error < 1e-12
    return {"feature": feature, "reader": reader, "max_radial_tangent_error": tangent_error,
            "max_finite_displacement_error": displacement_error, "max_phase_drift": phase_error}


def evaluate_module_inverse(state):
    module = radial_module(1, "sin", 0.5)
    first, second = state[0], state[3]
    mapped, ld_first = module(first)
    preimage, ld_second = module.inverse(second)
    size = first.numel()
    forward_jac = torch.autograd.functional.jacobian(lambda source: module(source)[0], first, vectorize=True)
    inverse_jac = torch.autograd.functional.jacobian(lambda source: module.inverse(source)[0], second, vectorize=True)
    ld_error = max((torch.linalg.slogdet(forward_jac.reshape(size, size)).logabsdet - ld_first).abs(),
                   (torch.linalg.slogdet(inverse_jac.reshape(size, size)).logabsdet - ld_second).abs())
    inverse_error = max((module.inverse(mapped)[0] - first).abs().max(),
                        (module(preimage)[0] - second).abs().max())
    assert float(inverse_error.detach()) < 1e-12
    assert float(ld_error.detach()) < 1e-12
    return {"both_roundtrip_max_abs": float(inverse_error.detach()), "both_logdet_max_abs": float(ld_error.detach())}


def reader_value(phase, reader):
    harmonic = torch.cos(phase) if reader == "cos" else torch.sin(phase)
    derivative = -torch.sin(phase) if reader == "cos" else torch.cos(phase)
    value = torch.tanh(SLOPE * harmonic)
    return value / math.sqrt(FEATURES), SLOPE * derivative * (1 - value**2) / math.sqrt(FEATURES)


def composition(x_map, y_map, state):
    value, ld_a = x_map(state)
    value, ld_b = y_map(value)
    value, ld_c = x_map.inverse(value)
    value, ld_d = y_map.inverse(value)
    return value, ld_a + ld_b + ld_c + ld_d


def commutator_checks(radii, angles, state):
    rows = []
    feature = 1
    r, phase = radii[:, feature], angles[:, feature]
    f = -2 * LIMIT * phase_gate(r) * phase.sin()
    f_r = -2 * LIMIT * phase_gate_derivative(r) * phase.sin()
    for reader in ("cos", "sin"):
        c, c_delta = reader_value(phase, reader)
        expected_radial = radial_gain(r) * f * c_delta
        expected_angular = -radial_gain(r) * c * f_r
        curve = []
        for step in STEPS:
            x_map = angular_module(feature, step)
            y_map = radial_module(feature, reader, step)
            with torch.no_grad():
                mapped, _ = composition(x_map, y_map, state)
                dr = (radius(mapped) - radii) / step**2
                dtheta = angular_difference(mapped, state) / step**2
            curve.append({"step": step, "radial_coefficient_error": float((dr[:, feature] - expected_radial).abs().max()),
                          "angular_coefficient_error": float((dtheta[:, feature] - expected_angular).abs().max()),
                          "other_plane_error": float(max(dr[:, (0, 2)].abs().max(), dtheta[:, (0, 2)].abs().max()))})
        assert curve[-1]["radial_coefficient_error"] < curve[0]["radial_coefficient_error"] / 4
        assert curve[-1]["angular_coefficient_error"] < curve[0]["angular_coefficient_error"] / 4
        rows.append({"reader": reader, "steps": curve})
    return rows


def oracle_field(time, state):
    r, phase, _ = state
    c_unscaled = np.tanh(SLOPE * np.cos(phase))
    c = c_unscaled / np.sqrt(FEATURES)
    c_delta = -SLOPE * np.sin(phase) * (1 - c_unscaled**2) / np.sqrt(FEATURES)
    f = -2 * LIMIT * phase_gate(r) * np.sin(phase)
    f_r = -2 * LIMIT * phase_gate_derivative(r) * np.sin(phase)
    f_r_angle = -2 * LIMIT * phase_gate_derivative(r) * np.cos(phase)
    q = radial_gain(r)
    dr = f * q * c_delta
    dtheta = -q * c * f_r
    logdet = f * (radial_gain_derivative(r) + q / r) * c_delta - q * c * f_r_angle
    return np.array([dr, dtheta, logdet])


def flow_oracle_checks(radii, angles, state):
    feature = 1
    final_time = 0.12
    target = np.stack([solve_ivp(oracle_field, (0, final_time), (float(r), float(angle), 0.0),
                                 rtol=2e-13, atol=1e-14).y[:, -1]
                       for r, angle in zip(radii[:, feature], angles[:, feature])])
    truth = torch.from_numpy(target)
    target_cartesian = torch.stack((truth[:, 0] * truth[:, 1].cos(), truth[:, 0] * truth[:, 1].sin()), dim=-1)
    records = {"ordinary": [], "sign_paired": []}
    with torch.no_grad():
        for variant, rows in records.items():
            directions = (1,) if variant == "ordinary" else (1, -1)
            for layers in (8, 32, 128, 512):
                repeats = layers // (4 * len(directions))
                step = math.sqrt(final_time / (repeats * len(directions)))
                maps = [(angular_module(feature, sign * step), radial_module(feature, "cos", sign * step))
                        for sign in directions]
                current, logdet = state, state.new_zeros(len(state))
                for _ in range(repeats):
                    for x_map, y_map in maps:
                        current, change = composition(x_map, y_map, current)
                        logdet = logdet + change
                rows.append({"repeats": repeats, "exact_layers": layers, "macro_time": final_time,
                             "max_cartesian_error": float((current[..., feature] - target_cartesian).abs().max()),
                             "max_full_logdet_error": float((logdet - truth[:, 2]).abs().max())})
            assert rows[-1]["max_cartesian_error"] < rows[0]["max_cartesian_error"] / 4
            assert rows[-1]["max_full_logdet_error"] < rows[0]["max_full_logdet_error"] / 4
    for ordinary, paired in zip(records["ordinary"], records["sign_paired"]):
        assert paired["max_full_logdet_error"] < ordinary["max_full_logdet_error"]
        assert paired["max_cartesian_error"] < ordinary["max_cartesian_error"]
    return records


def main():
    torch.manual_seed(71052)
    torch.set_num_threads(2)
    radii, angles, state = fixture()
    fields = [evaluate_radial_control(i, reader, radii, angles, state)
              for i in range(FEATURES) for reader in ("constant", "cos", "sin")]
    report = {"torch": str(torch.__version__), "symbolic": symbolic_checks(),
              "fixture": {"first_spline_bin": [INNER[0], INNER[0] + W], "number_of_states": len(state)},
              "radial_fields": fields, "inversion": evaluate_module_inverse(state),
              "commutator": commutator_checks(radii, angles, state), "flow_oracle": flow_oracle_checks(radii, angles, state)}
    path = ROOT / "annular_ambient_control_checks.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
