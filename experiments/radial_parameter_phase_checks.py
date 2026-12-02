import json
import math
from pathlib import Path

import numpy as np
import sympy as sp
import torch
from numpy.polynomial import chebyshev as cheb

from src.candidates.periodic_mobius import PeriodicMobius


ROOT = Path(__file__).parent / "results"
RADIUS_BOX = (0.35, 2.2)
VALUE_SLOPE = 0.35
FEATURES = 3
DEGREES = (2, 4, 8, 12, 16)


def bracket(left, right):
    p, v = left
    q, w = right
    return p + q, v.dot(q) * w - w.dot(p) * v


def symbolic_checks():
    a, b, h_i, h_j, h_k = sp.symbols("a b h_i h_j h_k", positive=True)
    i, j, k = tuple(sp.eye(3).col(n) for n in range(3))
    angle = bracket((i - j, a * i - b * j), (j, j))
    assert angle == (i, a * i - 2 * b * j)
    shear = bracket(angle, (i, i))
    assert shear == (2 * i, 2 * b * j)
    carrier = bracket(shear, (j, j))
    assert carrier == (2 * i + j, 2 * b * j)
    zero = sp.zeros(3, 1)
    p, v = bracket((zero, h_i * i), carrier)
    p, v = bracket((zero, h_j * j), (p, v / 2))
    assert (p, v) == (2 * i + j, 2 * b * h_i * h_j * j)
    p, v = bracket((-j, j), (carrier[0], carrier[1] / (2 * b)))
    p, v = bracket((p, v / 2), (-i, i))
    assert (p, v / -2) == (i, j)
    all_nonzero = (i + j + k, j)
    for axis, radial, multiplicity in ((i, h_i, 2), (j, h_j, 1), (k, h_k, 3)):
        for _ in range(multiplicity):
            all_nonzero = bracket((zero, radial * axis), all_nonzero)
    for axis in (i, k, j):
        all_nonzero = bracket((-axis, j), all_nonzero)
    assert all_nonzero == (zero, 2 * h_i**2 * h_j * h_k**3 * j)
    return {"cancelled_edge_coefficient": str(shear[1][1]),
            "weighted_carrier_coefficient": str(2 * b * h_i * h_j),
            "zero_frequency_radial_coefficient": str(all_nonzero[1][1] / 2)}


def power(radius):
    return radius**2 / (1 + radius**2)


def gate(radius):
    p = power(radius)
    return 4 * p * (1 - p)


def gate_derivative(radius):
    return 8 * radius * (1 - radius**2) / (1 + radius**2)**3


def coordinate(radius):
    return np.tanh(VALUE_SLOPE * power(radius))


def coordinate_derivative(radius):
    return 2 * VALUE_SLOPE * radius * (1 - coordinate(radius)**2) / (1 + radius**2)**2


def radius_from_coordinate(value):
    p = np.arctanh(value) / VALUE_SLOPE
    return np.sqrt(p / (1 - p))


def edge_weight(first, second):
    r_norm = np.sqrt(1 + first**2)
    s_norm = np.sqrt(1 + second**2)
    return 2 * first * second / (r_norm * s_norm * (r_norm + s_norm))


def fit_chebyshev_2d(nodes, values, degree):
    basis = cheb.chebvander(nodes, degree)
    return np.linalg.solve(basis, np.linalg.solve(basis, values).T).T


def reciprocal_checks():
    low, high = RADIUS_BOX
    radial_grid = np.linspace(low, high, 41)
    first, second = np.meshgrid(radial_grid, radial_grid, indexing="ij")
    hlo, hhi = coordinate(low), coordinate(high)
    hmid, hhalf = (hhi + hlo) / 2, (hhi - hlo) / 2
    x, y = (coordinate(first) - hmid) / hhalf, (coordinate(second) - hmid) / hhalf
    zlo = min(gate(low), gate(high))**2
    zmid, zhalf = (1 + zlo) / 2, (1 - zlo) / 2
    g, dg = gate(radial_grid), gate_derivative(radial_grid)
    z = (g**2 - zmid) / zhalf
    b = edge_weight(first, second)
    db_first = edge_weight(first + 1e-30j, second).imag / 1e-30
    db_second = edge_weight(first, second + 1e-30j).imag / 1e-30
    rows = []
    for degree in DEGREES:
        nodes = cheb.chebpts1(degree + 1)
        local_coefficients = cheb.chebfit(nodes, (zmid + zhalf * nodes)**(-0.5), degree)
        local = cheb.chebval(z, local_coefficients)
        dp_local = cheb.chebval(z, cheb.chebder(local_coefficients)) * 2 * g * dg / zhalf
        h_nodes = hmid + hhalf * nodes
        radii_nodes = radius_from_coordinate(h_nodes)
        edge_pieces = 1 / edge_weight(radii_nodes[:, None], radii_nodes[None, :])
        edge_coefficients = fit_chebyshev_2d(nodes, edge_pieces, degree)
        edge = cheb.chebval2d(x, y, edge_coefficients)
        dp_first = cheb.chebval2d(x, y, cheb.chebder(edge_coefficients, axis=0))
        dp_second = cheb.chebval2d(x, y, cheb.chebder(edge_coefficients, axis=1))
        dp_first *= coordinate_derivative(first) / hhalf
        dp_second *= coordinate_derivative(second) / hhalf
        rows.append({"degree_per_coordinate": degree, "local_value_residual": float(np.max(np.abs(g * local - 1))),
                     "local_radial_derivative_residual": float(np.max(np.abs(dg * local + g * dp_local))),
                     "edge_value_residual": float(np.max(np.abs(b * edge - 1))),
                     "edge_radial_derivative_residual": float(max(np.max(np.abs(db_first * edge + b * dp_first)),
                                                                 np.max(np.abs(db_second * edge + b * dp_second))))})
    assert rows[-1]["local_value_residual"] < 1e-5
    assert rows[-1]["edge_value_residual"] < 1e-5
    assert rows[-1]["edge_radial_derivative_residual"] < 0.003
    return {"radius_box": [low, high], "value_slope": VALUE_SLOPE, "rows": rows}


def phase_fixture():
    scales = torch.tensor([[0.35, 0.6, 2.2], [1.1, 0.35, 1.5], [2.2, 1.9, 0.4], [1.4, 0.8, 0.9]],
                          dtype=torch.float64)
    angles = torch.tensor([[-2.2, 0.3, 1.4], [0.7, -1.75, -0.5], [2.3, 0.4, 1.15], [1.1, 1.2, -2.0]],
                          dtype=torch.float64)
    return scales, angles, torch.stack((scales * angles.cos(), scales * angles.sin()), dim=-2)


def local_module(feature, axis, strength, weighted):
    module = PeriodicMobius(FEATURES, orders=(1,), heads=1, width=1).double()
    with torch.no_grad():
        module.project.weight.zero_()
        module.project.bias.zero_()
        if weighted:
            module.project.weight[2, feature] = math.atanh(VALUE_SLOPE * math.sqrt(FEATURES))
            module.readout.weight[2 * feature + axis, 0] = strength
        else:
            module.base[feature, 0, axis] = strength
    return module


def angular_difference(first, second):
    z = torch.complex(first[..., 0, :], first[..., 1, :])
    w = torch.complex(second[..., 0, :], second[..., 1, :])
    return torch.angle(z * w.conj())


def check_module(feature, axis, weighted, radii, angles, state):
    positive = local_module(feature, axis, 1e-5, weighted)
    negative = local_module(feature, axis, -1e-5, weighted)
    with torch.no_grad():
        difference = angular_difference(positive(state)[0], negative(state)[0]) / (2e-5)
        amplitude = positive.limit * gate(radii[:, feature])
        if weighted:
            amplitude = amplitude * torch.tanh(VALUE_SLOPE * power(radii[:, feature])) / math.sqrt(FEATURES)
        expected = torch.zeros_like(difference)
        expected[:, feature] = 2 * amplitude * (angles[:, feature].cos() if axis else -angles[:, feature].sin())
        error = float((difference - expected).abs().max())
    assert error < 1e-9
    return error


def module_checks():
    radii, angles, state = phase_fixture()
    rows = [{"feature": feature, "axis": axis, "value_read": weighted,
             "tangent_max_abs_error": check_module(feature, axis, weighted, radii, angles, state)}
            for feature in range(FEATURES) for axis in (0, 1) for weighted in (False, True)]
    module = local_module(1, 1, 0.5, True)
    x = state[0]
    y = state[2]
    f_x, fx_ld = module(x)
    g_y, gy_ld = module.inverse(y)
    f_jac = torch.autograd.functional.jacobian(lambda source: module(source)[0], x, vectorize=True)
    g_jac = torch.autograd.functional.jacobian(lambda source: module.inverse(source)[0], y, vectorize=True)
    state_error = max((module.inverse(f_x)[0] - x).abs().max(), (module(g_y)[0] - y).abs().max())
    dimension = x.numel()
    logdet_error = max((fx_ld - torch.linalg.slogdet(f_jac.reshape(dimension, dimension)).logabsdet).abs(),
                       (gy_ld - torch.linalg.slogdet(g_jac.reshape(dimension, dimension)).logabsdet).abs())
    state_error = float(state_error.detach())
    logdet_error = float(logdet_error.detach())
    assert state_error < 1e-12
    assert logdet_error < 1e-12
    return {"fixtures": len(state), "field_rows": rows,
            "max_forward_inverse_state_error": state_error, "max_ambient_logdet_error": logdet_error}


def commutator_checks():
    radii, angles, state = phase_fixture()
    rows = []
    feature = 0
    for step in (0.02, 0.01, 0.005, 0.0025):
        x_map = local_module(feature, 0, step, False)
        y_map = local_module(feature, 1, step, True)
        with torch.no_grad():
            end, _ = y_map.inverse(x_map.inverse(y_map(x_map(state)[0])[0])[0])
            actual = angular_difference(end, state) / step**2
            expected = 4 * x_map.limit * y_map.limit * gate(radii[:, feature])**2
            expected *= torch.tanh(VALUE_SLOPE * power(radii[:, feature])) / math.sqrt(FEATURES)
            error = float((actual[:, feature] - expected).abs().max())
            unrelated = float(actual[:, 1:].abs().max())
        rows.append({"step": step, "weighted_radial_drift_residual": error, "other_phases_residual": unrelated,
                     "smallest_predicted_drift": float(expected.min()), "largest_predicted_drift": float(expected.max())})
    assert rows[-1]["weighted_radial_drift_residual"] < 0.002
    assert rows[-1]["weighted_radial_drift_residual"] < rows[0]["weighted_radial_drift_residual"] / 4
    return rows


def main():
    torch.manual_seed(71051)
    torch.set_num_threads(2)
    report = {"torch": str(torch.__version__), "numpy": str(np.__version__), "sympy": str(sp.__version__),
              "symbolic": symbolic_checks(), "reciprocals": reciprocal_checks(), "module": module_checks(),
              "weighted_commutator": commutator_checks()}
    path = ROOT / "radial_parameter_phase_checks.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
