import json
import math
from pathlib import Path

import mpmath as mp
import torch

from experiments.energy_tree_checks import error, jacobian_check
from src.candidates.energy_tree_dilation import DilationEnergyTreeTransport, centered_dilation


OUTPUT = Path(__file__).parent / "results" / "energy_tree_dilation_checks.json"


def scalar_oracle(x, t):
    if abs(x) >= 1:
        return x, 0.0
    with mp.workdps(75):
        x, t = mp.mpf(x), mp.mpf(t)
        v = x / (1 - x**2)
        v2 = mp.asinh(mp.exp(t) * mp.sinh(v))
        d1, d2 = (mp.sqrt(1 + 4 * item**2) for item in (v, v2))
        answer = 2 * v2 / (1 + d2)
        logdet = t + mp.log(mp.cosh(v) / mp.cosh(v2)) + mp.log(d1 * (1 + d1) / (d2 * (1 + d2)))
        return float(answer), float(logdet)


def oracle_checks():
    pivots = (0, 0.01, 0.25, 0.5, 0.83, 0.92, 0.941, 0.977, 0.9997, 1 - 2**-23, 1 - 2**-52, 1, 1.03)
    values = pivots + tuple(-point for point in pivots[1:])
    state = torch.tensor(values, dtype=torch.float64)
    maxima = {"mapped_max_abs": 0.0, "logdet_max_abs": 0.0, "parameter_derivative_max_abs": 0.0,
              "input_derivative_relative_max": 0.0}
    for time in (-16.0, -8.0, -4.0, -0.003, 0.0, 0.007, 4.0, 8.0, 16.0):
        coordinate = state.clone().requires_grad_()
        parameter = state.new_full(state.shape, time).requires_grad_()
        mapped, ld = centered_dilation(coordinate, parameter)
        reference = torch.tensor([scalar_oracle(x, time) for x in values], dtype=state.dtype)
        first, second = torch.autograd.grad(mapped.sum(), (coordinate, parameter))
        reported_slope = ld.exp()
        w = torch.where(mapped.abs() < 1, mapped, 0)
        field = (w / ((1 - w) * (1 + w))).tanh() * (1 - w.square()).square() / (1 + w.square())
        maxima["mapped_max_abs"] = max(maxima["mapped_max_abs"], error(mapped, reference[:, 0]))
        maxima["logdet_max_abs"] = max(maxima["logdet_max_abs"], error(ld, reference[:, 1]))
        maxima["parameter_derivative_max_abs"] = max(maxima["parameter_derivative_max_abs"], error(second, field))
        maxima["input_derivative_relative_max"] = max(maxima["input_derivative_relative_max"],
                                                     error(first / reported_slope, 1))
    assert max(maxima.values()) < 2e-10, maxima
    return maxima


def scalar_properties():
    state = torch.linspace(-1.1, 1.1, 4401, dtype=torch.float64)
    state = torch.cat((state, state.new_tensor([0, -1, 1, -1 + 2**-51, 1 - 2**-51])))
    state.requires_grad_()
    groups = []
    for one, two in ((2, 3), (-2, 4), (7, -8), (-8, -8), (0, 0)):
        ya, first = centered_dilation(state, state.new_tensor(one))
        yb, second = centered_dilation(ya, state.new_tensor(two))
        truth, ld = centered_dilation(state, state.new_tensor(one + two))
        assert error(yb, truth) < 1e-10 and error(first + second, ld) < 1e-9
        groups.append({"first_time": one, "second_time": two, "state_error": error(yb, truth),
                       "logdet_error": error(ld, first + second)})
    ranges = []
    for time in (-16, -8, -4, 0, 4, 8, 16):
        out, ld = centered_dilation(state, state.new_tensor(time))
        derivative = torch.autograd.grad(out.sum(), state)[0]
        outside = state.abs() >= 1
        assert torch.equal(out[outside], state[outside]) and torch.equal(ld[outside], torch.zeros_like(ld[outside]))
        assert torch.equal(derivative[outside], torch.ones_like(derivative[outside]))
        assert ld.abs().max() <= abs(time) + 1e-12
        assert derivative[-5] == state.new_tensor(time).exp() and ld[-5] == time
        assert torch.equal(out.sign(), state.sign())
        ranges.append({"time": time, "min_slope": float(ld.min().detach().exp()),
                       "max_slope": float(ld.max().detach().exp())})
    endpoint = []
    for distance in (1e-3, 5e-4, 2.5e-4):
        points = state.new_tensor((-1 + distance, 1 - distance))
        out, _ = centered_dilation(points, points.new_tensor(2.0))
        endpoint.append(((out - points) / distance**2).tolist())
    assert error(state.new_tensor(endpoint[-1]), state.new_tensor((-4, 4))) < 0.01
    return {"group_law": groups, "slope_ranges": ranges, "endpoint_second_order_coefficient": endpoint}


def build(**configuration):
    model = DilationEnergyTreeTransport(2, heads=2, width=3, readout_scale=1.5, **configuration).double()
    with torch.no_grad():
        model.base_table.uniform_(-0.2, 0.2)
        model.project.weight.uniform_(-0.5, 0.5)
        model.project.bias.uniform_(-0.3, 0.3)
        model.readout.weight.uniform_(-0.22, 0.22)
    return model


def tree_checks():
    rows = {}
    for move_root, layout in ((False, "adjacent"), (True, "interleaved")):
        model = build(group_size=4, move_root=move_root, layout=layout, positional=True, shift=1)
        x = torch.randn((11, 2), dtype=torch.float64)
        independent = torch.randn_like(x)
        rows[layout] = jacobian_check(model, x, independent, True)
        x[0] = 0
        x[2] *= 1e-190
        x[10] *= 1e140
        rows[layout + "_extreme"] = jacobian_check(model, x, x.flip(-2))
    high = build(group_size=128, active_depths=(0, 1, 2), descriptor_groups=8)
    x = torch.randn((128, 2), dtype=torch.float64)
    x[3] = 0
    independent = torch.randn_like(x)
    rows["whole_window"] = jacobian_check(high, x, independent)
    assert error(high(x)[0].square().sum(), x.square().sum()) < 1e-10
    identity = DilationEnergyTreeTransport(2).double()
    y, logdet = identity(x)
    gradient = torch.autograd.grad(y.sum() + logdet, identity.readout.weight)[0]
    assert torch.equal(x, y) and logdet == 0 and gradient.abs().max() > 0
    rows["identity_readout_derivative"] = float(gradient.abs().max())
    return rows


def precision_checks():
    scalar = torch.tensor([-.99, -0.5, -0.1, 0, 0.001, 0.2, 0.78, 0.95, 0.99997, 0.9999999], dtype=torch.float32)
    scalar_rows = []
    for amplitude in (4, 8, 16):
        state_errors, log_errors = [], []
        for sign in (-1, 1):
            time = scalar.new_tensor(sign * amplitude)
            mapped, ld = centered_dilation(scalar, time)
            back, ild = centered_dilation(mapped, -time)
            state_errors.append(error(back, scalar))
            log_errors.append(error(ld, -ild))
        scalar_rows.append({"time_limit": amplitude, "fp32_roundtrip": max(state_errors), "fp32_logdet_closure": max(log_errors)})
    state = torch.randn((8, 128, 2), dtype=torch.float64)
    rows = []
    for time_limit in (2, 4, 8, 16):
        model = DilationEnergyTreeTransport(2, group_size=128, active_depths=(0, 1, 2), time_limit=time_limit,
                                            readout_scale=0).double()
        with torch.no_grad():
            changes = model.base_table.shape[0]
            model.base_table[:, 0].copy_(torch.where(torch.arange(changes).remainder(2) == 0, .85, -.85))
        selected = {}
        for dtype in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
            data = state.to(dtype)
            y, ld = model(data)
            recovered, ild = model.inverse(y)
            assert torch.isfinite(y).all() and torch.isfinite(recovered).all() and torch.isfinite(ld).all()
            assert torch.isfinite(ild).all()
            selected[str(dtype)] = {"roundtrip_abs_max": error(recovered, data), "logdet_closure_abs_max": error(ld, -ild)}
        rows.append({"time_limit": time_limit, "observed_scalar_time": float(time_limit * math.tanh(.85)), "results": selected})
    return {"standalone_float32": scalar_rows, "cartesian_energy_tree": rows}


def main():
    torch.manual_seed(33750)
    torch.set_num_threads(2)
    report = {"seed": 33750, "torch": str(torch.__version__), "oracle": oracle_checks(),
              "scalar": scalar_properties(), "tree": tree_checks(), "precision": precision_checks()}
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
