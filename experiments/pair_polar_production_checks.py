import json
import math
from copy import deepcopy
from pathlib import Path

import torch

from experiments.pair_polar_transport_checks import bump_transform, positive_root
from src.candidates.pair_polar_transport import PairPolarTransport
from src.evaluators.mathematics import directional_check, examine, jacobian


OUTPUT = Path(__file__).parent / "results" / "pair_polar_production_checks.json"


def build(features, **options):
    model = PairPolarTransport(features, heads=2, width=5, **options).double()
    with torch.no_grad():
        model.projection.weight.normal_(std=0.75)
        model.readout.weight.normal_(std=0.70)
        model.base_table.normal_(std=0.50)
    return model


def fp64_cases():
    x = torch.eye(4, dtype=torch.float64)
    inputs = {"repeated_gram": x, "guard_transition": x.clone(), "inner_boundary": x.clone(), "outer_boundary": x.clone(),
              "singular": x.clone(), "near_singular": x.clone(), "huge": x.clone(), "tiny": x.clone(),
              "zero": torch.zeros_like(x), "odd_shift": torch.eye(5, 4, dtype=x.dtype),
              "two_features": torch.eye(2, dtype=x.dtype)}
    inputs["guard_transition"][2] *= math.exp(0.9)
    inputs["inner_boundary"][2] *= math.exp(0.65)
    inputs["outer_boundary"][2] *= math.exp(1.50)
    inputs["singular"][2] = 2 * x[3]
    inputs["near_singular"][2] = x[3] + 1e-10 * x[2]
    inputs["huge"][2] *= 1e200
    inputs["tiny"][2] *= 1e-230
    outputs = {}
    for label, inputs_x in inputs.items():
        shift = 1 if label == "odd_shift" else 0
        model = build(inputs_x.shape[-1], shift=shift, positional=label != "two_features")
        independent = torch.randn_like(inputs_x)
        observations = examine(model, inputs_x, independent)
        independent_logdet = (model.inverse(independent)[1] - torch.linalg.slogdet(jacobian(model.inverse, independent))[1]).abs()
        keys = ("inverse_forward_relative", "forward_inverse_independent_relative", "forward_logdet_error", "inverse_logdet_error",
                "logdet_closure", "inverse_jacobian_product_error")
        record = {key: observations[key] for key in (*keys, "condition")}
        record["independent_inverse_logdet_error"] = float(independent_logdet.detach())
        assert max(record[key] for key in (*keys, "independent_inverse_logdet_error")) < 1e-11, (label, record)
        assert observations["forward_jacobian_sign"] == observations["inverse_jacobian_sign"] == 1
        if label == "guard_transition":
            off_knot = inputs_x + 0.06 * torch.randn_like(inputs_x)
            record["forward_directional_check"] = directional_check(model, off_knot, 1)
            record["inverse_directional_check"] = directional_check(model, independent, -1)
            assert max(max(record[key].values()) for key in ("forward_directional_check", "inverse_directional_check")) < 2e-6, record
        shifted_y, _ = model(inputs_x)
        if label in ("outer_boundary", "singular", "near_singular", "huge", "tiny"):
            assert torch.equal(shifted_y[2:], inputs_x[2:])
        if label == "odd_shift":
            assert torch.equal(shifted_y[0], inputs_x[0])
        if label == "zero":
            assert torch.equal(shifted_y, inputs_x)
        outputs[label] = record
    return outputs


def initial_tables():
    x = torch.randn(4, 7, 4, dtype=torch.float64)
    record = {}
    for shift in (0, 1, -3):
        model = PairPolarTransport(4, shift=shift).double()
        for transform in (model, model.inverse):
            y, logdet = transform(x)
            assert torch.equal(y, x) and torch.count_nonzero(logdet) == 0
            y, logdet = transform(x[:, :1])
            assert torch.equal(y, x[:, :1]) and torch.count_nonzero(logdet) == 0
        record[str(shift)] = "exact identity including unmatched tokens"
    amplitudes = (0.11, -0.07, 0.13)
    model = PairPolarTransport(4, initial_amount=amplitudes).double()
    coordinate = x.new_tensor([[0.18, -0.21, 0.07]])
    width = model.inner
    expected_coordinate, expected_delta = bump_transform(coordinate, width * x.new_tensor(amplitudes), width, 1)
    root, _ = positive_root(coordinate)
    expected_root, _ = positive_root(expected_coordinate)
    frame = torch.eye(2, 4, dtype=x.dtype)
    y, logdet = model((root @ frame).squeeze(0))
    expected_logdet = expected_delta + 4 * (expected_coordinate[..., :2] - coordinate[..., :2]).sum(dim=-1)
    expected_logdet -= 3 * (expected_coordinate[..., 2].cosh().log() - coordinate[..., 2].cosh().log())
    error = float((y - (expected_root @ frame).squeeze(0)).abs().max().detach())
    determinant_error = float((logdet - expected_logdet).abs().detach())
    assert max(error, determinant_error) < 3e-8
    record["nonzero_bump_initialization"] = {"coordinate_amounts": amplitudes, "state_error_vs_prototype": error,
                                             "logdet_error_vs_prototype": determinant_error}
    return record


def contextual_derivatives():
    result = {"local_cross_token": {}, "remote": {}}
    for width in (2, 4, 12):
        model = PairPolarTransport(width, heads=1, width=2, max_deviation=0.95, initial_amount=(0, 0, 0.17)).double()
        with torch.no_grad():
            model.projection.weight.zero_()
            model.projection.bias.zero_()
            model.projection.weight[4, width] = 1.8
            model.readout.weight[0, 0] = 1.5
            model.readout.weight[2, 0] = -1.5
        witness = torch.eye(2, width, dtype=torch.float64)
        local = jacobian(model, witness).reshape(2, width, 2, width)[0, :, 1, :]
        singular = torch.linalg.svdvals(local)
        assert singular[-1] > 1e-4
        result["local_cross_token"][str(width)] = {"rank": int(torch.linalg.matrix_rank(local)),
                                                   "minimum_singular_value": float(singular[-1])}
    model = build(4)
    mean_query = deepcopy(model)
    mean_query.mean_query = True
    basis = torch.eye(4, dtype=torch.float64)
    original = basis.clone()
    original[2] *= 1.3
    pair_j = jacobian(model, original).reshape(4, 4, 4, 4)[:2, :, 2:, :].reshape(8, 8)
    result["remote"]["rank"] = int(torch.linalg.matrix_rank(pair_j, atol=1e-9))
    result["remote"]["norm"] = float(pair_j.norm())
    assert 0 < result["remote"]["rank"] <= 3
    for axis in range(3):
        coordinate = basis.new_zeros(3)
        coordinate[axis] = 0.9
        one_axis = torch.zeros_like(coordinate)
        one_axis[axis] = 1

        def receiver(values):
            root, _ = positive_root(values)
            return model(torch.cat((basis[:2], root @ basis[2:])))[0][:2]

        autograd = torch.autograd.functional.jacobian(receiver, coordinate)[..., axis]
        finite = (receiver(coordinate + 1e-5 * one_axis) - receiver(coordinate - 1e-5 * one_axis)) / 2e-5
        derivative_norm = float(autograd.norm())
        fd_error = float((autograd - finite).norm().detach())
        assert derivative_norm > 1e-6 and fd_error < 1e-8
        result["remote"][f"chart_{axis}"] = {"derivative_norm": derivative_norm, "finite_difference_error": fd_error}
    context_difference = float((model(original)[0] - mean_query(original)[0]).abs().max().detach())
    assert context_difference > 1e-7
    result["remote"]["mean_query_max_state_difference"] = context_difference
    return result


@torch.no_grad()
def precision():
    model = build(4, positional=True, shift=1)
    result = {}
    for dtype, tolerance in ((torch.float64, 1e-12), (torch.float32, 1e-5),
                             (torch.float16, 5e-3), (torch.bfloat16, 2e-2)):
        observations = []
        for strength in (0.1, 0.5, 1.0, 2.0):
            x = (strength * torch.randn(2, 3, 11, 4)).to(dtype)
            independent = torch.randn_like(x) * strength
            y, ld = model(x)
            decoded, ild = model.inverse(y)
            restored, _ = model(model.inverse(independent)[0])
            error = (decoded.double() - x.double()).norm() / x.double().norm()
            independent_error = (restored.double() - independent.double()).norm() / independent.double().norm()
            assert max(error, independent_error) < tolerance
            guard, active = model.pair_guards(x)
            observations.append({"amplitude": strength, "roundtrip_relative": float(error),
                                 "independent_roundtrip_relative": float(independent_error),
                                 "logdet_closure_max": float((ld + ild).abs().max()),
                                 "active_coordinate_fraction": float(active.float().mean()), "mean_guard": float(guard.mean())})
        result[str(dtype)] = observations
    return result


def main():
    torch.manual_seed(13217)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    report = {"seed": 13217, "torch": torch.__version__, "threads": torch.get_num_threads(),
              "fp64": fp64_cases(), "initial_tables": initial_tables(), "contextual_derivatives": contextual_derivatives(),
              "precision": precision()}
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"cases": len(report["fp64"]),
                      "maximum_forward_logdet_error": max(r["forward_logdet_error"] for r in report["fp64"].values()),
                      "maximum_inverse_logdet_error": max(r["independent_inverse_logdet_error"] for r in report["fp64"].values()),
                      "contextual_derivatives": report["contextual_derivatives"]}, indent=2))


if __name__ == "__main__":
    main()
