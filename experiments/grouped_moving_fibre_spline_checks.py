import json
from copy import deepcopy
from pathlib import Path

import torch

from src.candidates.grouped_moving_fibre_spline import GroupedMovingFibreSpline
from src.evaluators.mathematics import directional_check, examine, jacobian, parameter_search


def build(features, group_size, positional=True):
    model = GroupedMovingFibreSpline(features, group_size=group_size, bins=5, width=4,
                                    initial_a=1.6, positional=positional).double()
    if features > 1:
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if name != "shape":
                    parameter.normal_(std=0.65)
    return model


def audits(factory=build):
    report = {}
    for label, dimensions in {
        "odd_partition": (7, 4, 3), "singleton_last_group": (7, 3, 2), "every_token_a_group": (4, 3, 1),
        "one_group": (5, 3, 8), "only_probe": (5, 1, 2), "zero_group": (5, 4, 2),
        "large_nuisance_parallel": (5, 4, 2), "all_zero_probes": (5, 4, 3),
    }.items():
        tokens, features, group_size = dimensions
        x = torch.randn(tokens, features, dtype=torch.float64)
        if label == "zero_group":
            x[:group_size, 0].zero_()
        if label == "all_zero_probes":
            x[:, 0].zero_()
        if label == "large_nuisance_parallel":
            x[:2, 0] = x.new_tensor([1.0, 0.0])
            x[0, 1] = 1e120
        model = factory(features, group_size)
        y = torch.randn_like(x) * 1.2
        result = examine(model, x, y)
        y_j = jacobian(model.inverse, y)
        j_inv = torch.linalg.slogdet(y_j)[1]
        result["independent_inverse_logdet_error"] = float((j_inv - model.inverse(y)[1]).abs().detach())
        for field in ("inverse_forward_relative", "forward_inverse_independent_relative", "forward_logdet_error",
                      "inverse_logdet_error", "independent_inverse_logdet_error", "logdet_closure",
                      "inverse_jacobian_product_error"):
            assert result[field] < 2e-11, (label, field, result[field])
        assert result["forward_jacobian_sign"] == result["inverse_jacobian_sign"] == 1
        if label != "large_nuisance_parallel":
            result["forward_directional_check"] = directional_check(model, x, 1)
            tolerance = 1e-5 if label in ("zero_group", "all_zero_probes") else 2e-6
            assert max(result["forward_directional_check"].values()) < tolerance, (label, result["forward_directional_check"])
        result["inverse_directional_check"] = directional_check(model, y, -1)
        assert max(result["inverse_directional_check"].values()) < 2e-6
        if label in ("zero_group", "all_zero_probes"):
            count = group_size if label == "zero_group" else tokens
            jf = jacobian(model, x)
            identity = torch.eye(x.numel(), dtype=x.dtype)
            assert torch.equal(jf[:count * features], identity[:count * features])
            assert torch.equal(jf[:, :count * features], identity[:, :count * features])
        report[label] = result
    return report


def foreign_probe_zero():
    model = build(4, 2)
    x = torch.randn(4, 4, dtype=torch.float64)
    x[:2, 0].zero_()
    baseline = model(x)[0][2:].detach()
    directions = (x.new_tensor([1, 0]), x.new_tensor([0, -1]))
    report = []
    for length in (1e-1, 1e-3, 1e-5, 1e-7, 0.0):
        changes = []
        for direction in directions:
            x[:2, 0] = length * direction
            matrix = jacobian(model, x).reshape(4, 4, 4, 4)
            foreign = matrix[2:, :, :2, 0]
            changed = model(x)[0][2:] - baseline
            changes.append((float(changed.norm().detach()), float(foreign.norm())))
        report.append({"length": length, "foreign_group_output_shift": max(c[0] for c in changes),
                       "foreign_group_probe_jacobian_norm": max(c[1] for c in changes)})
    assert report[-1]["foreign_group_output_shift"] == report[-1]["foreign_group_probe_jacobian_norm"] == 0
    assert report[0]["foreign_group_probe_jacobian_norm"] > 1e-6
    for previous, current in zip(report[:3], report[1:4]):
        assert current["foreign_group_probe_jacobian_norm"] < previous["foreign_group_probe_jacobian_norm"] / 50
    return report


def query_depth():
    model = build(4, 3, positional=False)
    control = deepcopy(model)
    control.mean_query = True
    no_context = deepcopy(model)
    with torch.no_grad():
        no_context.readout.weight.zero_()
    x = torch.randn(8, 4, dtype=torch.float64)
    permutation = torch.tensor([2, 1, 0, 5, 4, 3, 7, 6])
    mapped, logdet = model(x)
    permuted, permuted_logdet = model(x[permutation])
    j = jacobian(model, x).reshape(8, 4, 8, 4)
    j_mean = jacobian(control, x).reshape(8, 4, 8, 4)
    j_no_context = jacobian(no_context, x).reshape(8, 4, 8, 4)
    objective = mapped.square().sum() + logdet
    gq, = torch.autograd.grad(objective, model.query.weight)
    report = {"full_cross_group_jacobian": float(j[:3, :, 6:, :].norm()),
              "no_context_cross_group_jacobian": float(j_no_context[:3, :, 6:, :].norm()),
              "query_difference_cross_group_jacobian": float((j - j_mean)[:3, :, 6:, :].norm()),
              "within_group_permutation_output_error": float((permuted - mapped[permutation]).abs().max().detach()),
              "within_group_permutation_logdet_error": float((logdet - permuted_logdet).abs().detach()),
              "query_parameter_vjp_norm": float(gq.norm())}
    assert report["full_cross_group_jacobian"] > 1e-5
    assert report["no_context_cross_group_jacobian"] == 0
    assert report["query_difference_cross_group_jacobian"] > 1e-8
    assert report["within_group_permutation_output_error"] < 1e-13
    assert report["within_group_permutation_logdet_error"] < 1e-13
    assert report["query_parameter_vjp_norm"] > 1e-8
    return report


@torch.no_grad()
def extreme_projection_rounding():
    model = GroupedMovingFibreSpline(2, bins=5, group_size=4).double()
    model.log_widths.copy_(torch.tensor([[2, -1, 0, 0.2, 1]], dtype=torch.float64))
    model.log_heights.copy_(torch.tensor([[-2, 1, 0, 0.9, -1]], dtype=torch.float64))
    model.log_derivatives.copy_(torch.tensor([[1, -2, 0.5, 0]], dtype=torch.float64))
    basis = torch.tensor([[72, 36], [56, 12], [32, -30], [48, -48]], dtype=torch.float64)
    assert torch.dot(basis[:, 0], basis[:, 1]) == 0
    x = torch.cat((basis * 2.0**200, basis.new_zeros(3, 2)))
    y, logdet = model(x)
    _, inverse_logdet = model.inverse(y)
    gap = (logdet + inverse_logdet).abs()
    assert torch.equal(y, x) and gap > 0.1
    return {"amplitude": 2.0**200, "rounded_output_matches_input": True, "logdet_closure_error": float(gap)}


@torch.no_grad()
def batch_precision():
    model = build(5, 3)
    report = {}
    for dtype, tolerance in ((torch.float64, 1e-12), (torch.float32, 1e-5),
                             (torch.float16, 5e-3), (torch.bfloat16, 2e-2)):
        observations = []
        for magnitude in (0.01, 1.0, 100.0):
            x = (torch.randn(2, 3, 11, 5) * magnitude).to(dtype)
            x[1, 0, :3, 0].zero_()
            x[0, 1, -2:, 0].zero_()
            independent_y = torch.randn_like(x) * magnitude
            y, logdet = model(x)
            restored, inverse_logdet = model.inverse(y)
            independent = model(model.inverse(independent_y)[0])[0]
            forward_error = (restored.double() - x.double()).norm() / x.double().norm()
            backward_error = (independent.double() - independent_y.double()).norm() / independent_y.double().norm()
            assert max(forward_error, backward_error) < tolerance
            observations.append({"magnitude": magnitude, "forward_roundtrip_relative": float(forward_error),
                                 "inverse_roundtrip_relative": float(backward_error),
                                 "closure_max_abs": float((logdet + inverse_logdet).abs().max())})
        report[str(dtype)] = observations
    return report


def adversarial_condition():
    model = build(3, 2)
    starts = torch.randn(2, 4, 3, dtype=torch.float64)
    report = parameter_search(model, starts, steps=20, optimize_parameters=True)
    for start, result in zip(starts, report):
        assert result["roundtrip_error"] < 1e-10
        assert result["logdet_error"] < 1e-10
        result["initial_input"] = start.tolist()
        fixture = torch.tensor(result["input"], dtype=torch.float64)
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                parameter.copy_(torch.tensor(result["parameters"][name], dtype=parameter.dtype))
        result["conditioning_replay"] = condition_replay(model, fixture)
    return report


def condition_replay(model, fixture):
    report = {}
    no_context = deepcopy(model)
    with torch.no_grad():
        no_context.readout.weight.zero_()
    report["readout_zero_condition"] = float(torch.linalg.cond(jacobian(no_context, fixture)))
    for scale in (1.0, 0.5, 0.25, 0.125):
        reduced = deepcopy(model)
        with torch.no_grad():
            reduced.log_widths.mul_(scale)
            reduced.log_heights.mul_(scale)
            reduced.log_derivatives.mul_(scale)
            reduced.readout.weight.copy_((scale * reduced.readout.weight.tanh()).atanh())
        report[f"spline_logits_scale_{scale:g}_condition"] = float(torch.linalg.cond(jacobian(reduced, fixture)))
    return report


def main():
    torch.manual_seed(20261202)
    torch.set_num_threads(1)
    report = {"seed": 20261202, "full_jacobian_cases": audits(), "foreign_probe_zero": foreign_probe_zero(),
              "cross_group_query_control": query_depth(), "extreme_projection_rounding": extreme_projection_rounding(),
              "batch_precision": batch_precision(), "adversarial_condition": adversarial_condition()}
    destination = Path(__file__).parent / "results" / "grouped_moving_fibre_spline_checks.json"
    destination.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"cases": len(report["full_jacobian_cases"]),
                      "max_forward_logdet_error": max(r["forward_logdet_error"] for r in report["full_jacobian_cases"].values()),
                      "foreign_probe_zero": report["foreign_probe_zero"],
                      "cross_group_query_control": report["cross_group_query_control"],
                      "extreme_projection_rounding": report["extreme_projection_rounding"]}, indent=2))


if __name__ == "__main__":
    main()
