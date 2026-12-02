import json
from pathlib import Path

import torch

from experiments.grouped_moving_fibre_spline_checks import audits, build
from src.candidates.grouped_quadratic_fibre import GroupedQuadraticFibre, quadratic_spline_displacement
from src.evaluators.mathematics import jacobian, parameter_search


def build_quadratic(features, group_size, positional=True):
    model = GroupedQuadraticFibre(features, group_size=group_size, bins=5, width=4,
                                  initial_a=1.6, positional=positional).double()
    if features > 1:
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if name != "shape":
                    parameter.normal_(std=0.65)
    return model


def scalar_audit():
    bins = 9
    radius = 3.0
    max_deviation = 0.8
    values = torch.linspace(-4, 4, 2049, dtype=torch.float64).requires_grad_()
    logits = 8 * torch.randn(values.numel(), bins - 1, dtype=values.dtype)
    gate = torch.rand(values.numel(), 1, dtype=values.dtype)
    delta, logdet = quadratic_spline_displacement(values, logits, gate, radius, max_deviation, 1)
    mapped = values + delta.squeeze(-1)
    tracked = torch.autograd.grad(mapped.sum(), values)[0]
    correction, inverse_logdet = quadratic_spline_displacement(mapped, logits, gate, radius, max_deviation, -1)
    lower = 1 - gate * max_deviation * (bins - 2) / (bins - 1)
    upper = 2 - lower
    analytic = logdet.exp()
    assert torch.all((analytic >= lower) & (analytic <= upper))
    assert torch.equal(mapped[values.abs() >= radius], values[values.abs() >= radius])
    errors = {
        "scalar_slope_minimum": float(analytic.min().detach()),
        "scalar_slope_maximum": float(analytic.max().detach()),
        "max_analytic_autograd_slope_gap": float((analytic.squeeze(-1) - tracked).abs().max().detach()),
        "max_roundtrip_absolute_gap": float((mapped + correction.squeeze(-1) - values).abs().max().detach()),
        "max_logdet_closure_gap": float((logdet + inverse_logdet).abs().max().detach()),
    }
    assert max(value for name, value in errors.items() if name.startswith("max_")) < 1e-13
    return errors


def matched_search():
    rng = torch.Generator().manual_seed(97182)
    starts = torch.randn(2, 4, 3, generator=rng, dtype=torch.float64)
    rqs = build(3, 2)
    quadratic = build_quadratic(3, 2)
    with torch.no_grad():
        for name, parameter in quadratic.named_parameters():
            shared = dict(rqs.named_parameters())[name]
            parameter.copy_(shared[-parameter.shape[0]:] if name == "readout.weight" else shared)
    report = {name: parameter_search(model, starts, steps=20, optimize_parameters=True)
              for name, model in (("rational_quadratic", rqs), ("bounded_quadratic", quadratic))}
    for family in report.values():
        for start, result in zip(starts, family):
            result["initial_input"] = start.tolist()
            assert result["roundtrip_error"] < 1e-10
            assert result["logdet_error"] < 1e-10
    return report


def replay_rqs_corner():
    root = Path(__file__).parent / "results"
    prior = json.loads((root / "grouped_moving_fibre_spline_checks.json").read_text(encoding="utf-8"))
    result = []
    for reference in prior["adversarial_condition"]:
        model = build_quadratic(3, 2)
        x = torch.tensor(reference["input"], dtype=torch.float64)
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                raw = torch.tensor(reference["parameters"][name], dtype=parameter.dtype)
                parameter.copy_(raw[-parameter.shape[0]:] if name == "readout.weight" else raw)
        actual = jacobian(model, x)
        y, logdet = model(x)
        reconstructed, inverse_logdet = model.inverse(y)
        result.append({"rqs_condition": reference["condition"], "quadratic_condition": float(torch.linalg.cond(actual)),
                       "det_error": float((logdet - torch.linalg.slogdet(actual)[1]).abs().detach()),
                       "logdet_closure": float((logdet + inverse_logdet).abs().detach()),
                       "inverse_error": float((reconstructed - x).norm().detach())})
    return result


def main():
    torch.manual_seed(20261202)
    torch.set_num_threads(1)
    report = {"seed": 20261202, "full_jacobian_cases": audits(factory=build_quadratic), "scalar": scalar_audit(),
              "matched_search": matched_search(), "rqs_corner_replay": replay_rqs_corner()}
    destination = Path(__file__).parent / "results" / "grouped_quadratic_fibre_checks.json"
    destination.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"scalar": report["scalar"],
                      "full_jacobian_max_logdet_error": max(r["forward_logdet_error"] for r in report["full_jacobian_cases"].values()),
                      "max_condition_matched_search": {k: max(r["condition"] for r in v) for k, v in report["matched_search"].items()},
                      "rqs_corner_replay": report["rqs_corner_replay"]}, indent=2))


if __name__ == "__main__":
    main()
