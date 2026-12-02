import json
from copy import deepcopy
from pathlib import Path

import torch

from src.candidates.contextual_moving_fibre_spline import ContextualMovingFibreSpline
from src.candidates.moving_fibre_spline import MovingFibreSpline
from src.evaluators.mathematics import directional_check, examine, jacobian


def build(features, positional=False, initial_a=1.6):
    model = ContextualMovingFibreSpline(features, bins=5, width=4, positional=positional,
                                         initial_a=initial_a).double()
    if features > 1:
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if name != "shape":
                    parameter.normal_(std=0.65)
    return model


def cases():
    results = {}
    for label, dimensions in {
        "wide": (3, 5), "tall": (5, 3), "singleton": (1, 4), "one_feature": (4, 1),
        "zero_probe": (4, 3), "mixed_active_and_tail": (4, 4),
        "large_probe": (4, 3), "large_nuisance_parallel": (4, 4),
    }.items():
        x = torch.randn(dimensions, dtype=torch.float64)
        model = build(dimensions[1])
        if label == "zero_probe":
            x[:, 0].zero_()
        if label in ("mixed_active_and_tail", "large_probe", "large_nuisance_parallel"):
            x[:, 0].zero_()
            x[0, 0] = 1
        if label == "mixed_active_and_tail":
            x[0, 1:] = x.new_tensor([-3.0, 0.3, 4.0])
        if label == "large_probe":
            x[0, 0] = 1e60
        if label == "large_nuisance_parallel":
            x[0, 1], x[0, 2], x[0, 3] = 1e60, 0.3, -1e60
        y = torch.randn_like(x) * 1.2
        result = examine(model, x, y)
        inverse_jacobian = jacobian(model.inverse, y)
        independent_error = (model.inverse(y)[1] - torch.linalg.slogdet(inverse_jacobian)[1]).abs()
        result["independent_inverse_logdet_error"] = float(independent_error.detach())
        for field in ("inverse_forward_relative", "forward_inverse_independent_relative", "forward_logdet_error",
                      "inverse_logdet_error", "independent_inverse_logdet_error", "logdet_closure",
                      "inverse_jacobian_product_error", "permutation_error"):
            assert result[field] < 2e-11, (label, field, result[field])
        assert result["forward_jacobian_sign"] == result["inverse_jacobian_sign"] == 1
        if label not in ("mixed_active_and_tail", "large_probe", "large_nuisance_parallel"):
            result["forward_directional_check"] = directional_check(model, x, 1)
            assert max(result["forward_directional_check"].values()) < 2e-6
        result["inverse_directional_check"] = directional_check(model, y, -1)
        assert max(result["inverse_directional_check"].values()) < 2e-6
        results[label] = result
    return results


def query_intervention():
    model = build(4, positional=True)
    mean_query = deepcopy(model)
    mean_query.mean_query = True
    x = torch.randn(8, 4, dtype=torch.float64)
    unit = x[:, 0] / x[:, 0].norm()
    coefficient = unit @ x[:, 1:]
    residual = x[:, 1:] - unit[:, None] * coefficient
    damped = residual / (1 + residual.square().sum(dim=-2) + (coefficient.abs() - model.bound).relu().square()).sqrt()
    weights = unit[:, None].square() + damped.square()
    query, key, value = model._queries_keys_values(model._signature(unit, damped))
    context = model._context(query, key, value, weights)
    mass = weights.sum(dim=-2)[..., None]
    logits = query @ key.mT
    attended = (logits / logits.sum(dim=-1, keepdim=True)) @ value
    dense = (weights.mT @ attended / mass).transpose(-3, -2).flatten(-2)
    mean = mean_query._context(query, key, value, weights)
    permuted_query = query.flip(-2)
    shifted = model._context(permuted_query, key, value, weights)
    shifted_mean = mean_query._context(permuted_query, key, value, weights)
    mapped, returned_logdet = model(x)
    mean_mapped, _ = mean_query(x)
    total = mapped.square().sum() + returned_logdet
    query_gradient, key_gradient, value_gradient = torch.autograd.grad(
        total, (model.query.weight, model.key.weight, model.value.weight)
    )
    j_full, j_mean = jacobian(model, x), jacobian(mean_query, x)
    cross = (j_full - j_mean).reshape(8, 4, 8, 4)
    results = {
        "dense_factored_agreement": float((context - dense).abs().max().detach()),
        "max_feature_context_difference": float((context[1:] - context[:1]).abs().max().detach()),
        "max_feature_mean_context_difference": float((mean[1:] - mean[:1]).abs().max().detach()),
        "fixed_mean_query_row_permutation_difference": float((context - shifted).abs().max().detach()),
        "fixed_mean_query_row_permutation_control_difference": float((mean - shifted_mean).abs().max().detach()),
        "matched_weights_mapped_difference": float((mapped - mean_mapped).abs().max().detach()),
        "first_token_from_last_jacobian_difference": float(cross[0, :, -1, :].norm()),
        "query_parameter_gradient": float(query_gradient.norm()),
        "key_parameter_gradient": float(key_gradient.norm()),
        "value_parameter_gradient": float(value_gradient.norm()),
    }
    assert results["dense_factored_agreement"] < 1e-14
    assert results["max_feature_context_difference"] > 1e-6
    assert results["max_feature_mean_context_difference"] < 1e-14
    assert results["fixed_mean_query_row_permutation_difference"] > 1e-6
    assert results["fixed_mean_query_row_permutation_control_difference"] < 1e-14
    assert results["matched_weights_mapped_difference"] > 1e-6
    assert results["first_token_from_last_jacobian_difference"] > 1e-8
    assert min(results[name] for name in ("query_parameter_gradient", "key_parameter_gradient", "value_parameter_gradient")) > 1e-8
    return results


def probe_zero():
    model = build(4, positional=True)
    x = torch.randn(5, 4, dtype=torch.float64)
    directions = (x[:, 0] / x[:, 0].norm(), torch.roll(x[:, 0] / x[:, 0].norm(), 1))
    identity = torch.eye(x.numel(), dtype=x.dtype)
    results = []
    for length in (1e-2, 1e-4, 1e-6, 0.0):
        differences = []
        for direction in directions:
            x[:, 0] = length * direction
            y, _ = model(x)
            j = jacobian(model, x)
            differences.append((float((y - x).norm().detach()), float((j - identity).norm())))
        results.append({"probe_length": length, "maximum_displacement": max(v[0] for v in differences),
                        "maximum_jacobian_identity_gap": max(v[1] for v in differences)})
    assert results[-1]["maximum_displacement"] == results[-1]["maximum_jacobian_identity_gap"] == 0
    assert results[2]["maximum_jacobian_identity_gap"] < results[0]["maximum_jacobian_identity_gap"] / 1000
    return results


def nuisance_tail():
    model = build(3, positional=True)
    zero_offsets = deepcopy(model)
    plain = MovingFibreSpline(3, bins=5, initial_a=1.6).double()
    with torch.no_grad():
        zero_offsets.readout.weight.zero_()
    plain.load_state_dict({name: zero_offsets.state_dict()[name] for name in plain.state_dict()})
    result = []
    for amplitude in (4.0, 1e3, 1e6, 1e20, 1e60, 1e120):
        x = torch.tensor([[1.0, amplitude, 0.37], [0.0, 0.0, 0.31], [0.0, 0.0, -0.5]], dtype=torch.float64)
        j = jacobian(model, x)
        j_control = jacobian(plain, x)
        mapped, returned_logdet = model(x)
        inactive_error = (mapped[:, 1] - x[:, 1]).abs().max()
        assert inactive_error == 0
        assert torch.equal(zero_offsets(x)[0], plain(x)[0])
        assert torch.equal(zero_offsets(x)[1], plain(x)[1])
        result.append({
            "amplitude": amplitude,
            "jacobian_condition": float(torch.linalg.cond(j)),
            "attention_only_jacobian_gap": float((j - j_control).norm()),
            "attention_only_probe_to_active_companion_jacobian_gap": float((j - j_control).reshape(3, 3, 3, 3)[:, 2, :, 0].norm()),
            "logdet_error": float((returned_logdet - torch.linalg.slogdet(j)[1]).abs().detach()),
        })
    assert max(r["jacobian_condition"] for r in result) < 20
    assert max(r["logdet_error"] for r in result) < 1e-12
    return result


def source_energy_control():
    model = build(4)
    energy = deepcopy(model)
    energy.source_energy = True
    x = torch.randn(4, 4, dtype=torch.float64)
    output = torch.randn_like(x)
    full_check = examine(energy, x, output)
    for field in ("inverse_forward_relative", "forward_inverse_independent_relative", "forward_logdet_error",
                  "inverse_logdet_error", "inverse_jacobian_product_error", "logdet_closure"):
        assert full_check[field] < 2e-11, (field, full_check[field])
    precision = []
    for padding in (0, 60, 508, 4092):
        padded = torch.cat((x, x.new_zeros(padding, x.shape[-1])))
        y, logdet = energy(x)
        padded_y, padded_logdet = energy(padded)
        y_unweighted = model(x)[0]
        y_unweighted_padded = model(padded)[0]
        probe_angular_term = (y[:, 0].norm() / x[:, 0].norm()).log()
        energy_change = (padded_y[:x.shape[0]] - y).abs().max()
        assert energy_change < 1e-14 and padded_y[x.shape[0]:].abs().sum() == 0
        assert (padded_logdet - logdet - padding * probe_angular_term).abs() < 1e-11
        precision.append({"tokens": padded.shape[0], "weighted_padding_output_change": float(energy_change.detach()),
                          "uniform_source_padding_output_change": float((y_unweighted_padded[:x.shape[0]] - y_unweighted).abs().max().detach()),
                          "weighted_roundtrip_max_abs": float((energy.inverse(padded_y)[0] - padded).abs().max().detach())})
    assert precision[-1]["uniform_source_padding_output_change"] > 1e-5
    sparse = torch.zeros(512, model.features, dtype=x.dtype)
    sparse[256, 0] = 4
    unit = sparse[:, 0] / sparse[:, 0].norm()
    weights = unit.square()
    signature = energy._signature(unit, sparse[:, 1:])
    query, key, value = energy._queries_keys_values(signature)
    weights_dense = query[0, 5] @ key[0].mT
    uniform_source_mass = weights_dense[256] / weights_dense.sum()
    source_energy_mass = (weights_dense * weights)[256] / (weights_dense * weights).sum()
    return {"full_jacobian": full_check, "pad_controls": precision,
            "one_of_512_uniform_source_mass": float(uniform_source_mass.detach()),
            "one_of_512_energy_weighted_source_mass": float(source_energy_mass.detach())}


@torch.no_grad()
def precision():
    model = build(6, positional=True)
    result = {}
    for dtype in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
        cases = []
        for magnitude in (0.01, 1.0, 100.0):
            x = (torch.randn(3, 21, 6, dtype=torch.float64) * magnitude).to(dtype)
            target = torch.randn_like(x) * magnitude
            y, ld = model(x)
            decoded, ild = model.inverse(y)
            independent = model(model.inverse(target)[0])[0]
            forward_error = (decoded.double() - x.double()).norm() / x.double().norm()
            backward_error = (independent.double() - target.double()).norm() / target.double().norm()
            tolerance = {torch.float64: 1e-12, torch.float32: 1e-5, torch.float16: 0.003, torch.bfloat16: 0.015}
            assert max(forward_error, backward_error) < tolerance[dtype]
            cases.append({"magnitude": magnitude, "forward_roundtrip_relative": float(forward_error),
                          "independent_roundtrip_relative": float(backward_error),
                          "logdet_closure": float((ld + ild).abs().max())})
        result[str(dtype)] = cases
    return result


def main():
    torch.manual_seed(20261202)
    torch.set_num_threads(1)
    report = {"seed": 20261202, "full_jacobian_cases": cases(), "query_intervention": query_intervention(),
              "probe_zero": probe_zero(), "large_inactive_tail": nuisance_tail(), "precision": precision(),
              "source_energy_control": source_energy_control()}
    destination = Path(__file__).parent / "results" / "contextual_moving_fibre_spline_checks.json"
    destination.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"cases": len(report["full_jacobian_cases"]),
                      "max_forward_logdet_error": max(r["forward_logdet_error"] for r in report["full_jacobian_cases"].values()),
                      "query_intervention": report["query_intervention"],
                      "large_inactive_tail": report["large_inactive_tail"][-1]}, indent=2))


if __name__ == "__main__":
    main()
