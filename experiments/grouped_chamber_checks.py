import hashlib
import json
from copy import deepcopy
from pathlib import Path

import torch

from experiments.discrete_chamber_matching_checks import chamber_chart
from src.candidates.grouped_chamber import GroupedChamberTransport
from src.evaluators.mathematics import directional_check, examine, jacobian


OUTPUT = Path(__file__).parent / "results" / "grouped_chamber_checks.json"


def build(features, **configuration):
    model = GroupedChamberTransport(features, heads=2, width=5, **configuration).double()
    with torch.no_grad():
        model.project.weight.normal_(std=0.8)
        model.project.bias.normal_(std=0.25)
        model.readout.weight.normal_(std=0.9)
        if model.probe is not None:
            model.probe.uniform_(-0.3, 0.3)
        if model.local_weights is not None:
            model.local_weights.normal_(std=0.6)
    return model


def make_state(model, chart):
    return model._coordinate_chart(chart, -1).detach()


def fp64_audits():
    results = {}
    cases = (
        ("learned_ragged", 7, 3, 4, 1, True, 1, "sign", "attention"),
        ("static_opposite_sign", 7, 4, 3, -2, True, 2, "static", "attention"),
        ("pooled_context", 6, 3, 4, 0, False, 0, "sign", "pooled"),
        ("one_feature", 5, 1, 3, 1, True, 0, "sign", "attention"),
        ("singleton", 1, 3, 4, -1, True, 0, "sign", "attention"),
        ("exact_zero_group", 6, 3, 3, 0, True, 0, "sign", "attention"),
        ("energy_boundary_group", 6, 3, 3, 0, False, 0, "sign", "attention"),
        ("huge_inactive_group", 6, 3, 3, 0, True, 0, "sign", "attention"),
        ("local_gram_branch", 6, 3, 3, 0, True, 0, "sign", "attention"),
    )
    for label, tokens, features, group, shift, learned, coordinate, matcher, context in cases:
        model = build(features, group_size=group, shift=shift, learned_projection=learned, coordinate=coordinate,
                      matching=matcher, context=context, positional=True, local_limit=0.6 if label == "local_gram_branch" else 0)
        z = 0.13 * torch.randn(tokens, features, dtype=torch.float64)
        signs = torch.arange(tokens).remainder(4) < 3
        if label == "learned_ragged":
            z[2, 0] = 1.15
        elif label == "energy_boundary_group":
            z[-3:] = 0
            z[-3, 1] = z[-2, 2] = 2**0.5
        x = make_state(model, chamber_chart(z, signs))
        if label == "exact_zero_group":
            x[-1].zero_()
        elif label == "huge_inactive_group":
            x[-1, -1] = 1e200
        independent_output = make_state(model, chamber_chart(0.25 * torch.randn_like(z), ~signs))
        metrics = examine(model, x, independent_output)
        keys = ("inverse_forward_relative", "forward_inverse_independent_relative", "forward_logdet_error", "inverse_logdet_error",
                "logdet_closure", "inverse_jacobian_product_error")
        report = {key: metrics[key] for key in (*keys, "condition")}
        inverse_j = jacobian(model.inverse, independent_output)
        report["independent_inverse_logdet_error"] = float((torch.linalg.slogdet(inverse_j)[1]
                                                            - model.inverse(independent_output)[1]).abs().detach())
        assert max(report[key] for key in (*keys, "independent_inverse_logdet_error")) < 1e-11, (label, report)
        assert metrics["forward_jacobian_sign"] == metrics["inverse_jacobian_sign"] == 1
        if label in ("learned_ragged", "local_gram_branch"):
            report["forward_directional_check"] = directional_check(model, x, 1)
            report["inverse_directional_check"] = directional_check(model, independent_output, -1)
            assert max(max(report[key].values()) for key in ("forward_directional_check", "inverse_directional_check")) < 2e-6
        y = model(x)[0]
        if label in ("exact_zero_group", "huge_inactive_group"):
            assert torch.equal(y[-3:], x[-3:])
            derivative = jacobian(model, x).reshape(tokens, features, tokens, features)
            assert torch.count_nonzero(derivative[:3, :, -3:, :]) == 0
        if label == "energy_boundary_group":
            assert torch.allclose(y[-3:], x[-3:], rtol=0, atol=1e-14)
        route, active = model.routing(x)
        next_route, next_active = model.routing(y)
        assert torch.equal(route, next_route) and torch.equal(active, next_active)
        report["active_tokens"] = int(active.sum())
        results[label] = report
    return results


def projection_check():
    model = build(5, coordinate=2, learned_projection=True)
    basis = torch.eye(5, dtype=torch.float64)
    chart = model._coordinate_chart(basis, 1)
    undo = model._coordinate_chart(chart, -1)
    tail = model.probe.tanh()
    squared = tail.square().sum()
    q = (torch.cat(((1 - squared)[None], 2 * tail)) / (1 + squared)).roll(2)
    results = {"orthogonality_error": float((chart.mT @ chart - basis).abs().max().detach()),
               "chart_roundtrip_error": float((undo - basis).abs().max().detach()),
               "first_feature_formula_error": float((chart[:, 0] - q).abs().max().detach())}
    assert max(results.values()) < 2e-14
    return results


def routing_reference():
    report = {}
    rows = torch.rand(3, 2, 19) > 0.5
    for matcher in ("sign", "static"):
        model = GroupedChamberTransport(3, group_size=5, shift=-3, matching=matcher).double()
        x = chamber_chart(torch.zeros(*rows.shape, 3, dtype=torch.float64), rows)
        obtained, active = model.routing(x)
        reference = torch.arange(19).expand_as(rows).clone()
        active_reference = torch.zeros_like(rows)
        order = list(range(19))[-3:] + list(range(19))[:-3]
        for i in range(rows.shape[0]):
            for j in range(rows.shape[1]):
                for start in range(0, 19, 5):
                    window = order[start:start + 5]
                    bins = [[n for n in window if bool(rows[i, j, n]) == label] for label in (True, False)]
                    for members in bins if matcher == "sign" else [window]:
                        for left, right in zip(members[::2], members[1::2]):
                            reference[i, j, left], reference[i, j, right] = right, left
                            active_reference[i, j, left] = active_reference[i, j, right] = True
        assert torch.equal(obtained, reference) and torch.equal(active, active_reference)
        report[matcher] = {"batched_sequences": 6, "tokens": 19, "active_tokens": int(active.sum())}
    return report


def active_donor_switch():
    features = 4
    dynamic = GroupedChamberTransport(features, group_size=4).double()
    static = GroupedChamberTransport(features, group_size=4, matching="static").double()
    center = torch.zeros(7, features, dtype=torch.float64)
    result = []
    for labels, donor in (([True, True, False, False, True, True, False], 1),
                          ([True, False, True, False, True, True, False], 2)):
        x = chamber_chart(center, torch.tensor(labels))
        active, mask = dynamic.routing(x)
        fixed, _ = static.routing(x)
        ambient = jacobian(dynamic, x).reshape(7, features, 7, features)
        selected = ambient[0, :, donor, :]
        missing = ambient[0, :, 3 - donor, :]
        expected = torch.eye(features, dtype=x.dtype)
        error = float((selected - expected).abs().max())
        assert active[0] == donor and fixed[0] == 1 and mask[0]
        assert error < 1e-13 and torch.count_nonzero(missing) == 0
        result.append({"dynamic_donor": donor, "fixed_donor": int(fixed[0]), "block_error": error,
                       "cross_rank": int(torch.linalg.matrix_rank(selected)), "unpaired_ragged_token": not bool(mask[-1])})
    return result


def tapered_context():
    model = build(3, group_size=4, positional=True)
    pooled = deepcopy(model)
    pooled.context = "pooled"
    pattern = torch.tensor([True, True, False, False, True, True, False, False])
    z = 0.2 * torch.randn(8, 3, dtype=torch.float64)
    x = chamber_chart(z, pattern)
    x_changed = x.clone()
    x_changed[-1, 1] += 0.35
    observed = (model(x)[0][:4] - model(x_changed)[0][:4]).norm()
    intervention = float(observed.detach())
    forward_context = jacobian(model, x).reshape(8, 3, 8, 3)[:4, :, 4:, :]
    inverse_context = jacobian(model.inverse, model(x)[0].detach()).reshape(8, 3, 8, 3)[:4, :, 4:, :]
    q_delta = (model(x)[0] - pooled(x)[0]).abs().max()
    assert intervention > 1e-7 and forward_context.norm() > 1e-7 and inverse_context.norm() > 1e-7 and q_delta > 1e-7
    before = x.clone()
    after = x.clone()
    before[-1, 0] = -model.chart_floor / 2
    after[-1, 0] = model.chart_floor / 2
    rz_before, _ = model.routing(before)
    rz_after, _ = model.routing(after)
    assert not torch.equal(rz_before[-4:], rz_after[-4:])
    for transform in (model, model.inverse):
        ya, lda = transform(before)
        yb, ldb = transform(after)
        assert torch.equal(ya[:4], yb[:4]) and lda == ldb
        assert torch.equal(ya[4:], before[4:]) and torch.equal(yb[4:], after[4:])
        gluing = jacobian(transform, before).reshape(8, 3, 8, 3)[:4, :, 4:, :]
        assert torch.count_nonzero(gluing) == 0
    return {"active_foreign_state_change": intervention, "forward_remote_jacobian_norm": float(forward_context.norm()),
            "inverse_remote_jacobian_norm": float(inverse_context.norm()), "global_vs_pooled_max_state_gap": float(q_delta.detach()),
            "receiving_group_unchanged_under_disabled_foreign_sign_switch": True}


@torch.no_grad()
def precision_paths():
    model = build(4, group_size=4, shift=1, learned_projection=True, coordinate=1, positional=True, local_limit=0.3)
    z = 0.18 * torch.randn(2, 3, 11, 4, dtype=torch.float64)
    chart = chamber_chart(z, torch.rand(2, 3, 11) > 0.44)
    x = make_state(model, chart)
    report = {}
    for dtype, tolerance in ((torch.float64, 1e-12), (torch.float32, 1e-5),
                             (torch.float16, 5e-3), (torch.bfloat16, 3e-2)):
        original = x.to(dtype)
        y, ld = model(original)
        restored, ild = model.inverse(y)
        ref = x.roll(1, dims=-2).to(dtype)
        decoded, inv_ld = model.inverse(ref)
        recoded, fwd_ld = model(decoded)
        first = float((restored.double() - original.double()).norm() / original.double().norm())
        second = float((recoded.double() - ref.double()).norm() / ref.double().norm())
        assert max(first, second) < tolerance
        report[str(dtype)] = {"roundtrip_relative_error": first, "independent_roundtrip_relative_error": second,
                               "maximum_logdet_closure": float(torch.maximum((ld + ild).abs().max(), (inv_ld + fwd_ld).abs().max()))}
    return report


@torch.no_grad()
def static_graph_trace():
    model = build(3, group_size=4, shift=1, learned_projection=True, coordinate=2, positional=True, local_limit=0.4)
    sample = make_state(model, chamber_chart(0.15 * torch.randn(3, 7, 3, dtype=torch.float64), torch.rand(3, 7) > 0.5))
    compiled_forward = torch.compile(model, backend="eager", fullgraph=True)
    compiled_inverse = torch.compile(model.inverse, backend="eager", fullgraph=True)
    report = {}
    for label, eager, compiled in (("forward", model, compiled_forward), ("inverse", model.inverse, compiled_inverse)):
        reference, reference_ld = eager(sample)
        obtained, obtained_ld = compiled(sample)
        assert torch.equal(reference, obtained) and torch.equal(reference_ld, obtained_ld)
        report[label] = "CPU Dynamo full graph, exact eager parity"
    return report


def main():
    torch.manual_seed(20261202)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    source = Path(__file__).resolve().parents[1] / "src" / "candidates" / "grouped_chamber.py"
    report = {"seed": 20261202, "torch": torch.__version__, "threads": torch.get_num_threads(),
              "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "fp64": fp64_audits(),
              "projection": projection_check(), "routing_reference": routing_reference(), "active_donor": active_donor_switch(),
              "tapered_context": tapered_context(), "dtype_paths": precision_paths(), "graph_trace": static_graph_trace()}
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"fp64_cases": len(report["fp64"]),
                      "maximum_logdet_error": max(max(row[key] for key in ("forward_logdet_error", "independent_inverse_logdet_error"))
                                                  for row in report["fp64"].values()),
                      "active_donor": report["active_donor"], "tapered_context": report["tapered_context"],
                      "graph_trace": report["graph_trace"]}, indent=2))


if __name__ == "__main__":
    main()
