import json
from pathlib import Path

import torch

from src.candidates.contextual_pair_metric import ContextualPairMetricCycle, RoleContextualPairMetricCycle
from src.candidates.overlap_cycle_phase import _bounded_coordinates
from src.candidates.pair_metric_cycle_phase import PairMetricCyclePhase
from src.evaluators.mathematics import directional_check, examine, jacobian


OUTPUT = Path(__file__).parent / "results" / "contextual_pair_metric_checks.json"


def build(mode, layer):
    model = layer(width=4, limit=0.93, positional=True, context="local",
                  metric_width=5, metric_context=mode).double()
    with torch.no_grad():
        model.readout.weight.uniform_(-0.4, 0.4)
        model.readout.bias.copy_(torch.tensor((0.6, -0.5), dtype=torch.float64))
        model.metric.output.weight.uniform_(-0.75, 0.75)
    return model


def evaluations(layer):
    rows = []
    for mode in ("joint", "pooled", "exchange", "local"):
        model = build(mode, layer)
        x, y = torch.randn(2, 9, 2, dtype=torch.float64)
        x[0] = 0
        x[2] *= 1e5
        y[5] = 0
        facts = examine(model, x, y)
        first = max(facts[key] for key in ("forward_logdet_error", "inverse_logdet_error", "logdet_closure"))
        second = max(facts[key] for key in ("inverse_forward_relative", "forward_inverse_independent_relative",
                                           "inverse_jacobian_product_error"))
        derivatives = {label: directional_check(model, torch.randn_like(x), sign)
                       for label, sign in (("forward", 1), ("inverse", -1))}
        assert first < 1e-10 and second < 1e-10
        assert max(value for terms in derivatives.values() for value in terms.values()) < 2e-7
        original = PairMetricCyclePhase(width=4, limit=0.93, positional=True, context="local").double()
        original.load_state_dict({key: value for key, value in model.state_dict().items() if not key.startswith("metric.")})
        moved, ld = model(x)
        plain, simple_ld = original(x)
        assert torch.equal(ld, simple_ld)
        assert float((moved - plain).abs().max().detach()) > 1e-8
        rows.append({"mode": mode, "maximum_logdet_error": first, "maximum_composition_error": second,
                     "ambient_condition": facts["condition"], "directional_checks": derivatives})
    return rows


def interventions(layer):
    rows = []
    joint = build("joint", layer)
    for tokens in (24, 32, 128):
        state = torch.randn(tokens, 2, dtype=torch.float64)
        radii = _bounded_coordinates(state.unflatten(-2, (-1, 2)), 1.0).square().sum(dim=-1)
        bank = len(radii) // 4
        other = torch.cat((radii[bank:2 * bank], radii[:bank], radii[2 * bank:]), dim=-2)
        for mode in ("joint", "pooled", "exchange", "local"):
            model = build(mode, layer)
            model.load_state_dict(joint.state_dict())
            original = model.metric(radii)
            swapped = model.metric(other)
            gap = float((original[2 * bank:] - swapped[2 * bank:]).abs().max().detach())
            assert gap < 1e-13 if mode in ("local", "exchange") else gap > 1e-7
            blocks = jacobian(model, state).reshape(tokens, 2, tokens, 2)
            remote = float(blocks[tokens // 2:tokens // 2 + 2, :, :2, :].norm())
            assert remote == 0 if mode == "local" else remote > 1e-8
            rows.append({"tokens": tokens, "mode": mode, "receiver_log_metric_swap_gap": gap,
                         "interior_pair_from_first_pair_jacobian_norm": remote})
    return rows


def main():
    torch.manual_seed(9913)
    torch.set_num_threads(2)
    result = {"autodiff": evaluations(ContextualPairMetricCycle), "donor_intervention": interventions(ContextualPairMetricCycle),
              "role_autodiff": evaluations(RoleContextualPairMetricCycle),
              "role_donor_intervention": interventions(RoleContextualPairMetricCycle), "torch": str(torch.__version__)}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print({"max_logdet_error": max(row["maximum_logdet_error"] for row in result["autodiff"]),
           "interventions": len(result["donor_intervention"])})


if __name__ == "__main__":
    main()
