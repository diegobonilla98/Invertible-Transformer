import json
import math
from pathlib import Path

import torch

from src.architectures.budgeted_fit import LOG_DOT_LIPSCHITZ
from src.candidates.paired_token_rotation import PairedTokenRotation
from src.candidates.weighted_paired_rotation import WeightedPairedRotation
from src.evaluators.mathematics import directional_check, examine


ROOT = Path(__file__).parent / "results"


class UniformRecipientDamping(PairedTokenRotation):
    def _recipient_scale(self, inverse_radius):
        return inverse_radius.square()


def build():
    model = WeightedPairedRotation(4, width=3, positional=False, context_limit=1.2, initial_angle=0.25).double()
    with torch.no_grad():
        model.output.weight.normal_(std=0.5)
        model.output.bias.normal_(std=0.2)
    return model


def jacobian_cases():
    rows = []
    for label, tokens in (("tall", 8), ("odd", 7), ("zero", 6), ("large", 6), ("singleton", 1)):
        model = build()
        x = torch.randn(tokens, 4, dtype=torch.float64)
        if label == "zero":
            x[:2].zero_()
        if label == "large":
            x[1::2, :2] *= 1e55
        y = torch.randn_like(x)
        result = examine(model, x, y)
        c = LOG_DOT_LIPSCHITZ
        weighted_context = math.sqrt(c**2 / 4 + 3 * (model.heads + model.floor) * (c**2 + 1))
        scale_bound = model.context_limit * (
            0.5 + float(model.output.weight.detach().norm()) * (
                weighted_context * float(model.project.weight.detach().norm()) +
                2 * math.sqrt(3 * model.heads * model.width)
            )
        )
        cap = math.exp(math.asinh(scale_bound / 2))
        assert 1 / cap <= result["sigma_min"] <= result["sigma_max"] <= cap
        assert max(result[k] for k in ("inverse_forward_relative", "forward_inverse_independent_relative",
                                       "forward_logdet_error", "inverse_logdet_error",
                                       "inverse_jacobian_product_error")) < 2e-12
        if label == "tall":
            result["finite_differences"] = directional_check(model, x)
            assert max(result["finite_differences"].values()) < 2e-8
        rows.append({"case": label, "tokens": tokens, "sigma_max_cap": cap, "audit": result})
    return rows


@torch.no_grad()
def isolated_source():
    weighted = build()
    uniform = UniformRecipientDamping(4, width=3, positional=False, kernel="linear",
                                      context_limit=1.2, initial_angle=0.25).double()
    uniform.load_state_dict(weighted.state_dict())
    first = torch.tensor([[0.7, -0.5, 0.2, 0.6], [0.2, 0.4, -0.4, 0.5]], dtype=torch.float64)
    remote = torch.tensor([[0.9, -1.5, 2.2, -0.8], [0.5, 0.3, 0.9, 0.7]], dtype=torch.float64)
    rows = []
    for tokens in (8, 24, 128, 512, 2048):
        base = torch.zeros(tokens, 4, dtype=torch.float64)
        base[:2] = first
        changed = base.clone()
        changed[-2:] = remote
        row = {"tokens": tokens}
        for label, model in (("weighted", weighted), ("uniform", uniform)):
            receiver = model(base)[0][:2]
            row[label] = float((model(changed)[0][:2] - receiver).norm())
        rows.append(row)
    assert rows[-1]["weighted"] >= rows[0]["weighted"] / 2
    assert rows[-1]["uniform"] <= rows[0]["uniform"] / 20
    return rows


def main():
    torch.manual_seed(552103)
    torch.set_num_threads(2)
    full = jacobian_cases()
    context = isolated_source()
    report = {"full_jacobians": full, "isolated_source": context}
    (ROOT / "weighted_paired_rotation_checks.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                                               encoding="utf-8")
    print({"max_logdet_error": max(r["audit"]["forward_logdet_error"] for r in full), "isolated_source": context})


if __name__ == "__main__":
    main()
