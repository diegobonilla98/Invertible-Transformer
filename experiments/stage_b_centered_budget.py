import math

import torch

from experiments.stage_b_anchored_fit import CONFIG, ROOT, run_study
from src.architectures.budgeted_fit import BudgetedSequenceFlow


OUTPUT = ROOT / "stage_b_centered_budget_v1"
MODELS = ["standard_equal", "centered_equal", "centered_context"]
BUDGET = 9.0
CONTEXT_ALLOCATION = (0.17, 0.08, 0.75)


def build_model(name):
    centered = name.startswith("centered")
    allocation = CONTEXT_ALLOCATION if name == "centered_context" else None
    return BudgetedSequenceFlow(
        CONFIG["features"], CONFIG["depth"], BUDGET, heads=CONFIG["heads"], width=CONFIG["width"],
        bins=CONFIG["bins"], positional=False, weight_bound="schatten4", source_floor=CONFIG["source_floor"],
        budget_weights=allocation, weighted_certificate="centered" if centered else "standard",
    )


@torch.no_grad()
def context_diagnostics(model, x):
    scales = [float(layer.mixer._context_scale(x)) for layer in model.layers]
    return {"angle_amplitude_bounds": scales, "sum_angle_amplitude_bounds": sum(scales)}


def verify_bounds():
    torch.manual_seed(48080)
    torch.set_num_threads(2)
    for positioned in (False, True):
        for width, heads, length in ((1, 1, 7), (3, 2, 8), (6, 2, 10)):
            model = BudgetedSequenceFlow(
                4, 2, 0.9, heads=heads, width=width, positional=positioned, weight_bound="schatten4",
                source_floor=0.25, budget_weights=CONTEXT_ALLOCATION, weighted_certificate="centered",
            ).double()
            for scale in (0.02, 0.5, 2.0):
                with torch.no_grad():
                    for parameter in model.parameters():
                        parameter.normal_(0, scale)
                state = torch.randn(length, 4, dtype=torch.float64)
                state[2:4].zero_()
                state[-2:] *= 10
                mapped, logdet = model(state)
                inverse, inverse_logdet = model.inverse(mapped)
                torch.testing.assert_close(inverse, state, rtol=2e-13, atol=2e-13)
                torch.testing.assert_close(inverse_logdet, -logdet, rtol=0, atol=2e-13)
                differential = torch.autograd.functional.jacobian(lambda x: model(x)[0], state, vectorize=True)
                singular = torch.linalg.svdvals(differential.reshape(state.numel(), state.numel()))
                assert math.exp(-0.9) <= float(singular[-1]) <= float(singular[0]) <= math.exp(0.9)
                numerical = torch.linalg.slogdet(differential.reshape(state.numel(), state.numel())).logabsdet
                torch.testing.assert_close(numerical, logdet, rtol=0, atol=2e-13)


if __name__ == "__main__":
    verify_bounds()
    run_study(OUTPUT, MODELS, factory=build_model, diagnostics=context_diagnostics)
