from experiments.stage_b_anchored_fit import CONFIG, ROOT, run_study
from experiments.stage_b_centered_budget import BUDGET, CONTEXT_ALLOCATION, context_diagnostics
from src.architectures.budgeted_fit import BudgetedSequenceFlow


OUTPUT = ROOT / "stage_b_exact_angle_budget_v1"
MODELS = ["centered_context_exact", "headwise_context_exact", "headwise_equal_exact"]


def build_model(name):
    allocation = CONTEXT_ALLOCATION if "_context_" in name else None
    return BudgetedSequenceFlow(
        CONFIG["features"], CONFIG["depth"], BUDGET, heads=CONFIG["heads"], width=CONFIG["width"],
        bins=CONFIG["bins"], positional=False, weight_bound="schatten4", source_floor=CONFIG["source_floor"],
        budget_weights=allocation, weighted_certificate="headwise" if name.startswith("headwise") else "centered",
        exact_log_shear=True,
    )


if __name__ == "__main__":
    run_study(OUTPUT, MODELS, factory=build_model, diagnostics=context_diagnostics)
