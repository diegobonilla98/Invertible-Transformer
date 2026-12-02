from experiments.stage_d_gram_lift import CONFIG as BASE_CONFIG
from experiments.stage_d_gram_lift import ROOT, run
from experiments.stage_d_gram_lift import build_model as base_model
from experiments.stage_d_grouped_fibre import build_model as grouped_model


OUTPUT = ROOT / "stage_d_wall_budget_v1"
CONFIG = {
    **BASE_CONFIG,
    "models": ["spline_coupling", "grouped_rqs"],
    "steps": 2500,
    "wall_time_seconds": 65.0,
    "alternate_model_order": True,
}


def build_model(name):
    return grouped_model(name) if name == "grouped_rqs" else base_model(name)


def main():
    run(CONFIG, OUTPUT, build_model)


if __name__ == "__main__":
    main()
