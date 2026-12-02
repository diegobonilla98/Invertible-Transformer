from experiments.stage_d_fused_direct import CONFIG as BASE_CONFIG
from experiments.stage_d_fused_direct import build_model as prior_model
from experiments.stage_d_gram_lift import ROOT, run
from src.architectures.fused_feature_rqs import fused_feature_rqs
from src.architectures.spline_transport import SplineTransport


UPDATE_OUTPUT = ROOT / "stage_d_feature_backend_update_v1"
TIME_OUTPUT = ROOT / "stage_d_feature_backend_time_v1"
TIME_CONFIG = {**BASE_CONFIG, "models": ["dense_native", "dense_fused", "direct_native", "direct_fused"],
               "seeds": [711, 727, 751], "opt_in_feature_evaluator": "labels ending in fused"}
UPDATE_CONFIG = {key: value for key, value in TIME_CONFIG.items() if key != "wall_time_seconds"} | {"steps": 500}


def use_fused_feature_evaluator(model):
    for module in model.modules():
        if isinstance(module, SplineTransport):
            module.evaluator = fused_feature_rqs
    return model


def build_model(name):
    model = prior_model("dense_coupling" if name.startswith("dense") else "fused_two_torus")
    return use_fused_feature_evaluator(model) if name.endswith("fused") else model


def main():
    run(UPDATE_CONFIG, UPDATE_OUTPUT, build_model)
    run(TIME_CONFIG, TIME_OUTPUT, build_model)


if __name__ == "__main__":
    main()
