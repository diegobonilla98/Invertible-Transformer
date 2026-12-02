from experiments.stage_d_gram_lift import CONFIG as BASE_CONFIG
from experiments.stage_d_gram_lift import ROOT, run
from experiments.stage_d_gram_lift import build_model as base_model
from experiments.stage_d_grouped_fibre import build_model as grouped_model
from src.architectures.positional_spline import PositionalSplineFeatureTransport


OUTPUT = ROOT / "stage_d_positional_spline_v1"
CONFIG = {
    **BASE_CONFIG,
    "models": ["spline_coupling", "grouped_rqs", "position_coupling", "position_grouped_rqs"],
    "position_basis": "centralized row/column and second-order spatial polynomials",
    "reference_tokens": 49,
    "captured_training": True,
    "alternate_model_order": True,
}


def build_model(name):
    features = CONFIG["patch_size"]**2
    model = grouped_model("grouped_rqs") if name.endswith("grouped_rqs") else base_model("spline_coupling")
    if name.startswith("position"):
        for block in model.layers:
            feature = PositionalSplineFeatureTransport(
                features, bins=CONFIG["bins"], bound=CONFIG["bound"], reference_tokens=CONFIG["reference_tokens"],
            )
            changes = feature.load_state_dict(block.features.state_dict(), strict=False)
            assert changes.missing_keys == ["position_affine"] and not changes.unexpected_keys
            block.features = feature
    return model


def main():
    run(CONFIG, OUTPUT, build_model)


if __name__ == "__main__":
    main()
