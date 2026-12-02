from experiments.stage_b_anchored_fit import ROOT, run_study


OUTPUT = ROOT / "stage_b_anchored_fixed_gain_v1"


if __name__ == "__main__":
    run_study(OUTPUT, ["fixed_angle_limit_9"])
