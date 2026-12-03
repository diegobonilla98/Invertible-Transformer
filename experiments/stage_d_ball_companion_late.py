from experiments import stage_d_anchor_capacity_fit as anchors
from experiments import stage_d_ball_companion_fit as balls
from experiments import stage_d_sparse_banded_fit as study


OUTPUT = study.OUTPUT.parent / "stage_d_ball_companion_late_v1"
PROTOCOL = study.ROOT / "research" / "ball_companion_late_protocol.md"
MODELS = ("anchor_full", "ball_angular", "ball_rotation", "dense_coupling")
COMPARISONS = (("ball_angular", "anchor_full"), ("ball_angular", "ball_rotation"), ("ball_angular", "dense_coupling"))
STEPS = 2320


def readiness():
    return anchors.readiness(balls.build, ("ball_angular", "ball_rotation"))


def main():
    study.BUDGETS = ("updates",)
    study.STEPS = STEPS
    study.run(OUTPUT, PROTOCOL, MODELS, balls.build, readiness, COMPARISONS)


if __name__ == "__main__":
    main()
