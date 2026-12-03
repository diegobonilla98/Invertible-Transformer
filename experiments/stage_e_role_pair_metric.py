from pathlib import Path

from experiments.stage_e_query_pair_metric import QueryMetricEncoder, main as run_study
from src.candidates.contextual_pair_metric import RoleContextualPairMetricCycle


OUTPUT = Path(__file__).parent / "results" / "stage_e_role_pair_metric_v1"
MODELS = ("joint", "pooled", "exchange")
HELD_SEED = 58729
ACTIVE_SEED = None


class RoleMetricEncoder(QueryMetricEncoder):
    contextual_layer = RoleContextualPairMetricCycle


def main():
    run_study(encoder=RoleMetricEncoder, output=OUTPUT, models=MODELS, active_seed=ACTIVE_SEED,
              held_seed=HELD_SEED)


if __name__ == "__main__":
    main()
