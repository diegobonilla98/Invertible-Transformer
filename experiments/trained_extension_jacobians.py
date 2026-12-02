from experiments.stage_d_gram_followup import CONFIG as FOLLOWUP_CONFIG
from experiments.stage_d_gram_followup import OUTPUT as FOLLOWUP_OUTPUT
from experiments.stage_d_gram_followup import build_model as followup_model
from experiments.stage_d_paired_exchange import CONFIG as EXCHANGE_CONFIG
from experiments.stage_d_paired_exchange import OUTPUT as EXCHANGE_OUTPUT
from experiments.stage_d_paired_exchange import build_model as exchange_model
from experiments.trained_gram_lift_jacobians import ROOT, audit_checkpoints


STUDIES = ((FOLLOWUP_CONFIG, FOLLOWUP_OUTPUT, followup_model),
           (EXCHANGE_CONFIG, EXCHANGE_OUTPUT, exchange_model))


def main():
    audit_checkpoints(STUDIES, ROOT / "trained_extension_jacobians.json")


if __name__ == "__main__":
    main()
