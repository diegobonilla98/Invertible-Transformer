import time

from research.generative_flow import confirmation
from research.generative_flow.campaign import ARMS,DEPTH,SEED
from research.generative_flow.train import RUNS


SEALED_UPDATE=5000
CONFIRMATION_COHORT=0


def main():
    selected=tuple(RUNS/f"cifar_{arm}_d{DEPTH}_s{SEED}_logit_dct"/f"{SEALED_UPDATE:06d}.pt" for arm in ARMS)
    while not all(path.exists() for path in selected):
        time.sleep(10)
    confirmation.DATASET="cifar"
    confirmation.SELECTED=selected
    confirmation.OUTPUT=RUNS/"confirmation"
    confirmation.COHORT=CONFIRMATION_COHORT
    confirmation.main()


if __name__=="__main__":
    main()
