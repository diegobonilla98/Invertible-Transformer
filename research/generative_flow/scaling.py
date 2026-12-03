import time

import torch

from research.generative_flow.model import ModelConfig
from research.generative_flow.train import RUNS,Run,train


DATASET="cifar"
DEPTH=3
UPDATES=2500
DEVICE="cpu"
SEED=612
REQUIRE_FIRST_DEEP=RUNS/"cifar_gram_d12_s612_logit_dct"/"001000.pt"


if __name__=="__main__":
    torch.set_num_threads(2)
    while not REQUIRE_FIRST_DEEP.exists():
        time.sleep(3)
    config=ModelConfig(DATASET,"gram",DEPTH,SEED,preprocessing="logit_dct")
    train(Run(config,UPDATES,24,(100,1000,2500)),device=DEVICE)
