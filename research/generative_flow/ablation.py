import time

import torch

from research.generative_flow.model import ModelConfig
from research.generative_flow.train import RUNS,Run,train


DEPTH=12
SEED=612
UPDATES=2500
DEVICE="cpu"


if __name__=="__main__":
    torch.set_num_threads(2)
    ready=RUNS/f"cifar_gram_d{DEPTH}_s{SEED}_logit_dct"/f"{UPDATES:06d}.pt"
    while not ready.exists():
        time.sleep(3)
    model=ModelConfig("cifar","static",DEPTH,SEED,preprocessing="logit_dct")
    train(Run(model,UPDATES,24,(100,1000,2500)),device=DEVICE)
