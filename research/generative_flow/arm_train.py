import os

import torch

from research.generative_flow.model import ModelConfig
from research.generative_flow.train import Run,train


ARM="gram"
DEPTH=12
SEED=612
UPDATES=5000


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    arm=os.environ.get("GENERATIVE_FLOW_ARM",ARM)
    if arm not in ("gram","directional","coupling","static"):
        raise ValueError(f"Unknown flow arm {arm}")
    model=ModelConfig("cifar",arm,DEPTH,SEED,preprocessing="logit_dct")
    train(Run(model,UPDATES,24,(100,1000,2500,5000)))
