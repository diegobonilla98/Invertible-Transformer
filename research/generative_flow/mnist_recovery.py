import torch

from research.generative_flow.model import ModelConfig
from research.generative_flow.train import Run,train


UPDATES=2000
CHECKPOINTS=(100,400,1000,2000)


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    train(Run(ModelConfig("mnist","gram",6,612,preprocessing="copula"),UPDATES,48,CHECKPOINTS))
