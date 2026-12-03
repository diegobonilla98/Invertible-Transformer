import os

import torch

from research.generative_flow.data import source
from research.generative_flow.model import ModelConfig
from research.generative_flow.train import Run,train


DATASET="mnist"
TRIALS={
    "mnist":dict(preprocessing="copula",depth=6,batch=48,updates=4000,milestones=(500,1500,3000,4000),
                 parent="mnist_gram_d6_s612_copula/005000.pt"),
    "cifar":dict(preprocessing="logit_dct",depth=12,batch=24,updates=5000,milestones=(500,1500,3000,5000),
                 parent="cifar_gram_d12_s612_logit_dct/010000.pt"),
}


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    dataset=os.environ.get("GENERATIVE_FLOW_DATASET",DATASET)
    trial=TRIALS[dataset]
    data=source(dataset)
    for candidate in (True,False):
        model=ModelConfig(dataset,"gram",trial["depth"],612,preprocessing=trial["preprocessing"],energy_scale=candidate)
        train(Run(model,trial["updates"],trial["batch"],trial["milestones"],learning_rate=.00065,parent=trial["parent"]),data)


if __name__=="__main__":
    main()
