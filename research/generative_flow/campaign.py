import json
import os

import torch

from research.generative_flow.data import source
from research.generative_flow.model import ModelConfig
from research.generative_flow.train import RUNS,Run,train


DATASET="cifar"
DEPTH=12
SEED=612
ARMS=("gram","directional","coupling")
MILESTONES=(100,1000,2500,5000,10000)
FIRST_TRANCHE=5000


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    data=source(DATASET)
    config_path=RUNS/f"{DATASET}_d{DEPTH}_campaign.json"
    config_path.parent.mkdir(parents=True,exist_ok=True)
    target=int(os.environ.get("GENERATIVE_FLOW_TARGET",FIRST_TRANCHE))
    plan=dict(dataset=DATASET,depth=DEPTH,seed=SEED,arms=ARMS,milestones=MILESTONES,target=target,
              train_source_sha256=data[1],torch=str(torch.__version__))
    config_path.write_text(json.dumps(plan,indent=2),encoding="utf-8")
    boundaries=tuple(step for step in (1000,2500,5000,10000,25000,50000) if step<target)+(target,)
    for stop in boundaries:
        for arm in ARMS:
            config=ModelConfig(DATASET,arm,DEPTH,SEED,preprocessing="logit_dct")
            train(Run(config,stop,24,MILESTONES),data)


if __name__=="__main__":
    main()
