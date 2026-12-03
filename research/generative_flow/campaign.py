import json
import os

import torch

from research.generative_flow.data import source
from research.generative_flow.model import ModelConfig
from research.generative_flow.train import RUNS,Run,checkpoint,train


DATASET="cifar"
DEPTH=12
SEED=612
ARMS=("gram","directional","coupling")
MILESTONES=(100,1000,2500,5000,10000)
FIRST_TRANCHE=5000
RESUME_AT=0
BOUNDARIES=(1000,2500,5000,10000,25000,50000)


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    data=source(DATASET)
    config_path=RUNS/f"{DATASET}_d{DEPTH}_campaign.json"
    config_path.parent.mkdir(parents=True,exist_ok=True)
    target=int(os.environ.get("GENERATIVE_FLOW_TARGET",FIRST_TRANCHE))
    runs=[Run(ModelConfig(DATASET,arm,DEPTH,SEED,preprocessing="logit_dct"),target,24,MILESTONES) for arm in ARMS]
    if RESUME_AT:
        if target<=RESUME_AT:
            raise ValueError(f"Target {target} must exceed checkpoint step {RESUME_AT}.")
        for run in runs:
            path=RUNS/run.name/"latest.pt"
            if not path.is_file():
                raise FileNotFoundError(path)
            saved=checkpoint(path)
            if saved["step"]<RESUME_AT or not {"optimizer","rng"}<=saved.keys():
                raise ValueError(f"{path} must contain optimizer state at or after step {RESUME_AT}.")
    boundaries=tuple(step for step in BOUNDARIES if RESUME_AT<step<target)+(target,)
    plan=dict(dataset=DATASET,depth=DEPTH,seed=SEED,arms=ARMS,milestones=MILESTONES,target=target,
              resume_at=RESUME_AT,boundaries=boundaries,train_source_sha256=data[1],torch=str(torch.__version__))
    config_path.write_text(json.dumps(plan,indent=2),encoding="utf-8")
    for stop in boundaries:
        for run in runs:
            path=RUNS/run.name/f"{stop:06d}.pt"
            if RESUME_AT and path.is_file():
                continue
            train(Run(run.model,stop,run.batch,run.milestones),data)
            if RESUME_AT and not path.is_file():
                raise RuntimeError(f"Missing checkpoint after continuation: {path}")


if __name__=="__main__":
    main()
