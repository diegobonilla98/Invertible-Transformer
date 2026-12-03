import json
import time

import torch

from research.generative_flow.campaign import ARMS,DATASET,DEPTH,SEED
from research.generative_flow.data import source
from research.generative_flow.model import ModelConfig
from research.generative_flow.train import RUNS,Run,train


MIN_GAIN=.015
EXTENDED_TARGET=10000


def all_at_5000(paths):
    for path in paths:
        if not path.exists():
            return False
        text=path.read_text(encoding="utf-8").strip()
        if not text.endswith("]"):
            return False
        data=json.loads(text)
        if not any(row["step"]==5000 and "validation_bpd" in row for row in data):
            return False
    return True


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    configs=[ModelConfig(DATASET,arm,DEPTH,SEED,preprocessing="logit_dct") for arm in ARMS]
    jobs=[Run(config,EXTENDED_TARGET,24,(7500,EXTENDED_TARGET)) for config in configs]
    paths=[RUNS/job.name/"metrics.json" for job in jobs]
    while not all_at_5000(paths):
        time.sleep(10)
    observations={}
    for job,path in zip(jobs,paths):
        history={row["step"]:row for row in json.loads(path.read_text(encoding="utf-8")) if "validation_bpd" in row}
        current=history[5000]
        observations[job.model.arm]={"bpd_gain":history[2500]["validation_bpd"]-current["validation_bpd"],
                                    "latent_closure":current["latent_reconstruction_relative"],
                                    "pixel_closure":current["pixel_reconstruction_max"]}
    advance=any(value["bpd_gain"]>=MIN_GAIN for value in observations.values())
    advance=advance and all(value["latent_closure"] is not None and value["latent_closure"]<.01 and
                            value["pixel_closure"]<.05 for value in observations.values())
    decision=dict(continue_all=advance,observations=observations,minimum_bpd_gain=MIN_GAIN,
                  conditioning_limits=dict(relative_latent=.01,absolute_pixels=.05))
    (RUNS/"cifar_continuation_gate.json").write_text(json.dumps(decision,indent=2),encoding="utf-8")
    print(decision,flush=True)
    if advance:
        data=source(DATASET)
        for job in jobs:
            train(job,data)


if __name__=="__main__":
    main()
