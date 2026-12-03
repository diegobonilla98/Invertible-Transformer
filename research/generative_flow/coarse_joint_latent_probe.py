import json
from pathlib import Path

import torch

from research.generative_flow.coarse_joint_trial import plans
from research.generative_flow.coherence_probe import phase_dependencies
from research.generative_flow.data import partitions,source
from research.generative_flow.samples import random_latents
from research.generative_flow.train import RUNS,noise_like,restore_model


ROOT=Path(__file__).resolve().parent
COUNT=1024
HOLDOUT_SEED=486191
GAUSSIAN_SEED=942303
STEP=4000


def summarize(model,latents):
    groups=model.pyramid.stages
    shapes=[(group.tokens,group.width-group.address) for group in groups]
    shapes.append((model.pyramid.coarse.tokens,model.pyramid.coarse.width))
    bands=latents.flatten(1).double().split(model.pyramid.latent_sizes,-1)
    summaries={name:phase_dependencies(values.unflatten(1,shape))
               for name,values,shape in zip(("fine","middle","coarse"),bands,shapes,strict=True)}
    energy=torch.stack([band.square().mean(1) for band in bands])
    return dict(bands=summaries,band_energy_correlation=torch.corrcoef(energy).tolist())


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    raw,digest=source("cifar")
    indices=partitions("cifar")["validation"][:COUNT]
    held=noise_like(raw[indices],torch.Generator().manual_seed(HOLDOUT_SEED),"cpu")
    plan=plans()[0][1]
    cases={"calibrated_parent":RUNS/plan.parent,"joint_content":RUNS/plan.name/f"{STEP:06d}.pt"}
    report=dict(count=COUNT,held_seed=HOLDOUT_SEED,gaussian_seed=GAUSSIAN_SEED,step=STEP,source_sha256=digest)
    for name,path in cases.items():
        model,saved=restore_model(path,"cpu")
        if saved["source_sha256"]!=digest:
            raise ValueError(f"Source mismatch for {path}.")
        encoded=torch.cat([model.encode(x)[0] for x in held.split(16)])
        report[name]=summarize(model,encoded)
    report["gaussian"]=summarize(model,random_latents(COUNT,model,GAUSSIAN_SEED))
    output=ROOT/"coarse_joint_latent_probe.json"
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
