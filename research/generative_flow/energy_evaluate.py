import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import label

from research.generative_flow.coherence_probe import layer_records,neighborhoods,phase_dependencies
from research.generative_flow.data import partitions,source
from research.generative_flow.energy_trial import TRIALS
from research.generative_flow.interface import ENDPOINT_CORRECTION_BPD
from research.generative_flow.model import ModelConfig,bits_per_dimension
from research.generative_flow.paired import describe
from research.generative_flow.samples import random_latents
from research.generative_flow.train import RUNS,Run,noise_like,restore_model


ROOT=Path(__file__).resolve().parent
DEVICE="cpu"
VALIDATION_COUNT=1024
SAMPLE_COUNT=512
SAMPLE_SEED=942303


def component_rows(images):
    masks=images[:,0].detach().cpu().numpy()>=128
    rows=[]
    for mask in masks:
        marks,count=label(mask,structure=np.ones((3,3),dtype=np.int8))
        sizes=np.bincount(marks.ravel())[1:]
        total=mask.sum()
        rows.append((count,float(sizes.max()/total) if total else 0.,float((sizes<=2).sum()),float(total)))
    return np.asarray(rows)


def components(images):
    return dict(zip(("components","largest_foreground_fraction","tiny_components","foreground_pixels"),
                    component_rows(images).mean(0).tolist()))


def record(checkpoint,held,source_sha):
    model,saved=restore_model(checkpoint,DEVICE)
    assert saved["source_sha256"]==source_sha
    state=[model.encode(x) for x in held.split(32)]
    likelihood=torch.cat([bits_per_dimension(z,ld) for z,ld in state]).double()+ENDPOINT_CORRECTION_BPD
    latents=torch.cat([z for z,_ in state])
    gaussian=random_latents(SAMPLE_COUNT,model,SAMPLE_SEED)
    generated=torch.cat([model.decode(chunk)[0] for chunk in gaussian.split(16)])
    info=dict(bpd=describe(likelihood),latent=phase_dependencies(latents[:SAMPLE_COUNT]),
              generated=neighborhoods(generated,model.tile),layers=layer_records(model,held[:16]))
    if model.config.dataset=="mnist":
        info["generated"]["foreground"]=components(generated)
    return likelihood,info


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    report=dict(validation_count=VALIDATION_COUNT,gaussian_samples=SAMPLE_COUNT,gaussian_seed=SAMPLE_SEED)
    for dataset,trial in TRIALS.items():
        raw,sha=source(dataset)
        held=noise_like(raw[partitions(dataset)["validation"][:VALIDATION_COUNT]],torch.Generator().manual_seed(486191),DEVICE)
        values,parent=record(RUNS/trial["parent"],held,sha)
        by_stage={}
        report[dataset]=dict(parent=parent,stages=by_stage)
        if dataset=="mnist":
            report[dataset]["held_foreground"]=components(held[:SAMPLE_COUNT])
        for step in (500,1500,3000,trial["updates"]):
            entries={}
            for candidate in (False,True):
                config=ModelConfig(dataset,"gram",trial["depth"],612,preprocessing=trial["preprocessing"],energy_scale=candidate)
                run=Run(config,step,trial["batch"],(),parent=trial["parent"])
                checkpoint=RUNS/run.name/f"{step:06d}.pt"
                if checkpoint.exists():
                    entries["energy" if candidate else "control"]=record(checkpoint,held,sha)
            if entries:
                by_stage[step]={name:info|{"paired_minus_parent_bpd":describe(score-values)} for name,(score,info) in entries.items()}
                if len(entries)==2:
                    by_stage[step]["energy_minus_control_bpd"]=describe(entries["energy"][0]-entries["control"][0])
                print(dataset,step,{key:info.get("bpd",info) for key,info in by_stage[step].items()},flush=True)
    (ROOT/"energy_evaluation.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()
