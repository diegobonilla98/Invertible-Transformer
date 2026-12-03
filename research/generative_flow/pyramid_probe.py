import hashlib
import json
from pathlib import Path

import torch
from torch.nn.functional import avg_pool2d

from research.generative_flow.energy_evaluate import components
from research.generative_flow.pyramid_trial import CONFIG
from research.generative_flow.replay import accurate
from research.generative_flow.samples import grid,random_latents
from research.generative_flow.train import RUNS,Run,restore_model


ROOT=Path(__file__).resolve().parent
COUNT=128
SEEDS=(65339,87520)
STEP=3000


def images(model,latent):
    return torch.cat([model.decode(batch)[0] for batch in latent.split(16)])


def jitter_energy(x,y):
    delta=((x-y)/256).float()
    result=dict(pixels=float(delta.square().mean()),coarse=float(avg_pool2d(delta,4,4).square().mean()))
    if x.size(-1)==32:
        edge=(delta[...,1:]-delta[...,:-1]).square()
        border=torch.arange(1,x.size(-1))%8==0
        result.update(boundary_jumps=float(edge[...,border].mean()),interior_jumps=float(edge[...,~border].mean()))
    return result


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    folder=RUNS/Run(CONFIG,0,48,(),jitter_calibration=True).name
    path=folder/f"{STEP:06d}.pt"
    model,saved=restore_model(path,"cpu")
    a,b=[random_latents(COUNT,model,seed) for seed in SEEDS]
    first,second=images(model,a),images(model,b)
    baseline=jitter_energy(first,second)
    flat_a=a.flatten(1)
    flat_b=b.flatten(1)
    start=0
    outputs={}
    output=folder/"samples"
    for band,width in zip(("fine_detail","middle_detail","top"),model.pyramid.latent_sizes):
        stop=start+width
        mix=flat_a.clone()
        mix[:,start:stop]=flat_b[:,start:stop]
        swapped=images(model,mix.reshape_as(a))
        change=jitter_energy(first,swapped)
        outputs[band]=dict(energy=change,fraction_of_independent={k:change[k]/baseline[k] for k in change})
        grid(swapped[:64],output/f"{STEP:06d}_diagnostic_replace_{band}.png")
        start=stop
    grid(first[:64],output/f"{STEP:06d}_diagnostic_replace_reference.png")
    calc=accurate(model)
    gaussian=a[:16].double()
    generated,ild=calc.decode(gaussian)
    valid=((generated>0)&(generated<256)).flatten(1).all(-1)
    returned,ld=calc.encode(generated[valid]) if valid.any() else (None,None)
    logits,stage_ild=calc.transform(gaussian,inverse=True)
    stage_z,stage_ld=calc.transform(logits)
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    report=dict(step=saved["step"],sha256=digest,count=COUNT,seeds=SEEDS,independent=baseline,interventions=outputs,
                fp64_gaussian_cycle=float((gaussian[valid]-returned).abs().max()) if valid.any() else None,
                fp64_logdet_cycle=float((ild[valid]+ld).abs().max()) if valid.any() else None,
                fp64_images_inside_open_chart=int(valid.sum()),
                fp64_prelogit_stage_cycle=float((gaussian-stage_z).abs().max()),
                fp64_prelogit_stage_logdet_cycle=float((stage_ild+stage_ld).abs().max()),
                max_absolute_pixel_logit=float(logits.abs().max()),
                smallest_pixel_distance_to_endpoint=float(torch.minimum(generated,256-generated).min()))
    if model.config.dataset=="mnist":
        report["largest_foreground_fraction"]=components(first)["largest_foreground_fraction"]
    record="pyramid_probe.json" if STEP==3000 else f"pyramid_probe_{STEP}.json"
    if model.config.dataset=="cifar":
        record=f"cifar_pyramid_probe_{STEP}.json"
    (ROOT/record).write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print(report,flush=True)


if __name__=="__main__":
    main()
