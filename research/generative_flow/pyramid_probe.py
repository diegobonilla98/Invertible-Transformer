import hashlib
import json
from pathlib import Path

import torch
from torch.nn.functional import avg_pool2d

from research.generative_flow.coherence_probe import neighborhoods
from research.generative_flow.data import partitions,source
from research.generative_flow.energy_evaluate import components
from research.generative_flow.pyramid_trial import CONFIG
from research.generative_flow.replay import accurate
from research.generative_flow.samples import grid,random_latents
from research.generative_flow.train import RUNS,Run,noise_like,restore_model


ROOT=Path(__file__).resolve().parent
COUNT=128
SEEDS=(65339,87520)
STEP=3000
ANCHOR_ONLY=False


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


def anchor_terminal(model,gaussian,reference):
    flat=gaussian.flatten(1)
    target=reference.flatten(1)
    coarse=model.pyramid.coarse
    count=model.pyramid.latent_sizes[-1]
    shape=(coarse.tokens,coarse.width)
    sampled=flat[:,-count:].unflatten(-1,shape)
    encoded=target[:,-count:].unflatten(-1,shape)
    encoded_norm=encoded.norm(dim=-1,keepdim=True)
    sampled_norm=sampled.norm(dim=-1,keepdim=True)
    tokens=torch.arange(coarse.tokens,device=encoded.device)
    by_token_index=(torch.arange(len(encoded),device=encoded.device)[:,None]+tokens)%len(encoded)
    shuffled=encoded[by_token_index,tokens]
    norms=encoded_norm/sampled_norm.clamp_min(1e-12)
    directions=encoded*(sampled_norm/encoded_norm.clamp_min(1e-12))
    globally=encoded.flatten(1).norm(dim=-1,keepdim=True)/sampled.flatten(1).norm(dim=-1,keepdim=True).clamp_min(1e-12)
    return {"gaussian":gaussian,
            "encoded_top":torch.cat((flat[:,:-count],target[:,-count:]),1).reshape_as(gaussian),
            "shuffled_encoded_top":torch.cat((flat[:,:-count],shuffled.flatten(1)),1).reshape_as(gaussian),
            "encoded_top_direction":torch.cat((flat[:,:-count],directions.flatten(1)),1).reshape_as(gaussian),
            "encoded_top_energy":torch.cat((flat[:,:-count],(sampled*norms).flatten(1)),1).reshape_as(gaussian),
            "encoded_global_energy":torch.cat((flat[:,:-count],(sampled*globally.unsqueeze(-1)).flatten(1)),1).reshape_as(gaussian),
            "encoded_detail":torch.cat((target[:,:-count],flat[:,-count:]),1).reshape_as(gaussian)}


@torch.no_grad()
def anchor_probe(model,checkpoint,source_sha):
    dataset=model.config.dataset
    raw,digest=source(dataset)
    if source_sha!=digest:
        raise ValueError(f"Source mismatch for {checkpoint}.")
    held=raw[partitions(dataset)["validation"][:COUNT]]
    real=noise_like(held,torch.Generator().manual_seed(486191),"cpu")
    reference=torch.cat([model.encode(batch)[0] for batch in real.split(16)])
    independent=random_latents(COUNT,model,SEEDS[0])
    cases=anchor_terminal(model,independent,reference)
    folder=checkpoint.parent/"samples"/"held_anchor_diagnostic"
    folder.mkdir(parents=True,exist_ok=True)
    report=dict(count=COUNT,seed=SEEDS[0],source_sha256=digest,step=STEP,results={})
    with checkpoint.open("rb") as file:
        report["checkpoint_sha256"]=hashlib.file_digest(file,"sha256").hexdigest()
    for label,z in cases.items():
        decoded=images(model,z)
        stats=neighborhoods(decoded,4 if dataset=="mnist" else 8)
        if dataset=="mnist":
            stats["foreground"]=components(decoded.floor().clamp(0,255))
        report["results"][label]=stats
        grid(decoded[:64],folder/f"{STEP:06d}_{label}.png")
    (ROOT/f"{dataset}_held_anchor_{STEP}.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print(report,flush=True)


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    folder=RUNS/Run(CONFIG,0,48,(),jitter_calibration=True).name
    path=folder/f"{STEP:06d}.pt"
    model,saved=restore_model(path,"cpu")
    if ANCHOR_ONLY:
        anchor_probe(model,path,saved["source_sha256"])
        return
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
