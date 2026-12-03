import hashlib
import json
import math
from pathlib import Path

import torch

from research.generative_flow.coarse_band_attention_context import without_gram,without_stack
from research.generative_flow.coarse_band_attention_trial import plans
from research.generative_flow.coarse_covariance_checkpoint import sha256
from research.generative_flow.coarse_polar_probe import latent_polar_controls
from research.generative_flow.data import partitions,source
from research.generative_flow.mnist_band_coordination import COUNT,SEED,START,decode_hierarchy,hierarchy_latents
from research.generative_flow.mnist_recognition import ANCHOR_NOISE_SEED,CLASSIFIER_SEED,EPOCHS,LABEL_COMPRESSED_SHA256
from research.generative_flow.mnist_recognition import feature_moments,features_and_probabilities,fit,load_labels,record
from research.generative_flow.paired import describe
from research.generative_flow.pyramid_context import position_routes
from research.generative_flow.samples import grid,random_latents
from research.generative_flow.train import RUNS,noise_like,restore_model


ROOT=Path(__file__).resolve().parent
WIDE_STEP=0
INDEPENDENT_SEED=SEED+1


def coarse_sites(middle,top):
    return torch.cat((middle.unflatten(-1,(top.size(-1),3)),top.unsqueeze(-1)),-1)


def mmd_squared(left,right):
    within=[]
    for values in (left,right):
        kernel=(-torch.cdist(values,values).square()).exp()
        within.append((kernel.sum()-kernel.diagonal().sum())/(len(values)*(len(values)-1)))
    between=(-torch.cdist(left,right).square()).exp().mean()
    return float(within[0]+within[1]-2*between)


def distribution_gap(native,held,independent):
    def features(coarse):
        coarse=coarse.double()
        radii=coarse.norm(dim=-1,keepdim=True).clamp_min(1e-12)
        scale=math.sqrt(radii.size(1))
        return {"directions":(coarse/radii).flatten(1)/scale,"log_radii":radii.squeeze(-1).log()/scale}
    sample,real,control=(features(values) for values in (native,held,independent))
    return {name:dict(held_vs_gaussian=mmd_squared(real[name],sample[name]),
                      gaussian_vs_independent_gaussian=mmd_squared(sample[name],control[name]))
            for name in sample}


def centered_coarse(model,latent):
    sizes=model.pyramid.latent_sizes
    _,middle,top=hierarchy_latents(model,latent).flatten(1).split(sizes,dim=-1)
    center=coarse_sites(*model.coarse_affine.center.to(latent).split(sizes[1:])).unsqueeze(0)
    return coarse_sites(middle,top)-center


@torch.no_grad()
def stack_distribution_controls(model,centered_held,prior,independent):
    stack=model.coarse_band_attention
    controls={}
    for label,intervention in (("zero_gram",without_gram(stack)),("position_routing",position_routes(stack.blocks)),
                               ("identity_stack",without_stack(stack))):
        with intervention:
            sample=centered_coarse(model,prior)
            control=centered_coarse(model,independent)
        controls[label]=distribution_gap(sample,centered_held,control)
    return controls


@torch.no_grad()
def measure(model,continuous,targets,classifier,reference,folder):
    encoded=torch.cat([model.encode(x)[0] for x in continuous.split(16)])
    prior=random_latents(len(continuous),model,SEED)
    sizes=model.pyramid.latent_sizes
    native=hierarchy_latents(model,prior)
    fine,prior_mid,prior_top=native.flatten(1).split(sizes,dim=-1)
    _,held_mid,held_top=hierarchy_latents(model,encoded).flatten(1).split(sizes,dim=-1)
    independent=random_latents(len(continuous),model,INDEPENDENT_SEED)
    center=coarse_sites(*model.coarse_affine.center.to(native).split(sizes[1:])).unsqueeze(0)
    centered_native=coarse_sites(prior_mid,prior_top)-center
    centered_held=coarse_sites(held_mid,held_top)-center
    centered_independent=centered_coarse(model,independent)
    controls=latent_polar_controls(centered_native,centered_held)
    folder.mkdir(parents=True,exist_ok=True)
    results={}
    scores={}
    for label,values in controls.items():
        coarse=values+center
        z=torch.cat((fine,coarse[...,:3].flatten(1),coarse[...,3]),-1).reshape_as(prior)
        if label=="native":
            z=native
        pixels=torch.cat([decode_hierarchy(model,chunk)[0].floor().clamp(0,255).to(torch.uint8) for chunk in z.split(16)])
        features,probabilities=features_and_probabilities(classifier,pixels)
        scores[label]=(probabilities.argmax(1)==targets).double()
        results[label]=record(reference,features,probabilities)|dict(held_label_accuracy=describe(scores[label]))
        grid(pixels[:64],folder/f"{label}.png")
    paired={f"joint_{group}_minus_shuffled":describe(scores[f"joint_{group}"]-scores[f"shuffled_{group}"])
            for group in ("directions","radii")}
    paired["joint_directions_minus_joint_radii"]=describe(scores["joint_directions"]-scores["joint_radii"])
    gap=distribution_gap(centered_native,centered_held,centered_independent)
    report=dict(cases=results,paired=paired,mmd_squared=gap)
    if model.coarse_band_attention is not None:
        report["stack_interventions"]=stack_distribution_controls(model,centered_held,prior,independent)
    return report


def main():
    torch.set_num_threads(3)
    raw,digest=source("mnist")
    labels=load_labels()
    split=partitions("mnist")
    ids=split["validation"][START:START+COUNT]
    held=raw[ids]
    continuous=noise_like(held,torch.Generator().manual_seed(ANCHOR_NOISE_SEED),"cpu")
    classifier,_=fit(raw,labels,split["train"])
    with torch.no_grad():
        features,_=features_and_probabilities(classifier,held)
        reference=feature_moments(features)
    weights=hashlib.sha256()
    for value in classifier.state_dict().values():
        weights.update(value.numpy().tobytes())
    plan=dict(plans())["content"]
    paths={"calibrated_parent":RUNS/plan.parent}
    if WIDE_STEP:
        paths["coarse_band_attention"]=RUNS/plan.name/f"{WIDE_STEP:06d}.pt"
    results={}
    for name,path in paths.items():
        model,saved=restore_model(path,"cpu")
        if saved["source_sha256"]!=digest:
            raise ValueError(f"Source mismatch for {path}.")
        folder=path.parent/"samples"/f"band_polar_{path.stem}"
        measured=measure(model,continuous,labels[ids],classifier,reference,folder)
        results[name]=dict(checkpoint=path.relative_to(RUNS).as_posix(),sha256=sha256(path),**measured)
        print(name,{label:values["held_label_accuracy"] for label,values in measured["cases"].items()},flush=True)
    spec=dict(validation_start=START,validation_count=len(ids),held_dequantization_seed=ANCHOR_NOISE_SEED,gaussian_seed=SEED,
              independent_gaussian_seed=INDEPENDENT_SEED,mmd_kernel="exp(-squared_distance)",
              classifier_seed=CLASSIFIER_SEED,classifier_epochs=EPOCHS,classifier_sha256=weights.hexdigest(),source_sha256=digest,
              labels_sha256=LABEL_COMPRESSED_SHA256,torch_version=str(torch.__version__))
    output=ROOT/f"mnist_band_polar_{WIDE_STEP or 'parent'}.json"
    output.write_text(json.dumps(dict(configuration=spec,models=results),indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
