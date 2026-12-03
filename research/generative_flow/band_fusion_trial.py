import hashlib
import json
from dataclasses import replace
from pathlib import Path

import torch

from research.generative_flow.data import partitions,source
from research.generative_flow.model import AttentionBlock,ImageGenerator,parameter_count
from research.generative_flow.pyramid import position_grid
from research.generative_flow.pyramid_evaluate import compare_runs
from research.generative_flow.pyramid_trial import CONFIG
from research.generative_flow.samples import random_latents
from research.generative_flow.train import RUNS,Run,load_fork,noise_like,restore_model,train


ROOT=Path(__file__).resolve().parent
BASE=replace(CONFIG,coarse_affine=True,coarse_affine_bands=2)
PARENT_STEP=5000
UPDATES=4000
MILESTONES=(100,500,1500,3000,4000)
LEARNING_RATE=.001
DEVICE="cuda"
VERIFY_ONLY=False
EVALUATE_ONLY=False


def plans():
    folder=Run(BASE,0,48,(),jitter_calibration=True).name
    parent=f"{folder}/{PARENT_STEP:06d}.pt"
    return tuple((mode,Run(replace(BASE,band_fusion=mode),UPDATES,48,MILESTONES,learning_rate=LEARNING_RATE,
                           parent=parent,jitter_calibration=True)) for mode in ("content","position"))


def verify_jacobian():
    torch.manual_seed(25611)
    shape=(1,4,4)
    pos=position_grid(2,2).double().unsqueeze(0)
    x=torch.randn(shape,dtype=torch.float64)
    prior=torch.randn_like(x)
    result={}
    for mode in ("content","position"):
        block=AttentionBlock(4,1,1,"gram",radix=4,joint=mode,joint_only=True).double()
        with torch.no_grad():
            block.joint.strength.fill_(.7)
            block.fusion_scale.weight.normal_(std=.13)
            block.location.weight.normal_(std=.13)
            block.motion.fill_(.6)
        z,ld=block(x,pos,False)
        reconstructed,ild=block(z,pos,True)
        reverse,prior_ld=block(prior,pos,True)
        closed,return_ld=block(reverse,pos,False)
        jacobian=torch.autograd.functional.jacobian(lambda v:block(v.reshape(shape),pos,False)[0].flatten(),
                                                     x.flatten(),vectorize=True)
        _,det=torch.linalg.slogdet(jacobian)
        errors=torch.stack(((reconstructed-x).abs().max(),(closed-prior).abs().max(),(ld+ild).abs().max(),
                            (prior_ld+return_ld).abs().max(),(ld-det).abs().max())).detach()
        torch.testing.assert_close(errors,torch.zeros_like(errors),rtol=0,atol=2e-10)
        impulse=x.new_zeros(1,4,3)
        impulse[0,0,0]=1
        stat=x[...,:1] if mode=="content" else torch.zeros_like(x[...,:1])
        transported,_=block.joint(torch.cat((stat,pos),dim=-1),impulse)
        cross_feature=float(transported[0,1:,1:].detach().abs().max())
        assert cross_feature>1e-4
        result[mode]=dict(zip(("data_cycle","prior_cycle","data_logdet_cycle","prior_logdet_cycle","ambient_logdet"),errors.tolist()))
        result[mode]["signed_cross_feature_response"]=cross_feature
    return result


def verify_parent(images,digest,pair):
    path=RUNS/pair[0][1].parent
    base,_=restore_model(path,"cpu")
    indices=partitions(BASE.dataset)["validation"][:8]
    held=noise_like(images[indices],torch.Generator().manual_seed(486191),"cpu")
    with torch.no_grad():
        reference=base.encode(held)
    report={}
    for mode,run in pair:
        torch.manual_seed(BASE.seed)
        model=ImageGenerator(run.model)
        load_fork(model,path,digest,True)
        z,ld=model.encode(held)
        torch.testing.assert_close(z,reference[0],rtol=0,atol=2e-6)
        torch.testing.assert_close(ld,reference[1],rtol=0,atol=5e-5)
        (.5*z.square().flatten(1).sum(1)-ld).mean().backward()
        gradients={}
        for field in ("joint.strength","fusion_scale.weight","location.weight"):
            values=torch.cat([parameter.grad.flatten() for key,parameter in model.named_parameters()
                              if key.startswith("band_fusion.") and key.endswith(field)])
            assert torch.isfinite(values).all() and (values!=0).any()
            gradients[field]=float(values.square().mean().sqrt())
        full=model.double()
        gaussian=random_latents(16,full,981131)
        with torch.no_grad():
            geometry,ild=full.transform(gaussian,inverse=True)
            returned,rld=full.transform(geometry)
        torch.testing.assert_close(returned,gaussian,rtol=0,atol=2e-8)
        torch.testing.assert_close(ild+rld,torch.zeros_like(rld),rtol=0,atol=2e-8)
        report[mode]=dict(parameters=parameter_count(model),gradient_rms=gradients,
                          parent_latent_max=float((z-reference[0]).detach().abs().max()),
                          parent_logdet_max=float((ld-reference[1]).detach().abs().max()),
                          prelogit_cycle_max=float((returned-gaussian).abs().max()),
                          prelogit_logdet_cycle_max=float((ild+rld).abs().max()))
    assert report["content"]["parameters"]==report["position"]["parameters"]
    return report


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    pair=plans()
    if EVALUATE_ONLY:
        compare_runs(pair,ROOT/"band_fusion_evaluation.json")
        return
    data=source(BASE.dataset)
    parent=pair[0][1].parent
    with (RUNS/parent).open("rb") as file:
        fingerprint=hashlib.file_digest(file,"sha256").hexdigest()
    report=dict(jacobian=verify_jacobian(),parent=verify_parent(*data,pair),parent_checkpoint=parent,
                parent_sha256=fingerprint)
    (ROOT/"band_fusion_exactness.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print(report,flush=True)
    if not VERIFY_ONLY:
        for _,run in pair:
            train(run,data,device=DEVICE)


if __name__=="__main__":
    main()
