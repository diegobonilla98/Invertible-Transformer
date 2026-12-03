import hashlib
import json
from dataclasses import replace
from pathlib import Path

import torch

from research.generative_flow.data import partitions,source
from research.generative_flow.model import AttentionBlock,ImageGenerator,parameter_count
from research.generative_flow.pyramid import position_grid
from research.generative_flow.pyramid_evaluate import compare_runs
from research.generative_flow.pyramid_trial import CIFAR_CONFIG
from research.generative_flow.train import RUNS,Run,load_fork,noise_like,restore_model,train


ROOT=Path(__file__).resolve().parent
BASE=replace(CIFAR_CONFIG,coarse_affine=True)
PARENT_STEP=5000
UPDATES=4000
MILESTONES=(100,500,1500,3000,4000)
LEARNING_RATE=.00085
DEVICE="cuda"
VERIFY_ONLY=False
EVALUATE_ONLY=False


def plans():
    folder=Run(BASE,0,24,(),jitter_calibration=True).name
    parent=f"{folder}/{PARENT_STEP:06d}.pt"
    return tuple((mode,Run(replace(BASE,coarse_joint=mode),UPDATES,24,MILESTONES,learning_rate=LEARNING_RATE,
                           parent=parent,jitter_calibration=True)) for mode in ("content","position"))


def verify_jacobian():
    torch.manual_seed(9407)
    shape=(1,4,12)
    position=position_grid(2,2).double().unsqueeze(0)
    x=torch.randn(shape,dtype=torch.float64)
    y=torch.randn_like(x)
    errors={}
    for mode in ("content","position"):
        block=AttentionBlock(12,3,3,"gram",radix=4,joint=mode).double()
        with torch.no_grad():
            block.joint.strength.copy_(torch.tensor([-.9,.7,1.],dtype=torch.float64))
        mapped,ld=block(x,position,False)
        decoded,inv=block(mapped,position,True)
        reverse,ild=block(y,position,True)
        closed,rld=block(reverse,position,False)
        jacobian=torch.autograd.functional.jacobian(lambda v:block(v.reshape(shape),position,False)[0].flatten(),
                                                     x.flatten(),vectorize=True)
        _,det=torch.linalg.slogdet(jacobian)
        residual=torch.stack(((decoded-x).abs().max(),(closed-y).abs().max(),(ld+inv).abs().max(),
                              (ild+rld).abs().max(),(ld-det).abs().max())).detach()
        torch.testing.assert_close(residual,torch.zeros_like(residual),rtol=0,atol=2e-10)
        context=torch.cat((x[...,:3],position),-1)
        impulse=x.new_zeros(1,4,9)
        impulse[0,0,0]=1
        transported,_=block.joint(context,impulse)
        off_token_off_channel=float(transported[0,1:,1:3].detach().abs().max())
        assert off_token_off_channel>1e-4
        errors[mode]=dict(zip(("data_cycle","prior_cycle","data_logdet_cycle","prior_logdet_cycle","ambient_logdet"),residual.tolist()))
        errors[mode]["signed_cross_feature_response"]=off_token_off_channel
    return errors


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
        current=model.encode(held)
        for observed,target in zip(current,reference,strict=True):
            torch.testing.assert_close(observed,target,rtol=0,atol=0)
        z,logdet=current
        (.5*z.square().flatten(1).sum(1)-logdet).mean().backward()
        gradients=torch.cat([parameter.grad for key,parameter in model.named_parameters() if key.endswith(".joint.strength")])
        assert torch.isfinite(gradients).all() and (gradients!=0).any()
        report[mode]=dict(parameters=parameter_count(model),gain_grad_rms=float(gradients.square().mean().sqrt()))
    assert report["content"]["parameters"]==report["position"]["parameters"]
    return report


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    pair=plans()
    if EVALUATE_ONLY:
        compare_runs(pair,ROOT/"coarse_joint_evaluation.json")
        return
    data=source(BASE.dataset)
    parent=pair[0][1].parent
    with (RUNS/parent).open("rb") as file:
        fingerprint=hashlib.file_digest(file,"sha256").hexdigest()
    report=dict(jacobian=verify_jacobian(),parent=verify_parent(*data,pair),parent_checkpoint=parent,
                parent_sha256=fingerprint)
    (ROOT/"coarse_joint_exactness.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print(report,flush=True)
    if not VERIFY_ONLY:
        for _,run in pair:
            train(run,data,device=DEVICE)


if __name__=="__main__":
    main()
