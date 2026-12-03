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
UPDATES=4000
MILESTONES=(100,500,1500,3000,4000)
PARENT_STEP=5000
LEARNING_RATE=.00085
DEVICE="cuda"
VERIFY_ONLY=False
EVALUATE_ONLY=False


def plans():
    folder=Run(CIFAR_CONFIG,0,24,(),jitter_calibration=True).name
    parent=f"{folder}/{PARENT_STEP:06d}.pt"
    return tuple((mode,Run(replace(CIFAR_CONFIG,coarse_directional=mode),UPDATES,24,MILESTONES,
                           learning_rate=LEARNING_RATE,parent=parent,jitter_calibration=True))
                 for mode in ("content","position"))


def verify_jacobian():
    torch.manual_seed(9407)
    shape=(1,4,12)
    position=position_grid(2,2).double().unsqueeze(0)
    x=torch.randn(shape,dtype=torch.float64)
    independent=torch.randn_like(x)
    report={}
    for mode in ("content","position"):
        block=AttentionBlock(12,3,3,"gram",radix=4,directional=mode).double()
        with torch.no_grad():
            block.directional_gain.copy_(torch.tensor([-2.,.7,2.],dtype=torch.float64))
        mapped,ld=block(x,position,False)
        decoded,inv=block(mapped,position,True)
        reverse,ild=block(independent,position,True)
        closed,rld=block(reverse,position,False)
        jacobian=torch.autograd.functional.jacobian(lambda v:block(v.reshape(shape),position,False)[0].flatten(),
                                                     x.flatten(),vectorize=True)
        _,det=torch.linalg.slogdet(jacobian)
        errors=torch.stack(((decoded-x).abs().max(),(closed-independent).abs().max(),(ld+inv).abs().max(),
                            (ild+rld).abs().max(),(ld-det).abs().max())).detach()
        torch.testing.assert_close(errors,torch.zeros_like(errors),rtol=0,atol=2e-10)
        report[mode]=dict(zip(("data_cycle","prior_cycle","data_logdet_cycle","prior_logdet_cycle","ambient_logdet"),errors.tolist()))
    return report


def verify_parent(images,digest,pair):
    reference,_=restore_model(RUNS/pair[0][1].parent,"cpu")
    indices=partitions(CIFAR_CONFIG.dataset)["validation"][:8]
    held=noise_like(images[indices],torch.Generator().manual_seed(486191),"cpu")
    with torch.no_grad():
        expected=reference.encode(held)
    report={}
    for name,run in pair:
        model=ImageGenerator(run.model)
        load_fork(model,RUNS/run.parent,digest,True)
        current=model.encode(held)
        for observed,target in zip(current,expected,strict=True):
            torch.testing.assert_close(observed,target,rtol=0,atol=0)
        z,logdet=current
        (.5*z.square().flatten(1).sum(1)-logdet).mean().backward()
        gradients=torch.cat([parameter.grad for key,parameter in model.named_parameters() if key.endswith(".directional_gain")])
        assert torch.isfinite(gradients).all() and (gradients!=0).any()
        report[name]=dict(parameters=parameter_count(model),gain_grad_rms=float(gradients.square().mean().sqrt()))
        report[name]["fp32_shell"]=verify_float32(model,held,z.detach())
    assert report["content"]["parameters"]==report["position"]["parameters"]
    return report


@torch.no_grad()
def verify_float32(model,held,encoded):
    chart,chart_ld=model.preprocess(held)
    prior=torch.randn(encoded.shape,generator=torch.Generator().manual_seed(9410))
    group=[parameter for key,parameter in model.named_parameters() if key.endswith(".directional_gain")]
    result={}
    for label,values in (("mixed",(-.18,.12,.20)),("negative_edge",(-1.8,-1.8,-1.8))):
        target=chart.new_tensor(values)
        for weight in group:
            weight.copy_(target)
        z,ld=model.transform(chart)
        x,inv=model.transform(z,inverse=True)
        reverse,ild=model.transform(prior,inverse=True)
        closed,rld=model.transform(reverse)
        decoded,decode_ld=model.unpreprocess(x)
        errors=dict(held_relative=float((x-chart).norm()/chart.norm()),prior_relative=float((closed-prior).norm()/prior.norm()),
                    held_ld_max=float((ld+inv).abs().max()),prior_ld_max=float((ild+rld).abs().max()),
                    pixel_max=float((decoded-held).abs().max()),pixel_chart_ld_max=float((chart_ld+decode_ld).abs().max()))
        assert all(torch.isfinite(chart.new_tensor(value)) for value in errors.values())
        result[label]=errors
    return result


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    pair=plans()
    if EVALUATE_ONLY:
        compare_runs(pair,ROOT/"coarse_directional_evaluation.json")
        return
    data=source(CIFAR_CONFIG.dataset)
    parent=pair[0][1].parent
    with (RUNS/parent).open("rb") as file:
        fingerprint=hashlib.file_digest(file,"sha256").hexdigest()
    report=dict(jacobian=verify_jacobian(),parent=verify_parent(*data,pair),parent_checkpoint=parent,
                parent_sha256=fingerprint)
    (ROOT/"coarse_directional_exactness.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print(report,flush=True)
    if not VERIFY_ONLY:
        for _,run in pair:
            train(run,data,device=DEVICE)


if __name__=="__main__":
    main()
