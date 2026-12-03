import json
from dataclasses import replace
from pathlib import Path

import torch

from research.generative_flow.coarse_band_attention_trial import plans as attention_plans
from research.generative_flow.coarse_covariance_checkpoint import sha256
from research.generative_flow.data import partitions,source
from research.generative_flow.model import ImageGenerator,bits_per_dimension,parameter_count
from research.generative_flow.pyramid import CoarseBandAttention
from research.generative_flow.pyramid_evaluate import compare_runs
from research.generative_flow.samples import random_latents
from research.generative_flow.train import RUNS,Run,load_fork,noise_like,restore_model,train


ROOT=Path(__file__).resolve().parent
PARENT_STEP=3000
UPDATES=4000
MILESTONES=(100,500,1500,3000,4000)
LEARNING_RATE=.00085
DEVICE="cuda"
VERIFY_ONLY=False
EVALUATE_ONLY=False


def plans():
    base=dict(attention_plans())["content"]
    parent=f"{base.name}/{PARENT_STEP:06d}.pt"
    return tuple((mode,Run(replace(base.model,coarse_band_orientation=mode),UPDATES,base.batch,MILESTONES,
                           learning_rate=LEARNING_RATE,parent=parent,jitter_calibration=base.jitter_calibration))
                 for mode in ("content","position"))


@torch.no_grad()
def verify_jacobian(config):
    torch.manual_seed(397189)
    stage=CoarseBandAttention(2,3,3,ImageGenerator(config).coarse_band_block).double()
    for block in stage.blocks:
        block.transport.strength.copy_(torch.tensor([-.9,.2,1.3],dtype=torch.float64))
        block.orientation_gain.copy_(torch.tensor([.6,-.8,1.1],dtype=torch.float64))
        block.location.weight.normal_(std=.07)
        block.motion.uniform_(-.5,.5)
    tester=stage.blocks[0]
    payload=torch.randn(1,2,6,dtype=torch.float64)
    position=stage.position[None]
    context=torch.cat((torch.randn(1,2,2,dtype=torch.float64),position),-1)
    moved=tester.oriented_payload(context,position,payload,False)
    restored=tester.oriented_payload(context,position,moved,True)
    initial_energy=payload.unflatten(-1,(3,2)).square().sum((1,3))
    moved_energy=moved.unflatten(-1,(3,2)).square().sum((1,3))
    norm_error=(initial_energy-moved_energy).abs().max()
    orientation_cycle=(payload-restored).abs().max()
    shape=(1,2,2,4)
    x=torch.randn(shape,dtype=torch.float64)
    z,ld=stage(x)
    closed,ild=stage(z,True)
    u=torch.randn_like(z)
    reversed_image,rld=stage(u,True)
    returned,cld=stage(reversed_image)
    jacobian=torch.autograd.functional.jacobian(lambda v:stage(v.reshape(shape))[0].flatten(),x.flatten(),vectorize=True)
    _,exact=torch.linalg.slogdet(jacobian)
    residual=torch.stack(((x-closed).abs().max(),(u-returned).abs().max(),(ld+ild).abs().max(),
                          (rld+cld).abs().max(),(ld-exact).abs().max(),norm_error,orientation_cycle))
    torch.testing.assert_close(residual,torch.zeros_like(residual),rtol=0,atol=2e-10)
    names=("data_cycle","prior_cycle","data_logdet_cycle","prior_logdet_cycle","ambient_logdet","orientation_norm_error","orientation_cycle")
    return dict(zip(names,residual.tolist(),strict=True))


def verify_parent(images,digest,pair):
    path=RUNS/pair[0][1].parent
    parent,_=restore_model(path,"cpu")
    ids=partitions(parent.config.dataset)["validation"][:8]
    held=noise_like(images[ids],torch.Generator().manual_seed(486191),"cpu")
    with torch.no_grad():
        parent_z,parent_ld=parent.encode(held)
    report={}
    for mode,run in pair:
        model=ImageGenerator(run.model)
        load_fork(model,path,digest,True)
        z,ld=model.encode(held)
        torch.testing.assert_close(z,parent_z,rtol=0,atol=0)
        torch.testing.assert_close(ld,parent_ld,rtol=0,atol=0)
        gains=tuple(block.orientation_gain for block in model.coarse_band_attention.blocks)
        gradients=torch.autograd.grad(bits_per_dimension(z,ld).mean(),gains)
        gradient_rms=float(torch.cat([value.flatten() for value in gradients]).square().mean().sqrt())
        assert 0<gradient_rms<float("inf")
        with torch.no_grad():
            model=model.double()
            for block in model.coarse_band_attention.blocks:
                gains=torch.linspace(-.75,.65,steps=block.transport.heads,dtype=torch.float64)
                block.orientation_gain.copy_(gains)
            gaussian=random_latents(16,model,55873)
            x,ild=model.transform(gaussian,inverse=True)
            returned,rld=model.transform(x)
            torch.testing.assert_close(returned,gaussian,rtol=0,atol=2e-8)
            torch.testing.assert_close(ild+rld,torch.zeros_like(rld),rtol=0,atol=2e-8)
        report[mode]=dict(parameters=parameter_count(model),orientation_gradient_rms=gradient_rms,
                          parent_z_max=float((z-parent_z).detach().abs().max()),
                          parent_logdet_max=float((ld-parent_ld).detach().abs().max()),
                          prelogit_cycle_max=float((returned-gaussian).abs().max()),
                          prelogit_logdet_cycle_max=float((ild+rld).abs().max()))
    assert report["content"]["parameters"]==report["position"]["parameters"]
    return report


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    pair=plans()
    if EVALUATE_ONLY:
        compare_runs(pair,ROOT/"mnist_coarse_band_orientation_evaluation.json")
        return
    data=source("mnist")
    parent=pair[0][1].parent
    report=dict(jacobian={mode:verify_jacobian(run.model) for mode,run in pair},parent=verify_parent(*data,pair),
                parent_checkpoint=parent,parent_sha256=sha256(RUNS/parent))
    (ROOT/f"mnist_coarse_band_orientation_exactness_{PARENT_STEP}.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(report,flush=True)
    if not VERIFY_ONLY:
        for _,run in pair:
            train(run,data,device=DEVICE)


if __name__=="__main__":
    main()
