import json
from dataclasses import replace
from pathlib import Path

import torch

from research.generative_flow.coarse_covariance_checkpoint import sha256
from research.generative_flow.data import partitions,source
from research.generative_flow.model import ImageGenerator,bits_per_dimension,parameter_count
from research.generative_flow.pyramid import CoarseBandAttention
from research.generative_flow.pyramid_evaluate import compare_runs
from research.generative_flow.pyramid_trial import CONFIG
from research.generative_flow.samples import random_latents
from research.generative_flow.train import RUNS,Run,load_fork,noise_like,restore_model,train


ROOT=Path(__file__).resolve().parent
BASE=replace(CONFIG,coarse_affine=True,coarse_affine_bands=2)
DEPTH=12
PARENT_STEP=5000
UPDATES=6000
MILESTONES=(100,500,1500,3000,6000)
LEARNING_RATE=.001
DEVICE="cuda"
VERIFY_ONLY=False
EVALUATE_ONLY=False


def plans():
    parent_run=Run(BASE,0,48,(),jitter_calibration=True)
    parent=f"{parent_run.name}/{PARENT_STEP:06d}.pt"
    return tuple((mode,Run(replace(BASE,coarse_band_attention=mode,coarse_band_attention_depth=DEPTH),UPDATES,48,MILESTONES,
                           learning_rate=LEARNING_RATE,parent=parent,jitter_calibration=True))
                 for mode in ("content","position"))


@torch.no_grad()
def verify_jacobian(mode):
    torch.manual_seed(397189)
    factory=ImageGenerator(BASE).coarse_band_block
    stage=CoarseBandAttention(2,3,3,factory).double()
    for block in stage.blocks:
        block.transport.strength.copy_(torch.tensor([-.9,.2,1.3],dtype=torch.float64))
        block.location.weight.normal_(std=.07)
        block.motion.uniform_(-.5,.5)
    shape=(1,2,2,4)
    x=torch.randn(shape,dtype=torch.float64)
    static=mode=="position"
    z,ld=stage(x,static=static)
    closed,ild=stage(z,True,static=static)
    u=torch.randn_like(z)
    reversed_image,rld=stage(u,True,static=static)
    returned,cld=stage(reversed_image,static=static)
    jacobian=torch.autograd.functional.jacobian(lambda v:stage(v.reshape(shape),static=static)[0].flatten(),
                                                 x.flatten(),vectorize=True)
    _,exact=torch.linalg.slogdet(jacobian)
    residual=torch.stack(((x-closed).abs().max(),(u-returned).abs().max(),(ld+ild).abs().max(),
                          (rld+cld).abs().max(),(ld-exact).abs().max()))
    torch.testing.assert_close(residual,torch.zeros_like(residual),rtol=0,atol=2e-10)
    return dict(zip(("data_cycle","prior_cycle","data_logdet_cycle","prior_logdet_cycle","ambient_logdet"),residual.tolist(),strict=True))


def gradient_rms(model,held,field):
    z,ld=model.encode(held)
    parameters=tuple(value for name,value in model.coarse_band_attention.named_parameters() if field in name)
    gradients=torch.autograd.grad(bits_per_dimension(z,ld).mean(),parameters)
    return float(torch.cat([grad.flatten() for grad in gradients]).square().mean().sqrt())


def verify_parent(images,digest,pair):
    path=RUNS/pair[0][1].parent
    parent,_=restore_model(path,"cpu")
    ids=partitions(BASE.dataset)["validation"][:8]
    held=noise_like(images[ids],torch.Generator().manual_seed(486191),"cpu")
    with torch.no_grad():
        parent_z,parent_ld=parent.encode(held)
    report={}
    for mode,run in pair:
        torch.manual_seed(run.model.seed)
        model=ImageGenerator(run.model)
        load_fork(model,path,digest,True)
        with torch.no_grad():
            z,ld=model.encode(held)
            torch.testing.assert_close(z,parent_z,rtol=0,atol=8e-6)
            torch.testing.assert_close(ld,parent_ld,rtol=0,atol=4e-4)
        strength_rms=gradient_rms(model,held,"transport.strength")
        with torch.no_grad():
            for block in model.coarse_band_attention.blocks:
                block.transport.strength.fill_(.035)
        query_key_rms=gradient_rms(model,held,"transport.query_key")
        assert strength_rms>0 and query_key_rms>0
        with torch.no_grad():
            model=model.double()
            for block in model.coarse_band_attention.blocks:
                values=torch.linspace(-.9,.8,steps=block.transport.heads,dtype=torch.float64)
                block.transport.strength.copy_(values)
            gaussian=random_latents(16,model,55873)
            x,ild=model.transform(gaussian,inverse=True)
            returned,rld=model.transform(x)
            torch.testing.assert_close(returned,gaussian,rtol=0,atol=2e-8)
            torch.testing.assert_close(ild+rld,torch.zeros_like(rld),rtol=0,atol=2e-8)
        report[mode]=dict(parameters=parameter_count(model),stack_parameters=parameter_count(model.coarse_band_attention),
                          strength_gradient_rms=strength_rms,query_key_gradient_rms_at_0035=query_key_rms,
                          parent_z_max=float((z-parent_z).abs().max()),parent_logdet_max=float((ld-parent_ld).abs().max()),
                          prelogit_cycle_max=float((returned-gaussian).abs().max()),
                          prelogit_logdet_cycle_max=float((ild+rld).abs().max()))
    assert report["content"]["parameters"]==report["position"]["parameters"]
    return report


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    pair=plans()
    if EVALUATE_ONLY:
        compare_runs(pair,ROOT/"mnist_coarse_band_attention_evaluation.json")
        return
    data=source(BASE.dataset)
    parent=pair[0][1].parent
    report=dict(jacobian={mode:verify_jacobian(mode) for mode,_ in pair},parent=verify_parent(*data,pair),
                parent_checkpoint=parent,parent_sha256=sha256(RUNS/parent))
    (ROOT/"mnist_coarse_band_attention_exactness.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(report,flush=True)
    if not VERIFY_ONLY:
        for _,run in pair:
            train(run,data,device=DEVICE)


if __name__=="__main__":
    main()
