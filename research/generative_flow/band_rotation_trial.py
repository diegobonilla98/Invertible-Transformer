import json
from dataclasses import replace
from pathlib import Path

import torch

from research.generative_flow.coarse_covariance_checkpoint import sha256
from research.generative_flow.data import partitions,source
from research.generative_flow.model import ImageGenerator,bits_per_dimension,parameter_count
from research.generative_flow.pyramid import WaveletAttention
from research.generative_flow.pyramid_evaluate import compare_runs
from research.generative_flow.pyramid_trial import CIFAR_CONFIG,CONFIG,block
from research.generative_flow.samples import random_latents
from research.generative_flow.train import RUNS,Run,load_fork,noise_like,restore_model,train


ROOT=Path(__file__).resolve().parent
DATASET="mnist"
PARENT_STEP=5000
UPDATES=4000
MILESTONES=(100,500,1500,3000,4000)
LEARNING_RATE=.001
DEVICE="cuda"
VERIFY_ONLY=False
EVALUATE_ONLY=False


def plans():
    base=replace(CONFIG if DATASET=="mnist" else CIFAR_CONFIG,coarse_affine=True,
                 coarse_affine_bands=2 if DATASET=="mnist" else 1)
    batch=48 if DATASET=="mnist" else 24
    parent_run=Run(base,0,batch,(),jitter_calibration=True)
    parent=f"{parent_run.name}/{PARENT_STEP:06d}.pt"
    return tuple((mode,Run(replace(base,band_rotation=mode),UPDATES,batch,MILESTONES,
                           learning_rate=LEARNING_RATE,parent=parent,jitter_calibration=True))
                 for mode in ("cross","detail"))


@torch.no_grad()
def verify_hierarchy(mode):
    torch.manual_seed(397151)
    model=WaveletAttention(8,1,(2,2),(2,1),(2,2,1),1,block,band_rotation=mode).double()
    for stage in (*model.stages,model.coarse):
        stage.mean.normal_(std=.2)
        stage.std.copy_(torch.rand_like(stage.std)*.4+.8)
        if stage.band_angles is not None:
            stage.band_angles.uniform_(-.8,.8)
    shape=(1,1,8,8)
    x=torch.randn(shape,dtype=torch.float64)
    z,ld=model.encode(x)
    closed,ild=model.decode(z)
    u=torch.randn_like(z)
    reversed_image,rld=model.decode(u)
    returned,cld=model.encode(reversed_image)
    jacobian=torch.autograd.functional.jacobian(lambda v:model.encode(v.reshape(shape))[0].flatten(),
                                                 x.flatten(),vectorize=True)
    _,exact=torch.linalg.slogdet(jacobian)
    residual=torch.stack(((x-closed).abs().max(),(u-returned).abs().max(),(ld+ild).abs().max(),
                          (rld+cld).abs().max(),(ld-exact).abs().max()))
    torch.testing.assert_close(residual,torch.zeros_like(residual),rtol=0,atol=2e-10)
    return dict(zip(("data_cycle","prior_cycle","data_logdet_cycle","prior_logdet_cycle","ambient_logdet"),residual.tolist(),strict=True))


def verify_parent(images,digest,pair):
    path=RUNS/pair[0][1].parent
    parent,_=restore_model(path,"cpu")
    ids=partitions(DATASET)["validation"][:8]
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
        angles=tuple(stage.band_angles for stage in model.pyramid.stages)
        gradient=torch.autograd.grad(bits_per_dimension(z,ld).mean(),angles)
        gradients=[float(value.square().mean().sqrt()) for value in gradient]
        assert all(g>0 and torch.isfinite(value).all() for g,value in zip(gradients,gradient,strict=True))
        with torch.no_grad():
            model=model.double()
            for stage in model.pyramid.stages:
                stage.band_angles.fill_(.47)
            gaussian=random_latents(16,model,55873)
            x,ild=model.transform(gaussian,inverse=True)
            returned,rld=model.transform(x)
            torch.testing.assert_close(returned,gaussian,rtol=0,atol=2e-8)
            torch.testing.assert_close(ild+rld,torch.zeros_like(rld),rtol=0,atol=2e-8)
        report[mode]=dict(parameters=parameter_count(model),rotation_parameters=sum(value.numel() for value in angles),
                          rotation_gradient_rms=gradients,parent_z_max=float((z-parent_z).detach().abs().max()),
                          parent_logdet_max=float((ld-parent_ld).detach().abs().max()),
                          prelogit_cycle_max=float((returned-gaussian).abs().max()),
                          prelogit_logdet_cycle_max=float((ild+rld).abs().max()))
    assert report["cross"]["parameters"]==report["detail"]["parameters"]
    return report


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    pair=plans()
    if EVALUATE_ONLY:
        compare_runs(pair,ROOT/f"{DATASET}_band_rotation_evaluation.json")
        return
    data=source(DATASET)
    parent=pair[0][1].parent
    report=dict(jacobian={mode:verify_hierarchy(mode) for mode,_ in pair},parent=verify_parent(*data,pair),
                parent_checkpoint=parent,parent_sha256=sha256(RUNS/parent))
    (ROOT/f"{DATASET}_band_rotation_exactness.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(report,flush=True)
    if not VERIFY_ONLY:
        for _,run in pair:
            train(run,data,device=DEVICE)


if __name__=="__main__":
    main()
