import json
from dataclasses import replace
from pathlib import Path

import torch

from research.generative_flow.data import source
from research.generative_flow.model import AttentionBlock,ImageGenerator,ModelConfig,parameter_count
from research.generative_flow.pyramid import WaveletAttention
from research.generative_flow.replay import accurate
from research.generative_flow.samples import random_latents
from research.generative_flow.train import Run,train


ROOT=Path(__file__).resolve().parent
CONFIG=ModelConfig("mnist","gram",18,612,preprocessing="logit",pyramid=True)
CIFAR_CONFIG=replace(CONFIG,dataset="cifar")
UPDATES=5000
MILESTONES=(100,500,1500,3000,5000)
DEVICE="cuda"
VERIFY_ONLY=False


def block(width,address,heads,tokens):
    return AttentionBlock(width,address,heads,"gram",radix=tokens)


def verify():
    torch.manual_seed(653)
    model=WaveletAttention(8,3,(2,2),(2,1),(1,1,1),3,block).double()
    for stage in (*model.stages,model.coarse):
        stage.mean.normal_(std=.2)
        stage.std.copy_(torch.rand_like(stage.std)*.4+.8)
    shape=(1,3,8,8)
    x=torch.randn(shape,dtype=torch.float64)
    z,d=model.encode(x)
    u=torch.randn_like(z)
    y,reverse=model.decode(z)
    sample,i=model.decode(u)
    returned,j=model.encode(sample)
    jacobian=torch.autograd.functional.jacobian(lambda v:model.encode(v.reshape(shape))[0].flatten(),x.flatten(),vectorize=True)
    _,exact=torch.linalg.slogdet(jacobian)
    errors=torch.stack(((x-y).abs().max(),(u-returned).abs().max(),(d+reverse).abs().max(),
                        (i+j).abs().max(),(d-exact).abs().max())).detach()
    torch.testing.assert_close(errors,torch.zeros_like(errors),rtol=0,atol=2e-10)
    report=dict(zip(("data_cycle","prior_cycle","data_logdet_cycle","prior_logdet_cycle","ambient_logdet"),errors.tolist()))
    with torch.no_grad():
        for dataset in ("mnist","cifar"):
            candidate=accurate(ImageGenerator(replace(CONFIG,dataset=dataset)))
            gaussian=random_latents(4,candidate,333)
            image,ild=candidate.decode(gaussian)
            returned,d=candidate.encode(image)
            error=float((gaussian-returned).abs().max())
            determinant_error=float((ild+d).abs().max())
            assert error<1e-10 and determinant_error<1e-9
            report[dataset]=dict(parameters=parameter_count(candidate),pixel_shape=list(image.shape),
                                 gaussian_cycle=error,logdet_cycle=determinant_error,
                                 latent_sizes=candidate.pyramid.latent_sizes)
    (ROOT/"pyramid_exactness.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print(report,flush=True)


def matched_control(config):
    target=parameter_count(ImageGenerator(config))
    control=replace(config,pyramid=False,preprocessing="logit_dct")
    depth=min(range(2,13),key=lambda d:abs(parameter_count(ImageGenerator(replace(control,depth=d)))-target))
    return replace(control,depth=depth)


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    verify()
    if VERIFY_ONLY:
        return
    images=source(CONFIG.dataset)
    batch=48 if CONFIG.dataset=="mnist" else 24
    for config in (CONFIG,matched_control(CONFIG)):
        train(Run(config,UPDATES,batch,MILESTONES,jitter_calibration=True),images,device=DEVICE)


if __name__=="__main__":
    main()
