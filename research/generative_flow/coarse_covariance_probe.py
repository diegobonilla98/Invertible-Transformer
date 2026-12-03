import hashlib
import json
import math
from pathlib import Path

import torch

from research.generative_flow.coherence_probe import neighborhoods
from research.generative_flow.data import partitions,source
from research.generative_flow.energy_evaluate import components
from research.generative_flow.paired import describe
from research.generative_flow.pyramid import affine_coarse_latents
from research.generative_flow.pyramid_trial import CIFAR_CONFIG,CONFIG
from research.generative_flow.samples import grid,random_latents
from research.generative_flow.train import RUNS,Run,noise_like,restore_model


ROOT=Path(__file__).resolve().parent
CASES=(CONFIG,CIFAR_CONFIG)
STEP=5000
FIT_COUNT=4096
VALIDATION_COUNT=1024
GAUSSIAN_COUNT=512
GAUSSIAN_SEED=942303
FIT_NOISE_SEED=963330
HELD_NOISE_SEED=486191
BATCH=24
REGULARIZATION=1e-4


def encoded_tail(model,raw,indices,seed,size):
    generator=torch.Generator().manual_seed(seed)
    return torch.cat([model.encode(noise_like(raw[rows],generator,"cpu"))[0].flatten(1)[:,-size:].double()
                      for rows in indices.split(BATCH)])


def encoded_top(model,raw,indices,seed):
    return encoded_tail(model,raw,indices,seed,model.pyramid.latent_sizes[-1])


def grouped_factors(fit,locations):
    mean=fit.mean(0)
    center=fit-mean
    covariance=center.mT@center/(len(fit)-1)
    scale=covariance.diagonal().mean()*REGULARIZATION
    stable=covariance+scale*torch.eye(len(mean),dtype=covariance.dtype)
    local=stable*(locations[:,None]==locations[None,:])
    return mean,torch.linalg.cholesky(local),torch.linalg.cholesky(stable)


def factors(fit,tokens,width):
    return grouped_factors(fit,torch.arange(tokens).repeat_interleave(width))


def affine_delta_bpd(held,center,lower,dimensions):
    white=torch.linalg.solve_triangular(lower,(held-center).mT,upper=False).mT
    correction=(.5*(white.square()-held.square()).sum(-1)+lower.diagonal().log().sum())/(dimensions*math.log(2))
    return correction,white


def color_top(gaussian,center,lower):
    return affine_coarse_latents(gaussian,center,lower,inverse=True)[0]


def fit_for_model(model,raw):
    indices=partitions(model.config.dataset)["train"][:FIT_COUNT]
    train_z=encoded_top(model,raw,indices,FIT_NOISE_SEED)
    coarse=model.pyramid.coarse
    return factors(train_z,coarse.tokens,coarse.width)


def fit_for_bands(model,raw,bands):
    indices=partitions(model.config.dataset)["train"][:FIT_COUNT]
    sizes=model.pyramid.latent_sizes[-bands:]
    locations=torch.arange(bands).repeat_interleave(torch.tensor(sizes))
    return grouped_factors(encoded_tail(model,raw,indices,FIT_NOISE_SEED,sum(sizes)),locations)


def residuals(z,tokens,width):
    values=z.unflatten(-1,(tokens,width))
    angle=torch.nn.functional.normalize(values,dim=-1).flatten(1)
    correlation=torch.corrcoef(angle.mT)
    group=torch.arange(tokens).repeat_interleave(width)
    between=correlation[group[:,None]!=group[None,:]]
    energy=values.square().sum(-1)
    energy_correlation=torch.corrcoef(energy.mT)
    off_diagonal=~torch.eye(tokens,dtype=torch.bool)
    return dict(angle_coordinate_cross_token_correlation_rms=float(between.square().mean().sqrt()),
                token_energy_cross_token_correlation_rms=float(energy_correlation[off_diagonal].square().mean().sqrt()),
                mean_norm=float(z.square().sum(-1).sqrt().mean()))


def report_arm(model,gaussian,held,center,lower,folder,name):
    size=held.size(-1)
    top=gaussian.flatten(1)[:,-size:].double()
    generated=torch.cat([model.decode(chunk)[0] for chunk in color_top(gaussian,center,lower).split(16)])
    correction,hold_white=affine_delta_bpd(held,center,lower,gaussian[0].numel())
    returned=torch.linalg.solve_triangular(lower,((top@lower.mT+center)-center).mT,upper=False).mT
    assert torch.allclose(returned,top,atol=2e-10,rtol=0)
    stage=model.pyramid.coarse
    record=dict(delta_bpd=describe(correction),held_residual=residuals(hold_white[:len(top)],stage.tokens,stage.width),
                prior_residual=residuals(top,stage.tokens,stage.width),
                spatial=neighborhoods(generated,4 if model.config.dataset=="mnist" else 8))
    if model.config.dataset=="mnist":
        record["foreground"]=components(generated.floor().clamp(0,255))
    grid(generated[:64],folder/f"{name}.png")
    return record


@torch.no_grad()
def measure(config):
    folder=RUNS/Run(config,0,24,(),jitter_calibration=True).name
    checkpoint=folder/f"{STEP:06d}.pt"
    model,saved=restore_model(checkpoint,"cpu")
    raw,digest=source(config.dataset)
    if saved["source_sha256"]!=digest:
        raise ValueError(f"Source mismatch for {checkpoint}.")
    indices=partitions(config.dataset)
    held=encoded_top(model,raw,indices["validation"][:VALIDATION_COUNT],HELD_NOISE_SEED)
    prior=random_latents(GAUSSIAN_COUNT,model,GAUSSIAN_SEED)
    mean,local,full=fit_for_model(model,raw)
    output=folder/"samples"/"coarse_covariance_diagnostic"
    output.mkdir(parents=True,exist_ok=True)
    identity=torch.eye(held.size(-1),dtype=held.dtype)
    settings=(("native",torch.zeros_like(mean),identity),("token_marginals",mean,local),("joint_covariance",mean,full))
    results={name:report_arm(model,prior,held,center,lower,output,name) for name,center,lower in settings}
    with checkpoint.open("rb") as file:
        fingerprint=hashlib.file_digest(file,"sha256").hexdigest()
    return dict(checkpoint=checkpoint.relative_to(RUNS).as_posix(),sha256=fingerprint,source_sha256=digest,results=results)


def main():
    torch.set_num_threads(2)
    spec=dict(fit_count=FIT_COUNT,validation_count=VALIDATION_COUNT,gaussian_count=GAUSSIAN_COUNT,gaussian_seed=GAUSSIAN_SEED,
              fit_dequantization_seed=FIT_NOISE_SEED,held_dequantization_seed=HELD_NOISE_SEED,regularization=REGULARIZATION,
              covariance_diagnostic_count=GAUSSIAN_COUNT,fit_partition="training only",evaluation_partition="validation only",
              torch_version=str(torch.__version__))
    report=dict(spec=spec,models={})
    for config in CASES:
        record=measure(config)
        report["models"][config.dataset]=record
        print(config.dataset,{name:(row["delta_bpd"]["mean"],row["spatial"]["seam_rmse"])
                             for name,row in record["results"].items()},flush=True)
    partial=ROOT/"coarse_covariance_probe.pending"
    partial.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    partial.replace(ROOT/"coarse_covariance_probe.json")


if __name__=="__main__":
    main()
