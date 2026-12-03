import json
from contextlib import contextmanager
from pathlib import Path

import torch

from research.generative_flow.cifar_coarse_content import shuffle_modes
from research.generative_flow.cifar_latent_bands import decode_coefficients
from research.generative_flow.coarse_covariance_checkpoint import sha256
from research.generative_flow.data import id_digest,partitions,source
from research.generative_flow.paired import describe
from research.generative_flow.pyramid_context import likelihood,position_routes
from research.generative_flow.samples import random_latents
from research.generative_flow.train import RUNS,noise_like,restore_model


ROOT=Path(__file__).resolve().parent
STEP=2500
CHECKPOINTS=tuple(RUNS/f"cifar_gram_d12_s612_logit_dct{suffix}"/f"{STEP:06d}.pt" for suffix in ("","_coarse_frequency_reblock"))
FIT_COUNT=512
VALIDATION_START=1024
COUNT=1024
LOW_SIDE=8
PIXEL_SEED=486192
LATENT_SEEDS=(942303,904729)
DEVICE="cuda"


def low_from_pixels(model,pixels):
    logit=model.pixel_chart(pixels)[0]
    return (model.dct@logit@model.dct.mT)[...,:LOW_SIDE,:LOW_SIDE].double()


def sign_covariance(coefficients,median,mask):
    signs=(coefficients>median).double().mul(2).sub(1).flatten(1)
    centered=signs-signs.mean(0)
    covariance=centered.mT@centered/(len(centered)-1)
    return covariance[mask]


def compare(reference,generated):
    a,b=reference
    c,d=generated
    target=(a*b).mean()
    shared=((a*d).mean()+(b*c).mean())/2
    gap=((a-c)*(b-d)).mean()
    return dict(shared_covariance_ratio=float(shared/target),squared_covariance_gap_ratio=float(gap/target))


def compare_by_group(reference,generated,same_group):
    results=compare(reference,generated)
    for label,mask in (("within_2x2",same_group),("between_2x2",~same_group)):
        real=tuple(values[mask] for values in reference)
        draws=tuple(values[mask] for values in generated)
        results[label]=compare(real,draws)
    return results


@contextmanager
def without_token_transport(blocks):
    operators=[block.transport for block in blocks]
    original=[operator.strength.detach().clone() for operator in operators]
    try:
        with torch.no_grad():
            for operator in operators:
                operator.strength.fill_(0 if operator.signed_strength else -torch.inf)
        yield
    finally:
        with torch.no_grad():
            for operator,value in zip(operators,original,strict=True):
                operator.strength.copy_(value)


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    raw,digest=source("cifar")
    split=partitions("cifar")
    fit_ids=split["train"][:FIT_COUNT]
    ids=split["validation"][VALIDATION_START:VALIDATION_START+COUNT]
    jitter=torch.Generator().manual_seed(PIXEL_SEED)
    fit=noise_like(raw[fit_ids],jitter,DEVICE)
    held=noise_like(raw[ids],jitter,DEVICE)
    reference_model,_=restore_model(CHECKPOINTS[0],DEVICE)
    median=low_from_pixels(reference_model,fit).median(dim=0).values
    low=low_from_pixels(reference_model,held)
    del raw,fit,reference_model
    held=held[:COUNT//2]
    labels=torch.arange(LOW_SIDE**2,device=low.device).repeat(low.size(1))
    mask=(labels[:,None]!=labels[None,:])&(labels[:,None]>0)&(labels[None,:]>0)
    grid=torch.arange(LOW_SIDE,device=low.device)//2
    groups=(grid[:,None]*(LOW_SIDE//2)+grid[None,:]).flatten().repeat(low.size(1))
    same_group=(groups[:,None]==groups[None,:])[mask]
    held_halves=low.chunk(2)
    reference=tuple(sign_covariance(values,median,mask) for values in held_halves)
    shuffled=tuple(sign_covariance(shuffle_modes(values),median,mask) for values in held_halves)
    results={}
    for path in CHECKPOINTS:
        model,saved=restore_model(path,DEVICE)
        if (saved["source_sha256"]!=digest or saved["step"]!=STEP or model.config.dataset!="cifar" or
                model.config.preprocessing!="logit_dct" or model.config.arm!="gram"):
            raise ValueError(f"{path} does not match the global CIFAR Gram protocol.")
        if model.config.pyramid or model.config.spatial_tokens:
            raise ValueError(f"{path} does not use a single global DCT.")
        latent=tuple(random_latents(len(ids)//2,model,seed) for seed in LATENT_SEEDS)
        native=tuple(sign_covariance(decode_coefficients(model,z)[...,:LOW_SIDE,:LOW_SIDE],median,mask) for z in latent)
        fitted_bpd=likelihood(model,held)
        with position_routes(model.blocks):
            position=tuple(sign_covariance(decode_coefficients(model,z)[...,:LOW_SIDE,:LOW_SIDE],median,mask) for z in latent)
            position_delta=describe(likelihood(model,held)-fitted_bpd)
        with without_token_transport(model.blocks):
            no_transport=tuple(sign_covariance(decode_coefficients(model,z)[...,:LOW_SIDE,:LOW_SIDE],median,mask) for z in latent)
            no_transport_delta=describe(likelihood(model,held)-fitted_bpd)
        name="reblocked_gram" if model.config.coarse_frequency_reblock else model.config.arm
        results[name]=dict(checkpoint_sha256=sha256(path),native=compare_by_group(reference,native,same_group),
                           position_only=compare_by_group(reference,position,same_group),
                           no_token_transport=compare_by_group(reference,no_transport,same_group),
                           position_only_delta_bpd=position_delta,no_token_transport_delta_bpd=no_transport_delta)
        print(name,results[name],flush=True)
    report=dict(step=STEP,source_sha256=digest,validation_ids_sha256=id_digest(ids),median_fit_ids_sha256=id_digest(fit_ids),
                validation_start=VALIDATION_START,count=len(ids),likelihood_count=len(held),pixel_seed=PIXEL_SEED,
                latent_seeds=LATENT_SEEDS,low_side=LOW_SIDE,
                reference_squared_covariance=float((reference[0]*reference[1]).mean()),
                shuffled_held=compare_by_group(reference,shuffled,same_group),runs=results)
    (ROOT/f"cifar_frequency_dependence_{STEP}.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
