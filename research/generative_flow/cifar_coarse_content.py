import json
from pathlib import Path

import torch
from torch.nn.functional import normalize

from research.generative_flow.data import id_digest,partitions,source
from research.generative_flow.image_metrics import INCEPTION_SHA256,inception,sha256
from research.generative_flow.paired import describe
from research.generative_flow.samples import grid,random_latents
from research.generative_flow.train import RUNS,noise_like,restore_model


ROOT=Path(__file__).resolve().parent
OUTPUT=RUNS/"cifar_coarse_content"
CHECKPOINT=RUNS/"cifar_gram_d12_s612_logit_dct"/"012500.pt"
COUNT=256
VALIDATION_START=1024
LOW_SIDE=8
LATENT_SEED=942303
HELD_SEED=486192
SHUFFLE_SEED=904729
DEVICE="cuda"


def shuffle_modes(low):
    examples,channels,height,width=low.shape
    ordering=torch.rand(examples,height,width,generator=torch.Generator().manual_seed(SHUFFLE_SEED)).argsort(dim=0)
    return low.gather(0,ordering[:,None].expand(-1,channels,-1,-1).to(low.device))


def extract(net,pixels):
    return torch.cat([net(chunk.to(DEVICE))[0].cpu().double() for chunk in pixels.split(16)])


def compare(reference,observed):
    real=normalize(reference)
    drawn=normalize(observed)
    matched=(real*drawn).sum(-1)
    offset=(real.roll(1,0)*drawn).sum(-1)
    margin=matched-offset
    return dict(matched_cosine=describe(matched),wrong_image_cosine=describe(offset),
                matched_minus_wrong_image=describe(margin)),margin


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    raw,digest=source("cifar")
    ids=partitions("cifar")["validation"][VALIDATION_START:VALIDATION_START+COUNT]
    original=raw[ids]
    model,saved=restore_model(CHECKPOINT,DEVICE)
    if saved["source_sha256"]!=digest or model.config.dataset!="cifar" or model.config.preprocessing!="logit_dct":
        raise ValueError(f"{CHECKPOINT} must be a global logit-DCT CIFAR checkpoint.")
    if model.config.pyramid or model.config.spatial_tokens:
        raise ValueError(f"{CHECKPOINT} does not use a single global DCT.")
    held=noise_like(original,torch.Generator().manual_seed(HELD_SEED),DEVICE)
    real=model.unpack_patches(model.reblock_frequency_tokens(model.preprocess(held)[0]))
    marker=torch.zeros_like(real[:1])
    marker[...,:LOW_SIDE,:LOW_SIDE]=1
    counts=model.reblock_frequency_tokens(model.pack_patches(marker)).sum(-1).squeeze(0).int().tolist()
    latent=random_latents(COUNT,model,LATENT_SEED)
    prior=torch.cat([model.transform(chunk,inverse=True)[0] for chunk in latent.split(16)])
    drawn=model.unpack_patches(model.reblock_frequency_tokens(prior))
    low=real[...,:LOW_SIDE,:LOW_SIDE]
    with_held_low=drawn.clone()
    with_held_low[...,:LOW_SIDE,:LOW_SIDE]=low
    with_held_high=real.clone()
    with_held_high[...,:LOW_SIDE,:LOW_SIDE]=drawn[...,:LOW_SIDE,:LOW_SIDE]
    with_held_dc=drawn.clone()
    with_held_dc[...,:1,:1]=low[...,:1,:1]
    shuffled=drawn.clone()
    shuffled[...,:LOW_SIDE,:LOW_SIDE]=shuffle_modes(low)
    shuffled[...,:1,:1]=low[...,:1,:1]
    net=inception(DEVICE)
    reference=extract(net,original)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    grid(original[:64],OUTPUT/"held.png")
    scores={}
    margins={}
    cases=(("gaussian",drawn),("held_low",with_held_low),("held_high",with_held_high),
           ("held_dc",with_held_dc),("held_dc_shuffled_low",shuffled))
    for label,coefficients in cases:
        state=model.reblock_frequency_tokens(model.pack_patches(coefficients))
        pixels=model.unpreprocess(state)[0].floor().clamp(0,255).cpu().to(torch.uint8)
        grid(pixels[:64],OUTPUT/f"{label}.png")
        scores[label],margins[label]=compare(reference,extract(net,pixels))
    paired={label:describe(margins["held_low"]-margins[label]) for label in margins if label!="held_low"}
    result=dict(step=saved["step"],checkpoint_sha256=sha256(CHECKPOINT),source_sha256=digest,validation_ids_sha256=id_digest(ids),
                validation_start=VALIDATION_START,count=COUNT,low_frequency_side=LOW_SIDE,low_frequency_values=sum(counts),
                low_frequency_by_token=counts,
                latent_seed=LATENT_SEED,held_seed=HELD_SEED,shuffle_seed=SHUFFLE_SEED,inception_sha256=INCEPTION_SHA256,
                pixel_bin="floor",results=scores,held_low_minus=paired)
    (ROOT/"cifar_coarse_content.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(result,flush=True)


if __name__=="__main__":
    main()
