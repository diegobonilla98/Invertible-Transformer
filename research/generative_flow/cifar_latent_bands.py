import json
from pathlib import Path

import torch

from research.generative_flow.coarse_covariance_checkpoint import sha256
from research.generative_flow.paired import describe
from research.generative_flow.samples import random_latents
from research.generative_flow.train import RUNS,restore_model


ROOT=Path(__file__).resolve().parent
STEP=12500
CHECKPOINTS=tuple(RUNS/f"cifar_{arm}_d12_s612_logit_dct"/f"{STEP:06d}.pt" for arm in ("gram","directional","coupling"))
COUNT=256
LOW_SIDE=8
SEEDS=(942303,904729)
DEVICE="cuda"


def decode_coefficients(model,latent):
    states=torch.cat([model.transform(chunk,inverse=True)[0] for chunk in latent.split(16)])
    return model.unpack_patches(model.reblock_frequency_tokens(states*model.std+model.mean)).double()


def band_changes(change):
    energy=change.square()
    dc=energy[...,0,0].sum(1)
    low=energy[...,:LOW_SIDE,:LOW_SIDE].sum((1,2,3))
    high=energy.sum((1,2,3))-low
    return {"dc":dc,"low_without_dc":low-dc,"high":high}


def ratio(numerator,denominator):
    estimate=numerator.mean()/denominator.mean()
    influence=(numerator-estimate*denominator)/denominator.mean()
    return dict(mean=float(estimate),standard_error=describe(influence)["standard_error"])


@torch.no_grad()
def interventions(model):
    base,other=(random_latents(COUNT,model,seed) for seed in SEEDS)
    fixed=decode_coefficients(model,base)
    total=band_changes(decode_coefficients(model,other)-fixed)
    rows={}
    for token in range(base.size(1)):
        redraw=base.clone()
        redraw[:,token]=other[:,token]
        change=band_changes(decode_coefficients(model,redraw)-fixed)
        rows[str(token)]={name:ratio(values,total[name]) for name,values in change.items()}
    restore_zero=other.clone()
    restore_zero[:,0]=base[:,0]
    without_zero=band_changes(decode_coefficients(model,restore_zero)-fixed)
    return dict(token_redraw=rows,redraw_except_token_zero={name:ratio(values,total[name])
                for name,values in without_zero.items()},
                all_redraw_mean_squared_energy={name:float(values.mean()) for name,values in total.items()})


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    runs={}
    for path in CHECKPOINTS:
        model,saved=restore_model(path,DEVICE)
        config=model.config
        if config.dataset!="cifar" or config.preprocessing!="logit_dct" or config.pyramid or config.spatial_tokens:
            raise ValueError(f"{path} must use a single global logit-DCT.")
        if saved["step"]!=STEP:
            raise ValueError(f"{path} does not contain step {STEP}.")
        name=f"{config.arm}_reblocked" if config.coarse_frequency_reblock else config.arm
        runs[name]=dict(checkpoint_sha256=sha256(path),source_sha256=saved["source_sha256"])|interventions(model)
        print(name,runs[name]["token_redraw"]["0"],runs[name]["redraw_except_token_zero"],flush=True)
    record=dict(step=STEP,count=COUNT,seeds=SEEDS,low_frequency_side=LOW_SIDE,runs=runs)
    (ROOT/f"cifar_latent_bands_{STEP}.json").write_text(json.dumps(record,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
