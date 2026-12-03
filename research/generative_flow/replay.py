import json
from pathlib import Path

import torch

from research.generative_flow.samples import random_latents
from research.generative_flow.train import RUNS,restore_model


ROOT=Path(__file__).resolve().parent
DEVICE="cuda"


def accurate(model):
    model=model.double()
    if model.pyramid is None:
        model.dct_inverse.copy_(torch.linalg.inv(model.dct))
        model.frequency_ld.copy_(model.frequency_multiplicity*torch.linalg.slogdet(model.dct).logabsdet)
    if model.config.preprocessing=="copula":
        model.color.copy_(torch.linalg.inv(model.whiten))
        model.copula_ld.copy_(torch.linalg.slogdet(model.whiten).logabsdet)
    return model


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    rows=[]
    for path in sorted(RUNS.glob("*/*[0-9].pt")):
        if path.parent.name=="mnist_gram_d6_s612" or not path.parent.name.startswith(("mnist_","cifar_")):
            continue
        siblings=sorted(path.parent.glob("*[0-9].pt"))
        if path!=siblings[-1]:
            continue
        model,saved=restore_model(path,DEVICE)
        model=accurate(model)
        rng=torch.Generator().manual_seed(93812)
        y=random_latents(16,model,44381)
        image=torch.rand(4,model.channels,model.side,model.side,generator=rng,dtype=torch.float64)
        raw=(image*(255.75-.25)+.25).to(model.mean)
        z,d=model.encode(raw)
        images,reverse=model.decode(z)
        x,inv=model.decode(y)
        ok=((x>0)&(x<256)&torch.isfinite(x)).flatten(1).all(-1)
        latents,corr=model.encode(x[ok]) if ok.any() else (None,None)
        rows.append(dict(run=path.parent.name,step=saved["step"],
                         pixel_roundtrip=float((images-raw).abs().max()),
                         latent_roundtrip=float((latents-y[ok]).abs().max()) if ok.any() else None,
                         gaussian_examples=len(ok),gaussian_roundtrip_inside_domain=int(ok.sum()),
                         input_ld_cycle=float((d+reverse).abs().max()),
                         latent_ld_cycle=float((inv[ok]+corr).abs().max()) if ok.any() else None))
    (ROOT/"fp64_replay.json").write_text(json.dumps(rows,indent=2,allow_nan=False),encoding="utf-8")
    print(rows)


if __name__=="__main__":
    run()
