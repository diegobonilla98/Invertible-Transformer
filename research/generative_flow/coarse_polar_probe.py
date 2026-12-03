import hashlib
import json
from pathlib import Path

import torch
from torch.nn.functional import avg_pool2d

from research.generative_flow.coarse_covariance_probe import FIT_COUNT,FIT_NOISE_SEED,REGULARIZATION,color_top,fit_for_model
from research.generative_flow.coherence_probe import neighborhoods
from research.generative_flow.data import partitions,source
from research.generative_flow.pyramid_trial import CIFAR_CONFIG
from research.generative_flow.samples import grid,random_latents
from research.generative_flow.train import RUNS,Run,noise_like,restore_model


ROOT=Path(__file__).resolve().parent
COUNT=512
GAUSSIAN_SEED=942303
HELD_NOISE_SEED=486191
STEP=5000


def latent_polar_controls(native,held):
    native_radius=native.norm(dim=-1,keepdim=True)
    held_radius=held.norm(dim=-1,keepdim=True)
    native_direction=native/native_radius.clamp_min(1e-12)
    held_direction=held/held_radius.clamp_min(1e-12)
    tokens=torch.arange(native.size(1),device=native.device)
    offsets=(torch.arange(len(native),device=native.device)[:,None]+tokens)%len(native)
    shuffled_radius=held_radius[offsets,tokens]
    shuffled_direction=held_direction[offsets,tokens]
    return dict(native=native,
                joint_radii=native_direction*held_radius,
                shuffled_radii=native_direction*shuffled_radius,
                joint_directions=held_direction*native_radius,
                shuffled_directions=shuffled_direction*native_radius,
                both_joint=held)


def rms(a,b):
    return float((a-b).square().mean().sqrt()/256)


def edges(image):
    return image[...,1:]-image[...,:-1]


def measure(images,held,baseline):
    low=avg_pool2d(images,4)
    low_held=avg_pool2d(held,4)
    low_baseline=avg_pool2d(baseline,4)
    borders=torch.arange(1,images.size(-1))%8==0
    held_edges=edges(held)[...,borders]
    stats=dict(spatial=neighborhoods(images,8),
               held_4x4_pooled_rmse=rms(low,low_held),
               held_boundary_edge_rmse=rms(edges(images)[...,borders],held_edges),
               native_4x4_pooled_rmse=rms(low,low_baseline))
    return stats


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    config=CIFAR_CONFIG
    path=RUNS/Run(config,0,24,(),jitter_calibration=True).name/f"{STEP:06d}.pt"
    model,saved=restore_model(path,"cpu")
    raw,digest=source(config.dataset)
    if saved["source_sha256"]!=digest:
        raise ValueError(f"Source mismatch for {path}.")
    center,_,lower=fit_for_model(model,raw)
    ids=partitions(config.dataset)["validation"][:COUNT]
    held=noise_like(raw[ids],torch.Generator().manual_seed(HELD_NOISE_SEED),"cpu")
    encoded=torch.cat([model.encode(chunk)[0] for chunk in held.split(16)]).flatten(1).double()
    count=len(center)
    whitened=torch.linalg.solve_triangular(lower,(encoded[:,-count:]-center).mT,upper=False).mT
    prior=random_latents(COUNT,model,GAUSSIAN_SEED)
    flat=prior.flatten(1).double()
    coarse=model.pyramid.coarse
    shape=(coarse.tokens,coarse.width)
    controls=latent_polar_controls(flat[:,-count:].unflatten(-1,shape),whitened.unflatten(-1,shape))
    folder=path.parent/"samples"/"coarse_polar_diagnostic"
    folder.mkdir(parents=True,exist_ok=True)
    results={}
    native=None
    for name,top in controls.items():
        z=torch.cat((flat[:,:-count],top.flatten(1)),-1).reshape_as(prior)
        colored=color_top(z,center,lower).to(prior)
        generated=torch.cat([model.decode(chunk)[0] for chunk in colored.split(16)])
        if native is None:
            native=generated
        results[name]=measure(generated,held,native)
        grid(generated[:64],folder/f"{name}.png")
        print(name,results[name],flush=True)
    with path.open("rb") as file:
        fingerprint=hashlib.file_digest(file,"sha256").hexdigest()
    report=dict(configuration=dict(affine_fit_count=FIT_COUNT,affine_dequantization_seed=FIT_NOISE_SEED,
                affine_regularization=REGULARIZATION,validation_count=COUNT,held_dequantization_seed=HELD_NOISE_SEED,
                gaussian_seed=GAUSSIAN_SEED,source_sha256=digest,checkpoint_sha256=fingerprint),results=results)
    partial=ROOT/"coarse_polar_probe.pending"
    partial.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    partial.replace(ROOT/"coarse_polar_probe.json")


if __name__=="__main__":
    main()
