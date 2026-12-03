import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

import torch

from research.generative_flow.band_fusion_trial import plans
from research.generative_flow.coarse_stack_probe import donor_jacobian
from research.generative_flow.data import partitions,source
from research.generative_flow.model import bits_per_dimension
from research.generative_flow.paired import describe
from research.generative_flow.pyramid_context import joint_learning,likelihood,position_factors,samples
from research.generative_flow.samples import random_latents
from research.generative_flow.train import RUNS,noise_like,restore_model


ROOT=Path(__file__).resolve().parent
STEPS=(500,1500,3000,4000)
COUNT=512
GAUSSIAN_COUNT=256
GAUSSIAN_SEED=942303
HELD_SEED=486191
DONOR_COUNT=12
GRADIENT_COUNT=64
DIFFERENCE_STEP=1e-5


@contextmanager
def without_local_affine(blocks):
    modules=[module for block in blocks for module in (block.location,block.fusion_scale)]
    handles=[module.register_forward_hook(lambda _,args,out:torch.zeros_like(out)) for module in modules]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def band_energy(model,z):
    bands=z.flatten(1).double().split(model.pyramid.latent_sizes,-1)
    energy=torch.stack([band.square().mean(1) for band in bands])
    return torch.corrcoef(energy).tolist()


def transport(model):
    stage=model.band_fusion
    z=random_latents(DONOR_COUNT,model,GAUSSIAN_SEED)
    sizes=model.pyramid.latent_sizes
    _,middle,top=z.flatten(1).split(sizes,-1)
    tokens=torch.cat((middle.unflatten(-1,(stage.tokens,3)),top.unsqueeze(-1)),-1)
    inputs=tokens[...,stage.terminal_order]
    native=torch.stack([donor_jacobian(stage,row[None]) for row in inputs]).detach()
    with position_factors(stage.blocks,"joint_mode"):
        static=torch.stack([donor_jacobian(stage,row[None]) for row in inputs]).detach()
    matrices={"native":native,"position":static,"content_difference":native-static}
    donor=stage.terminal_restore[3]
    summaries={name:dict(opposite_median_largest=float(torch.linalg.svdvals(matrix[:,-1])[:,0].median()),
                         opposite_cross_band_rms=float(matrix[:,-1,:3,donor].square().mean().sqrt()))
               for name,matrix in matrices.items()}
    delta=torch.zeros_like(z[:1])
    delta.flatten(1)[0,sum(sizes[:2])]=DIFFERENCE_STEP
    with torch.no_grad():
        high=model.fuse_bands(z[:1]+delta,True,False)[0]
        low=model.fuse_bands(z[:1]-delta,True,False)[0]
    _,d_middle,d_top=((high-low)/(2*DIFFERENCE_STEP)).flatten(1).split(sizes,-1)
    finite_difference=torch.cat((d_middle.reshape(stage.tokens,3),d_top.reshape(stage.tokens,1)),-1)
    error=float((finite_difference-native[0,...,donor]).abs().max())
    if not error<1e-6:
        raise ValueError(f"Band-fusion transport derivative disagrees with finite differences by {error}.")
    return summaries|dict(top_donor_central_difference_error=error)


def gradient_rms(model,held):
    model.requires_grad_(False)
    model.band_fusion.requires_grad_(True)
    gradients={}
    for batch in held[:GRADIENT_COUNT].split(16):
        z,ld=model.encode(batch)
        (bits_per_dimension(z,ld).sum()/GRADIENT_COUNT).backward()
    for label,components in {"joint_query_key":(".joint.query_key.",),"joint_gain":(".joint.strength",),
                             "local_affine":(".fusion_scale.",".location."),"moving_chart":(".motion",".chart.")}.items():
        values=torch.cat([parameter.grad.flatten() for key,parameter in model.band_fusion.named_parameters()
                          if any(component in key for component in components)])
        gradients[label]=float(values.square().mean().sqrt())
    return gradients


@torch.no_grad()
def measure(model,held):
    blocks=model.band_fusion.blocks
    noise=random_latents(GAUSSIAN_COUNT,model,GAUSSIAN_SEED)
    native=likelihood(model,held)
    native_images=samples(model,noise)
    encoded=torch.cat([model.encode(batch)[0] for batch in held.split(16)])
    pre_fusion=model.fuse_bands(encoded,True,False)[0]
    interventions={}
    for name,change in (("position_only_routing",position_factors(blocks,"joint_mode")),
                        ("disable_local_scale_and_shift",without_local_affine(blocks))):
        with change:
            interventions[name]=dict(delta_bpd=describe(likelihood(model,held)-native),
                                     unit_pixel_rmse=float((samples(model,noise)-native_images).square().mean().sqrt()/256))
    return dict(native_bpd=describe(native),interventions=interventions,
                joint_learning=joint_learning(model,held,native),
                band_energy_correlations=dict(pre_fusion=band_energy(model,pre_fusion),
                                              post_fusion=band_energy(model,encoded)))


def main():
    torch.set_num_threads(2)
    raw,digest=source("mnist")
    ids=partitions("mnist")["validation"][:COUNT]
    held=noise_like(raw[ids],torch.Generator().manual_seed(HELD_SEED),"cpu")
    plan=plans()[0][1]
    results={}
    for step in STEPS:
        path=RUNS/plan.name/f"{step:06d}.pt"
        model,saved=restore_model(path,"cpu")
        if saved["source_sha256"]!=digest:
            raise ValueError(f"Source mismatch for {path}.")
        with path.open("rb") as file:
            sha256=hashlib.file_digest(file,"sha256").hexdigest()
        results[str(step)]=dict(checkpoint=path.relative_to(RUNS).as_posix(),sha256=sha256,**measure(model,held))
        results[str(step)]["held_gradient_rms"]=gradient_rms(model,held)
        results[str(step)]["full_fusion_inverse_transport"]=transport(model.double())
        print(step,results[str(step)]["interventions"],flush=True)
    report=dict(count=COUNT,donors=DONOR_COUNT,gaussian_count=GAUSSIAN_COUNT,gaussian_seed=GAUSSIAN_SEED,gradient_count=GRADIENT_COUNT,
                held_seed=HELD_SEED,central_difference_step=DIFFERENCE_STEP,source_sha256=digest,results=results)
    output=ROOT/"band_fusion_context.json"
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
