import json
from contextlib import contextmanager
from pathlib import Path

import torch

from research.generative_flow.coarse_band_attention_context import COUNT,DONOR_COUNT,GAUSSIAN_COUNT,GAUSSIAN_SEED
from research.generative_flow.coarse_band_attention_context import GRADIENT_COUNT,HELD_SEED,corner_jacobian,inverse_inputs
from research.generative_flow.coarse_band_orientation_trial import plans
from research.generative_flow.coarse_covariance_checkpoint import sha256
from research.generative_flow.data import partitions,source
from research.generative_flow.mnist_band_polar import centered_coarse,distribution_gap
from research.generative_flow.model import bits_per_dimension
from research.generative_flow.paired import describe
from research.generative_flow.pyramid_context import likelihood,position_factors,samples
from research.generative_flow.samples import random_latents
from research.generative_flow.train import RUNS,noise_like,restore_model


ROOT=Path(__file__).resolve().parent
STEP=500
MODE="content"
PAYLOAD_COUNT=16


@contextmanager
def zero_orientation(blocks):
    gains=[block.orientation_gain for block in blocks]
    saved=[gain.detach().clone() for gain in gains]
    with torch.no_grad():
        for gain in gains:
            gain.zero_()
    try:
        yield
    finally:
        with torch.no_grad():
            for gain,original in zip(gains,saved,strict=True):
                gain.copy_(original)


def controls(blocks):
    return (("zero_orientation",zero_orientation(blocks)),
            ("position_orientation",position_factors(blocks,"orientation")))


def coarse(model,latent):
    return torch.cat([centered_coarse(model,chunk) for chunk in latent.split(16)])


@torch.no_grad()
def interventions(model,held):
    prior=random_latents(GAUSSIAN_COUNT,model,GAUSSIAN_SEED)
    independent=random_latents(GAUSSIAN_COUNT,model,GAUSSIAN_SEED+1)
    held_latent=torch.cat([model.encode(batch)[0] for batch in held[:GAUSSIAN_COUNT].split(16)])
    held_coarse=coarse(model,held_latent)
    native_scores=likelihood(model,held)
    native_images=samples(model,prior)
    native_distribution=distribution_gap(coarse(model,prior),held_coarse,coarse(model,independent))
    records={}
    for label,control in controls(model.coarse_band_attention.blocks):
        with control:
            scores=likelihood(model,held)
            images=samples(model,prior)
            gap=distribution_gap(coarse(model,prior),held_coarse,coarse(model,independent))
        records[label]=dict(delta_bpd=describe(scores-native_scores),
                            unit_pixel_rmse=float((images-native_images).square().mean().sqrt()/256),
                            distribution=gap)
    return dict(native_bpd=describe(native_scores),native_distribution=native_distribution,interventions=records)


@torch.no_grad()
def head_movement(model,held):
    energy_errors=[]
    movements=[]

    def observe(block,args):
        x,pos,_,_,_=args
        raw,value=x.split((block.address,x.size(-1)-block.address),-1)
        context=torch.cat((raw+.3*block.chart(value).tanh(),pos),-1)
        value=block.transport(context,value,False)[0]
        moved=block.oriented_payload(context,pos,value,False)
        heads=block.transport.heads
        before=value.unflatten(-1,(heads,-1)).square().sum((1,3))
        after=moved.unflatten(-1,(heads,-1)).square().sum((1,3))
        displacement=(moved-value).unflatten(-1,(heads,-1)).square().sum((1,3))
        energy_errors.append(((after-before).abs()/before.clamp_min(1e-12)).flatten())
        movements.append((displacement/before.clamp_min(1e-12)).sqrt().flatten())

    handles=[block.register_forward_pre_hook(observe) for block in model.coarse_band_attention.blocks]
    try:
        model.encode(held[:PAYLOAD_COUNT])
    finally:
        for handle in handles:
            handle.remove()
    movement=torch.cat(movements)
    return dict(count=movement.numel(),median=float(movement.median()),maximum=float(movement.max()),
                maximum_relative_energy_error=float(torch.cat(energy_errors).max()))


def gain_statistics(model,held):
    gains=tuple(block.orientation_gain for block in model.coarse_band_attention.blocks)
    gradient=torch.autograd.grad(bits_per_dimension(*model.encode(held[:GRADIENT_COUNT])).mean(),gains)
    gain_values=torch.cat([gain.detach().flatten() for gain in gains])
    slope=torch.cat([value.flatten() for value in gradient])
    return dict(maximum_abs=float(gain_values.abs().max()),rms=float(gain_values.square().mean().sqrt()),
                gradient_rms=float(slope.square().mean().sqrt()))


def transport(model):
    stack=model.coarse_band_attention
    inputs=inverse_inputs(model)
    native=torch.stack([corner_jacobian(stack,row) for row in inputs]).detach()
    matrices={"native": native}
    for label,control in controls(stack.blocks):
        with control:
            matrix=torch.stack([corner_jacobian(stack,row) for row in inputs]).detach()
        matrices[label]=matrix
        matrices[f"native_minus_{label}"]=native-matrix
    return {name:dict(opposite_median_largest=float(torch.linalg.svdvals(matrix)[:,0].median()),
                      top_to_middle_median_norm=float(matrix[:,:3,3].norm(dim=-1).median()))
            for name,matrix in matrices.items()}


def main():
    torch.set_num_threads(2)
    raw,digest=source("mnist")
    ids=partitions("mnist")["validation"][:COUNT]
    held=noise_like(raw[ids],torch.Generator().manual_seed(HELD_SEED),"cpu")
    path=RUNS/dict(plans())[MODE].name/f"{STEP:06d}.pt"
    model,saved=restore_model(path,"cpu")
    if saved["source_sha256"]!=digest:
        raise ValueError(f"Source mismatch for {path}.")
    results=interventions(model,held)
    results["head_movement"]=head_movement(model,held)
    results["gain_statistics"]=gain_statistics(model,held)
    results["inverse_stack_transport"]=transport(model.double())
    report=dict(count=COUNT,donors=DONOR_COUNT,gaussian_count=GAUSSIAN_COUNT,gaussian_seed=GAUSSIAN_SEED,held_seed=HELD_SEED,
                gradient_count=GRADIENT_COUNT,payload_count=PAYLOAD_COUNT,source_sha256=digest,step=STEP,mode=MODE,
                sha256=sha256(path),results=results)
    output=ROOT/f"mnist_coarse_band_orientation_context_{MODE}_{STEP}.json"
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(STEP,results["interventions"],flush=True)


if __name__=="__main__":
    main()
