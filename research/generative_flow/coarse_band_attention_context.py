import json
from contextlib import contextmanager
from pathlib import Path

import torch

from research.generative_flow.band_fusion_context import band_energy
from research.generative_flow.coarse_band_attention_trial import plans
from research.generative_flow.coarse_covariance_checkpoint import sha256
from research.generative_flow.data import partitions,source
from research.generative_flow.model import ImageGenerator,bits_per_dimension
from research.generative_flow.paired import describe
from research.generative_flow.pyramid_context import likelihood,position_routes,samples
from research.generative_flow.samples import random_latents
from research.generative_flow.train import RUNS,noise_like,restore_model


ROOT=Path(__file__).resolve().parent
STEP=500
MODE="content"
COUNT=512
GAUSSIAN_COUNT=256
GAUSSIAN_SEED=942303
HELD_SEED=486191
DONOR_COUNT=12
GRADIENT_COUNT=32
GROUPS={"query_key":"transport.query_key","strength":"transport.strength","local_shift":"location.",
        "feature_scale":"transport.base","chart":"chart.","motion":"motion"}


@contextmanager
def without_gram(stack):
    strengths=[block.transport.strength for block in stack.blocks]
    saved=[value.detach().clone() for value in strengths]
    with torch.no_grad():
        for value in strengths:
            value.zero_()
    try:
        yield
    finally:
        with torch.no_grad():
            for value,original in zip(strengths,saved,strict=True):
                value.copy_(original)


@contextmanager
def without_stack(stack):
    handle=stack.register_forward_hook(lambda _,args,out:(args[0],torch.zeros_like(out[1])))
    try:
        yield
    finally:
        handle.remove()


@torch.no_grad()
def intervene(model,held):
    stack=model.coarse_band_attention
    noise=random_latents(GAUSSIAN_COUNT,model,GAUSSIAN_SEED)
    native=likelihood(model,held)
    native_samples=samples(model,noise)
    records={}
    for label,control in (("zero_gram",without_gram(stack)),("position_routing",position_routes(stack.blocks)),
                          ("identity_stack",without_stack(stack))):
        with control:
            scores=likelihood(model,held)
            generated=samples(model,noise)
        records[label]=dict(delta_bpd=describe(scores-native),
                            unit_pixel_rmse=float((generated-native_samples).square().mean().sqrt()/256))
    encoded=torch.cat([model.encode(x)[0] for x in held.split(16)])
    return dict(native_bpd=describe(native),interventions=records,band_energy_correlations=band_energy(model,encoded))


def parameter_statistics(model,held):
    stack=model.coarse_band_attention
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(model.config.seed)
        reference=ImageGenerator(model.config).coarse_band_attention
    initial=dict(reference.named_parameters())
    trained=dict(stack.named_parameters())
    scores=bits_per_dimension(*model.encode(held[:GRADIENT_COUNT])).mean()
    derivatives=dict(zip(trained,torch.autograd.grad(scores,tuple(trained.values())),strict=True))
    report={}
    for group,field in GROUPS.items():
        keys=[key for key in trained if field in key]
        changes=torch.cat([(trained[key]-initial[key]).detach().flatten() for key in keys])
        gradients=torch.cat([derivatives[key].flatten() for key in keys])
        report[group]=dict(update_rms=float(changes.square().mean().sqrt()),
                           gradient_rms=float(gradients.square().mean().sqrt()))
    return report


@torch.no_grad()
def system_spectrum(model,held):
    stack=model.coarse_band_attention
    summaries=[]
    def observe(block,args):
        x,pos,_,_,static=args
        raw,value=x.split((block.address,x.size(-1)-block.address),-1)
        chart=raw+.3*block.chart(value).tanh()
        address=torch.cat((torch.zeros_like(chart) if static else chart,pos),-1)
        deviations=[]
        for _,_,system,_,_ in block.transport.plans(address):
            deviations.append((torch.linalg.eigvalsh(system.double())-1).abs().amax(-1).flatten())
        return summaries.append(torch.cat(deviations))
    handles=[block.register_forward_pre_hook(observe) for block in stack.blocks]
    try:
        model.encode(held[:16])
    finally:
        for handle in handles:
            handle.remove()
    deviation=torch.cat(summaries)
    return dict(median=float(deviation.median()),maximum=float(deviation.max()),count=len(deviation))


@torch.no_grad()
def inverse_inputs(model):
    captured=[]
    handle=model.coarse_band_attention.register_forward_pre_hook(lambda _,args:captured.append(args[0]))
    try:
        model.transform(random_latents(DONOR_COUNT,model,GAUSSIAN_SEED),inverse=True)
    finally:
        handle.remove()
    return captured[0]


def corner_jacobian(stack,row):
    def response(delta):
        addition=torch.cat((delta[None,:],torch.zeros_like(row.flatten(0,1)[1:])),dim=0).reshape_as(row)
        return stack((row+addition)[None],inverse=True)[0][0,-1,-1]
    return torch.autograd.functional.jacobian(response,row.new_zeros(4),vectorize=True,strategy="forward-mode")


def transport(model):
    stack=model.coarse_band_attention
    inputs=inverse_inputs(model)
    native=torch.stack([corner_jacobian(stack,row) for row in inputs]).detach()
    with without_gram(stack):
        local=torch.stack([corner_jacobian(stack,row) for row in inputs]).detach()
    with position_routes(stack.blocks):
        static=torch.stack([corner_jacobian(stack,row) for row in inputs]).detach()
    matrices={"native":native,"zero_gram":local,"position_routing":static,
              "gram_difference":native-local,"content_difference":native-static}
    return {name:dict(opposite_median_largest=float(torch.linalg.svdvals(matrix)[:,0].median()),
                      top_to_middle_median_norm=float(matrix[:,:3,3].norm(dim=-1).median()))
            for name,matrix in matrices.items()}


def main():
    torch.set_num_threads(2)
    raw,digest=source("mnist")
    ids=partitions("mnist")["validation"][:COUNT]
    held=noise_like(raw[ids],torch.Generator().manual_seed(HELD_SEED),"cpu")
    plan=dict(plans())[MODE]
    path=RUNS/plan.name/f"{STEP:06d}.pt"
    model,saved=restore_model(path,"cpu")
    if saved["source_sha256"]!=digest:
        raise ValueError(f"Source mismatch for {path}.")
    results=intervene(model,held)
    results["parameter_statistics"]=parameter_statistics(model,held)
    results["system_max_eigenvalue_deviation"]=system_spectrum(model,held)
    results["inverse_stack_transport"]=transport(model.double())
    report=dict(count=COUNT,donors=DONOR_COUNT,gaussian_count=GAUSSIAN_COUNT,gaussian_seed=GAUSSIAN_SEED,held_seed=HELD_SEED,
                gradient_count=GRADIENT_COUNT,spectrum_count=16,source_sha256=digest,step=STEP,mode=MODE,sha256=sha256(path),results=results)
    output=ROOT/f"mnist_coarse_band_attention_context_{MODE}_{STEP}.json"
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(STEP,results["interventions"],flush=True)


if __name__=="__main__":
    main()
