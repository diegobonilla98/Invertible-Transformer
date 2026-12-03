import json
import math
from pathlib import Path

import torch

from research.attention_discovery.synthetic import nll, ratio, teacher_weights
from src.candidates.directional_tiles import DirectionalTiles
from src.candidates.headwise_tiles import HeadwiseTiles


ROOT=Path(__file__).resolve().parent
SEEDS=(330,552)
ARMS=("gram_tiles","gram_dense","directional_tiles","directional_dense")
STEPS=360
BATCH=12


def teacher(address,coefficients):
    q,k,_,_=coefficients
    queries=(address@q).unflatten(-1,(2,3)).transpose(1,2)
    keys=(address@k).unflatten(-1,(2,3)).transpose(1,2)
    scores=4*(torch.nn.functional.normalize(queries,dim=-1)@torch.nn.functional.normalize(keys,dim=-1).mT)
    width=address.size(1)
    matrix=.56*torch.eye(width,dtype=address.dtype)+.44*scores.softmax(-1)
    return matrix


def act(matrix,value,inverse=False):
    bank=value.unflatten(-1,(2,4)).transpose(1,2)
    result=torch.linalg.solve(matrix,bank) if inverse else matrix@bank
    return result.transpose(1,2).flatten(-2)


def sample(count,length,rng,coefficients):
    address=torch.randn(count,length,6,generator=rng)
    latent=torch.randn(count,length,8,generator=rng)
    matrix=teacher(address,coefficients)
    return address,act(matrix,latent,True),latent,matrix


def build(arm):
    operator=DirectionalTiles if arm.startswith("directional") else HeadwiseTiles
    return operator(6,8,heads=2,radix=32 if arm.endswith("dense") else 4)


@torch.no_grad()
def evaluate(model,held,coefficients,length):
    address,value,latent,matrix=held
    independent=torch.randn(latent.shape,generator=torch.Generator().manual_seed(75100+length))
    expected=act(matrix,independent,True)
    output,ld=model(address,value)
    inverse,ild=model(address,independent,True)
    delta=torch.zeros_like(value)
    delta[:,length//2]=torch.randn(delta[:,0].shape,generator=torch.Generator().manual_seed(95191))
    changed=address.clone()
    changed[:,length//2]=-changed[:,length//2]
    changed_matrix=teacher(changed,coefficients)
    exact_payload=act(matrix,delta)[:,:length//2]
    actual_payload=(model(address,value+delta)[0]-output)[:,:length//2]
    exact_address=(act(changed_matrix,value)-latent)[:,:length//2]
    actual_address=(model(changed,value)[0]-output)[:,:length//2]
    target_ld=4*torch.linalg.slogdet(matrix).logabsdet.sum(1)
    square=torch.eye(length*8).reshape(length*8,length,8)
    exact_kl=[]
    symmetric_floor=[]
    transfer=[]
    for s,target in zip(address.split(6),matrix.split(6)):
        count=len(s)
        probes=square.repeat(count,1,1)
        dense=model(s.repeat_interleave(length*8,0),probes)[0].reshape(count,length*8,length*8).mT
        teacher_matrix=act(target.repeat_interleave(length*8,0),probes).reshape(count,length*8,length*8).mT
        preimage=torch.linalg.inv(teacher_matrix)
        fitted=dense@preimage
        nll_gap=.5*(fitted.square().sum((1,2))-length*8)-torch.linalg.slogdet(dense).logabsdet+torch.linalg.slogdet(teacher_matrix).logabsdet
        exact_kl.append(nll_gap/(length*8))
        symmetric_floor.append(((teacher_matrix-teacher_matrix.mT)*.5).square().sum((1,2)))
        transfer.append(torch.linalg.svdvals(dense[:,:length//2*8,length//2*8:]))
    singular=torch.cat(transfer)
    return dict(forward=ratio(output,latent,value),inverse=ratio(inverse,expected,independent),
                payload_response=ratio(actual_payload,exact_payload,torch.zeros_like(exact_payload)),
                address_response=ratio(actual_address,exact_address,torch.zeros_like(exact_address)),
                address_gain=float(actual_address.norm()/exact_address.norm()),
                conditional_kl=float(torch.cat(exact_kl).mean()),
                sampled_kl=float((nll(output,ld)-nll(latent,target_ld)).mean()),
                rms_skew_floor=float(torch.cat(symmetric_floor).mean().sqrt()/math.sqrt(length*8)),
                cut_median_leading=float(singular[:,0].median()),cut_mean_above_005=float((singular>.05).sum(1).float().mean()),
                input_roundtrip=float((model(address,output,True)[0]-value).abs().max()),
                output_roundtrip=float((model(address,inverse)[0]-independent).abs().max()),
                logdet_cycle=float((model(address,inverse)[1]+ild).abs().max()))


def run():
    torch.set_num_threads(1)
    coeff=teacher_weights()
    held={n:sample(192,n,torch.Generator().manual_seed(202550+n),coeff) for n in (8,13)}
    records=[]
    for seed in SEEDS:
        rng=torch.Generator().manual_seed(seed+6000)
        training=[sample(BATCH,8,rng,coeff)[:3] for _ in range(STEPS)]
        for objective in ("paired","likelihood"):
            for arm in ARMS:
                torch.manual_seed(seed)
                module=build(arm)
                optimizer=torch.optim.Adam(module.parameters(),lr=.009)
                for address,value,latent in training:
                    output,ld=module(address,value)
                    loss=(output-latent).square().mean() if objective=="paired" else nll(output,ld).mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                tests={n:evaluate(module,held[n],coeff,n) for n in held}
                row=dict(seed=seed,arm=arm,objective=objective,evaluation=tests,
                         weights={name:w.tolist() for name,w in module.named_parameters()})
                records.append(row)
                print(seed,objective,arm,[(n,round(r["forward"],4),round(r["conditional_kl"],4)) for n,r in tests.items()],flush=True)
    (ROOT/"retrieval_results.json").write_text(json.dumps(records,indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    run()
