import json
import math
from pathlib import Path

import torch
from scipy.fft import dctn

from research.generative_flow.data import partitions,source
from research.generative_flow.interface import ENDPOINT_CORRECTION_BPD
from research.generative_flow.model import bits_per_dimension
from research.generative_flow.samples import random_latents
from research.generative_flow.train import RUNS,noise_like,restore_model


ROOT=Path(__file__).resolve().parent
DEVICE="cuda"
CASES=(("mnist_gram_d6_s612_copula",2000,5000),
       ("cifar_gram_d12_s612_logit_dct",5000,10000),
       ("cifar_directional_d12_s612_logit_dct",5000,10000),
       ("cifar_coupling_d12_s612_logit_dct",5000,10000))
COUNT=512


def scalar(value):
    return float(value.detach())


def rms(value):
    return scalar(value.square().mean().sqrt())


def phase_dependencies(x):
    residual=x.flatten(1).double()
    residual=residual-residual.mean(0)
    residual=residual/residual.square().mean(0).sqrt().clamp_min(1e-8)
    correlation=residual.mT@residual/len(residual)
    tokens=torch.arange(x.size(1),device=x.device).repeat_interleave(x.size(2))
    between=tokens[:,None]!=tokens[None,:]
    energy=x.square().mean(-1)
    e_corr=torch.corrcoef(energy.mT)
    off_diagonal=~torch.eye(x.size(1),device=x.device,dtype=torch.bool)
    channels=x.double()-x.double().mean(0)
    channels=(channels/channels.square().mean(0).sqrt().clamp_min(1e-8)).transpose(0,1)
    within=channels.mT@channels/len(x)
    feature_off_diagonal=~torch.eye(x.size(2),device=x.device,dtype=torch.bool)
    return dict(cross_token_corr_rms=rms(correlation[between]),
                within_token_feature_corr_rms=rms(within[:,feature_off_diagonal]),
                token_energy_corr_rms=rms(e_corr[off_diagonal]),
                coordinate_means_rms=rms(x.mean(0)))


def neighborhoods(images,tile):
    x=images.float()/256
    jump=(x[...,1:]-x[...,:-1]).square()
    seams=(torch.arange(1,x.size(-1),device=x.device)%tile)==0
    average=torch.nn.functional.avg_pool2d(x,4,4)
    return dict(edge_rmse=scalar(jump.mean().sqrt()),seam_rmse=scalar(jump[...,seams].mean().sqrt()),
                other_edge_rmse=scalar(jump[...,~seams].mean().sqrt()),
                coarse_image_std=scalar(average.std()),sample_min=scalar(images.min()),
                sample_max=scalar(images.max()),outside_open_domain=int(((images<=0)|(images>=256)).sum()))


def group(name):
    if ".transport.query_key." in name:
        return "query_key"
    if ".transport.strength" in name:
        return "attention_strength"
    if ".transport." in name:
        return "attention_feature_scale"
    if ".chart." in name:
        return "moving_chart"
    if ".qkv." in name:
        return "coupling_query_key_value"
    if name.startswith("splines."):
        return "splines"
    return "other_features"


def changes(model,old):
    grouped={}
    earlier=dict(old.named_parameters())
    for name,p in model.named_parameters():
        prior=earlier[name].detach()
        grad=p.grad
        if grad is None:
            continue
        grouped.setdefault(group(name),[]).append((grad.detach().flatten(),prior.flatten(),(p.detach()-prior).flatten()))
    result={}
    for key,rows in grouped.items():
        gradients,weights,updates=zip(*rows)
        result[key]=dict(gradient_rms=rms(torch.cat(gradients)),weight_rms=rms(torch.cat(weights)),
                         update_rms=rms(torch.cat(updates)),parameter_count=sum(t.numel() for t in gradients))
    return result


@torch.no_grad()
def layer_records(model,inputs):
    x=model.preprocess(inputs)[0]
    pos=model.pos.expand(len(x),-1,-1)
    records=[]
    for index,block in enumerate(model.blocks):
        shifted=x[...,model.permutation[index]]
        row=dict(index=index,input_rms=rms(shifted))
        if hasattr(block,"transport"):
            raw,value=shifted.split((block.address,shifted.size(-1)-block.address),-1)
            statistic=raw+.3*block.chart(value).tanh()
            context=torch.cat((statistic,pos),-1)
            transport=block.transport
            w=list(transport.attention_tiles(context))[0][-1].squeeze(1)
            p=list(transport.plans(context))[0][2].squeeze(1)
            identity=torch.eye(w.size(-1),device=w.device,dtype=w.dtype)
            svals=torch.linalg.svdvals(p)
            without_address=transport(torch.cat((statistic.roll(1,dims=0),pos),-1),value)[0]
            transported=transport(context,value)[0]
            offdiag=(p-identity)*(1-identity)
            qk=transport.query_key(context).reshape(len(x),x.size(1),2,transport.heads,4)
            row.update(statistic_rms=rms(statistic),value_rms=rms(value),
                       tanh_saturation=float((qk.tanh().abs()>.98).float().mean()),
                       attention_entropy=scalar(-(w*w.clamp_min(1e-30).log()).sum(-1).mean()/math.log(w.size(-1))),
                       strength=transport.strength.sigmoid().tolist(),system_offdiag_rms=rms(offdiag),
                       system_singular_min=scalar(svals.min()),system_singular_max=scalar(svals.max()),
                       wrong_context_response_rms=rms(transported-without_address)/max(rms(value),1e-8))
            if block.energy_scale is not None:
                gain=block.head_logscale(statistic,context)
                remixed=block.head_logscale(statistic,torch.cat((statistic.roll(1,dims=0),pos),-1))
                row.update(head_logscale_rms=rms(gain),head_logscale_max=scalar(gain.abs().max()),
                           wrong_context_logscale_rms=rms(gain-remixed))
        x,ld=block(shifted,pos,False)
        row.update(output_rms=rms(x),logdet_per_dimension=scalar(ld.mean()/(x.size(1)*x.size(2))))
        if str(index) in model.splines:
            x=model.splines[str(index)](x)[0]
        records.append(row)
    return records


@torch.no_grad()
def independent_pipeline(model,real,z):
    chart,chart_ld=model.pixel_chart(real[:4])
    oracle=torch.as_tensor(dctn(chart.cpu().double().numpy(),axes=(-2,-1),norm="ortho")).to(chart)
    packed=model.pixels_to_coefficients(chart)
    expected=oracle.reshape(-1,model.channels,4,model.tile,4,model.tile).permute(0,2,4,1,3,5).reshape_as(packed)
    pre,pre_ld=model.preprocess(real[:4])
    inverse,inv_ld=model.unpreprocess(pre)
    encoded,ld=model.encode(real[:4])
    density=torch.distributions.Normal(0.,1.).log_prob(encoded.double()).flatten(1).sum(-1)
    bpd=(-density-ld.double())/(real[0].numel()*math.log(2))
    draws=random_latents(COUNT,model,942303)
    gaussian=torch.cat([model.decode(chunk)[0] for chunk in draws.split(16)])
    prior_check=phase_dependencies(draws)
    correct=gaussian.floor().clamp(0,255)
    display=gaussian.round().clamp(0,255)
    reencoded,_=model.encode(gaussian[:16])
    return dict(dct_scipy_max=scalar((expected-packed).abs().max()),pixel_chart_logdet_per_dim=scalar(chart_ld.mean()/real[0].numel()),
                preprocess_pixel_max=scalar((inverse-real[:4]).abs().max()),preprocess_ld_cycle=scalar((pre_ld+inv_ld).abs().max()),
                gaussian_logprob_bpd_max=scalar((bpd-bits_per_dimension(encoded,ld)).abs().max()),
                gaussian_max_relative_cycle=scalar((reencoded-draws[:16]).norm()/draws[:16].norm()),
                dequantization_endpoint_correction_bpd=ENDPOINT_CORRECTION_BPD,
                sample_law=dict(mean=scalar(draws.mean()),std=scalar(draws.std()),dependencies=prior_check),
                image_round_vs_floor_max=scalar((display-correct).abs().max()),
                quantization_changed_fraction=float((display!=correct).float().mean()),
                generated=neighborhoods(gaussian,model.tile),validation=neighborhoods(real,model.tile),
                image_latent_dependencies=phase_dependencies(z))


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    results={}
    for dataset in ("mnist","cifar"):
        raw,_=source(dataset)
        held=raw[partitions(dataset)["validation"][:COUNT]]
        real=noise_like(held,torch.Generator().manual_seed(486191),DEVICE)
        del raw
        for name,old_step,new_step in CASES:
            if not name.startswith(dataset):
                continue
            model,_=restore_model(RUNS/name/f"{new_step:06d}.pt",DEVICE)
            old,_=restore_model(RUNS/name/f"{old_step:06d}.pt",DEVICE)
            with torch.no_grad():
                z=torch.cat([model.encode(x)[0] for x in real.split(32)])
            actual,ld=model.encode(real[:32])
            bits_per_dimension(actual,ld).mean().backward()
            results[name]=dict(step=new_step,from_step=old_step,pipeline=independent_pipeline(model,real,z),
                               groups=changes(model,old),layers=layer_records(model,real[:16]))
            print(name,new_step,flush=True)
    (ROOT/"coherence_probe.json").write_text(json.dumps(results,indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()
