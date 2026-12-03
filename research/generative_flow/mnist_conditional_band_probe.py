import json
from pathlib import Path

import torch

from research.generative_flow.coarse_covariance_checkpoint import sha256
from research.generative_flow.coarse_covariance_probe import HELD_NOISE_SEED
from research.generative_flow.data import partitions,source
from research.generative_flow.mnist_recognition import CHECKPOINTS,SAMPLE_SEEDS
from research.generative_flow.mnist_recognition import feature_moments,features_and_probabilities,fit,load_labels,record
from research.generative_flow.paired import describe
from research.generative_flow.samples import grid,random_latents
from research.generative_flow.train import RUNS,noise_like,restore_model


ROOT=Path(__file__).resolve().parent
COUNT=1024
SEED=SAMPLE_SEEDS[0]
CALIBRATED="mnist_gram_d18_s612_logit_pyramid_coarse_affine_bands2_jitter_calibration/005000.pt"


@torch.no_grad()
def measure(model,affine,classifier,raw,labels,validation,folder):
    indices=validation[:COUNT]
    held=raw[indices]
    targets=labels[indices]
    real_features,real_probabilities=features_and_probabilities(classifier,held)
    reference=feature_moments(real_features)
    real_accuracy=float((real_probabilities.argmax(1)==targets).double().mean())
    continuous=noise_like(held,torch.Generator().manual_seed(HELD_NOISE_SEED),"cpu")
    encoded=torch.cat([model.encode(x)[0] for x in continuous.split(16)])
    prior=random_latents(COUNT,model,SEED)
    sizes=model.pyramid.latent_sizes
    _,held_mid,held_top=encoded.flatten(1).double().split(sizes,dim=-1)
    fine,noise,_=prior.flatten(1).double().split(sizes,dim=-1)
    middle=sizes[1]
    mean_mid,mean_top=affine.center.split(sizes[1:])
    covariance=affine.lower@affine.lower.mT
    mid_covariance=covariance[:middle,:middle]
    cross_covariance=covariance[:middle,middle:]
    regression=torch.linalg.solve(covariance[middle:,middle:],cross_covariance.mT)
    conditional=mid_covariance-cross_covariance@regression
    marginal_scale=torch.linalg.cholesky(mid_covariance)
    conditional_scale=torch.linalg.cholesky((conditional+conditional.mT)/2)
    conditional_noise=noise@conditional_scale.mT+mean_mid
    predicted=(held_top-mean_top)@regression
    cases={"gaussian_middle":noise,"marginal_middle":noise@marginal_scale.mT+mean_mid,
           "linear_conditional":conditional_noise+predicted,
           "shuffled_linear_conditional":conditional_noise+predicted.roll(1,dims=0),"held_middle":held_mid}
    results={}
    paired={}
    correct={}
    folder.mkdir(parents=True,exist_ok=True)
    for label,mid in cases.items():
        z=torch.cat((fine,mid,held_top),-1).to(prior).reshape_as(prior)
        decoded=torch.cat([model.decode(chunk)[0].floor().clamp(0,255).to(torch.uint8) for chunk in z.split(16)])
        features,probabilities=features_and_probabilities(classifier,decoded)
        correct[label]=(probabilities.argmax(1)==targets).double()
        results[label]=record(reference,features,probabilities)|dict(held_label_accuracy=describe(correct[label]))
        print(label,results[label]["held_label_accuracy"],flush=True)
        grid(decoded[:64],folder/f"{label}.png")
    paired["conditional_minus_marginal"]=describe(correct["linear_conditional"]-correct["marginal_middle"])
    paired["conditional_minus_shuffled"]=describe(correct["linear_conditional"]-correct["shuffled_linear_conditional"])
    return real_accuracy,results,paired


def main():
    torch.set_num_threads(3)
    raw,digest=source("mnist")
    labels=load_labels()
    split=partitions("mnist")
    classifier,_=fit(raw,labels,split["train"])
    path=RUNS/CHECKPOINTS["wavelet"]
    calibrated=RUNS/CALIBRATED
    model,saved=restore_model(path,"cpu")
    bundled,bundle=restore_model(calibrated,"cpu")
    model_hash=sha256(path)
    if saved["source_sha256"]!=digest or bundle["coarse_affine_calibration"]["parent_sha256"]!=model_hash:
        raise ValueError("Source or parent checkpoint mismatch.")
    folder=path.parent/"samples"/"held_conditional_middle"
    accuracy,results,paired=measure(model,bundled.coarse_affine,classifier,raw,labels,split["validation"],folder)
    report=dict(configuration=dict(eval_count=COUNT,gaussian_seed=SEED,held_dequantization_seed=HELD_NOISE_SEED,
                parent_sha256=model_hash,calibrated_sha256=sha256(calibrated),real_accuracy=accuracy),
                results=results,paired=paired)
    partial=ROOT/"mnist_conditional_band_probe.pending"
    partial.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    partial.replace(ROOT/"mnist_conditional_band_probe.json")


if __name__=="__main__":
    main()
