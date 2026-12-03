import hashlib
import json
from pathlib import Path

import torch

from research.generative_flow.coarse_covariance_probe import FIT_COUNT,FIT_NOISE_SEED,HELD_NOISE_SEED,REGULARIZATION
from research.generative_flow.coarse_covariance_probe import affine_delta_bpd,color_top,encoded_tail,grouped_factors
from research.generative_flow.data import partitions,source
from research.generative_flow.mnist_recognition import CHECKPOINTS,CONFIDENCE,SAMPLE_SEEDS
from research.generative_flow.mnist_recognition import feature_moments,features_and_probabilities,fit,load_labels,record
from research.generative_flow.paired import describe
from research.generative_flow.samples import grid,random_latents
from research.generative_flow.train import RUNS,restore_model


ROOT=Path(__file__).resolve().parent
COUNT=1024
SEED=SAMPLE_SEEDS[0]


@torch.no_grad()
def measure(model,raw,split,classifier,folder):
    middle,top=model.pyramid.latent_sizes[-2:]
    size=middle+top
    train_z=encoded_tail(model,raw,split["train"][:FIT_COUNT],FIT_NOISE_SEED,size)
    ids=split["validation"][:COUNT]
    held=encoded_tail(model,raw,ids,HELD_NOISE_SEED,size)
    group=torch.arange(2).repeat_interleave(torch.tensor((middle,top)))
    center,block,full=grouped_factors(train_z,group)
    prior=random_latents(COUNT,model,SEED)
    reference=feature_moments(features_and_probabilities(classifier,raw[ids])[0])
    identity=torch.eye(size,dtype=held.dtype)
    cases=(("native",torch.zeros_like(center),identity),("independent_bands",center,block),("joint_bands",center,full))
    folder.mkdir(parents=True,exist_ok=True)
    results={}
    confident={}
    for label,mean,lower in cases:
        z=color_top(prior,mean,lower)
        images=torch.cat([model.decode(chunk)[0].floor().clamp(0,255).to(torch.uint8) for chunk in z.split(16)])
        features,probabilities=features_and_probabilities(classifier,images)
        loss,white=affine_delta_bpd(held,mean,lower,prior[0].numel())
        confidence=(probabilities.max(1).values>=CONFIDENCE).double()
        confident[label]=confidence
        correlations=torch.corrcoef(white.mT)[:middle,middle:]
        results[label]=record(reference,features,probabilities)|dict(delta_bpd=describe(loss),
                           mid_top_correlation_rms=float(correlations.square().mean().sqrt()))
        print(label,results[label],flush=True)
        grid(images[:64],folder/f"{label}.png")
    paired={label:describe(values-confident["native"]) for label,values in confident.items() if label!="native"}
    paired["joint_minus_independent"]=describe(confident["joint_bands"]-confident["independent_bands"])
    return results,paired


def main():
    torch.set_num_threads(3)
    raw,source_sha=source("mnist")
    labels=load_labels()
    split=partitions("mnist")
    classifier,losses=fit(raw,labels,split["train"])
    path=RUNS/CHECKPOINTS["wavelet"]
    model,saved=restore_model(path,"cpu")
    if saved["source_sha256"]!=source_sha:
        raise ValueError(f"Source mismatch for {path}.")
    folder=path.parent/"samples"/"band_covariance_diagnostic"
    results,paired=measure(model,raw,split,classifier,folder)
    with path.open("rb") as file:
        digest=hashlib.file_digest(file,"sha256").hexdigest()
    classifier_hash=hashlib.sha256()
    for weight in classifier.state_dict().values():
        classifier_hash.update(weight.numpy().tobytes())
    spec=dict(fit_count=FIT_COUNT,fit_dequantization_seed=FIT_NOISE_SEED,regularization=REGULARIZATION,
              evaluation_count=COUNT,held_dequantization_seed=HELD_NOISE_SEED,gaussian_seed=SEED,threshold=CONFIDENCE,
              checkpoint=path.relative_to(RUNS).as_posix(),checkpoint_sha256=digest,source_sha256=source_sha,
              classifier_cross_entropy=losses,classifier_sha256=classifier_hash.hexdigest())
    report=dict(spec=spec,results=results,paired_confident_fraction=paired)
    partial=ROOT/"mnist_band_covariance_probe.pending"
    partial.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    partial.replace(ROOT/"mnist_band_covariance_probe.json")


if __name__=="__main__":
    main()
