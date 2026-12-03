import gzip
import hashlib
import json
import struct
import urllib.request
from contextlib import nullcontext
from pathlib import Path

import torch
from torch import nn
from torch.nn.functional import cross_entropy

from research.generative_flow.band_fusion_trial import plans as fusion_plans
from research.generative_flow.band_rotation_trial import plans as rotation_plans
from research.generative_flow.coarse_band_attention_trial import plans as coarse_band_plans
from research.generative_flow.coarse_band_orientation_trial import plans as orientation_plans
from research.generative_flow.coarse_read_ablation import intervention
from research.generative_flow.coarse_read_trial import plans
from research.generative_flow.data import ROOT,partitions,source
from research.generative_flow.paired import describe
from research.generative_flow.samples import grid,random_latents
from research.generative_flow.train import RUNS,noise_like,restore_model


LABEL_COMPRESSED_SHA256="3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c"
CHECKPOINTS={
    "wavelet":"mnist_gram_d18_s612_logit_pyramid_jitter_calibration/005000.pt",
    "flat":"mnist_gram_d3_s612_logit_dct_jitter_calibration/005000.pt",
    "copula":"mnist_gram_d6_s612_copula/005000.pt",
    "copula_continuation":"mnist_gram_d6_s612_copula_fork/004000.pt",
    "copula_energy":"mnist_gram_d6_s612_copula_energy_fork/004000.pt",
}
OUTPUT=Path(__file__).with_name("mnist_recognition.json")
CLASSIFIER_SEED=917512
EPOCHS=4
BATCH=128
SAMPLE_SEEDS=(942303,901784)
SAMPLES_PER_SEED=1024
CONFIDENCE=.9
ROUTING_STEP=0
ANCHOR_BANDS=False
ANCHOR_COUNT=1024
ANCHOR_NOISE_SEED=486191
BAND_FUSION_FINAL=False
BAND_ROTATION_STEP=0
BAND_ROTATION_MATCHED=True
COARSE_BAND_ATTENTION_STEP=0
COARSE_BAND_ATTENTION_MATCHED=True
COARSE_BAND_ORIENTATION_STEP=0
COARSE_BAND_ORIENTATION_MATCHED=True


def load_labels():
    file=ROOT/".cache"/"mnist"/"train-labels-idx1-ubyte.gz"
    if file.exists():
        compressed=file.read_bytes()
    else:
        with urllib.request.urlopen(f"https://ossci-datasets.s3.amazonaws.com/mnist/{file.name}",timeout=60) as response:
            compressed=response.read()
    if hashlib.sha256(compressed).hexdigest()!=LABEL_COMPRESSED_SHA256:
        raise ValueError("MNIST training-label checksum mismatch.")
    if not file.exists():
        partial=file.with_suffix(".pending")
        partial.write_bytes(compressed)
        partial.replace(file)
    raw=gzip.decompress(compressed)
    magic,count=struct.unpack_from(">II",raw)
    if magic!=2049 or count!=60000 or len(raw)!=count+8:
        raise ValueError("Invalid MNIST training-label file.")
    return torch.frombuffer(bytearray(raw[8:]),dtype=torch.uint8).long()


class DigitClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.features=nn.Sequential(nn.Conv2d(1,16,5,padding=2),nn.ReLU(),nn.MaxPool2d(2),
                                    nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
                                    nn.Flatten(),nn.Linear(32*7*7,64),nn.ReLU())
        self.head=nn.Linear(64,10)

    def forward(self,x):
        features=self.features(x.float()/255)
        return features,self.head(features)


def fit(raw,labels,train):
    torch.manual_seed(CLASSIFIER_SEED)
    generator=torch.Generator().manual_seed(CLASSIFIER_SEED)
    classifier=DigitClassifier()
    optimizer=torch.optim.AdamW(classifier.parameters(),lr=.001)
    losses=[]
    for epoch in range(EPOCHS):
        losses_in_epoch=[]
        for indices in train[torch.randperm(len(train),generator=generator)].split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            loss=cross_entropy(classifier(raw[indices])[1],labels[indices])
            loss.backward()
            optimizer.step()
            losses_in_epoch.append(loss.detach())
        losses.append(float(torch.stack(losses_in_epoch).mean()))
        print("classifier epoch",epoch+1,losses[-1],flush=True)
    return classifier.eval(),losses


def features_and_probabilities(classifier,images):
    outputs=[classifier(x) for x in images.split(BATCH)]
    features,logits=(torch.cat(values) for values in zip(*outputs,strict=True))
    return features.double(),logits.softmax(1).double()


def feature_moments(features):
    return features.mean(0),torch.cov(features.T)


def feature_distance(reference,features):
    reference_mean,reference_cov=reference
    mean,cov=feature_moments(features)
    values,vectors=torch.linalg.eigh(reference_cov)
    root=(vectors*values.clamp_min(0).sqrt())@vectors.T
    overlap=root@cov@root
    overlap=(overlap+overlap.T)/2
    distance=(reference_mean-mean).square().sum()+reference_cov.trace()+cov.trace()
    distance-=2*torch.linalg.eigvalsh(overlap).clamp_min(0).sqrt().sum()
    return float(distance.clamp_min(0))


def record(reference,features,probabilities):
    peak,label=probabilities.max(1)
    histogram=label.bincount(minlength=10)
    class_mass=histogram.double()/len(label)
    return dict(count=len(label),mean_peak_probability=describe(peak),
                confident_fraction=describe((peak>=CONFIDENCE).double()),predicted_digit_counts=histogram.tolist(),
                effective_predicted_classes=float((-torch.special.xlogy(class_mass,class_mass).sum()).exp()),
                feature_distance=feature_distance(reference,features))


def checkpoints():
    trials=(("coarse_band_orientation",COARSE_BAND_ORIENTATION_STEP,COARSE_BAND_ORIENTATION_MATCHED,orientation_plans),
            ("coarse_band_attention",COARSE_BAND_ATTENTION_STEP,COARSE_BAND_ATTENTION_MATCHED,coarse_band_plans),
            ("band_rotation",BAND_ROTATION_STEP,BAND_ROTATION_MATCHED,rotation_plans))
    for name,step,matched,trial in trials:
        if step:
            pair=trial()
            candidates=pair if matched else pair[:1]
            paths={f"{name}_{label}":RUNS/run.name/f"{step:06d}.pt" for label,run in candidates}
            calibrated=RUNS/rotation_plans()[0][1].parent
            if name=="coarse_band_orientation":
                paths["coarse_band_attention_parent"]=RUNS/pair[0][1].parent
            return paths|{"band_calibrated":calibrated}
    if BAND_FUSION_FINAL:
        pair=fusion_plans()
        files={f"band_fusion_{label}":RUNS/run.name/f"{run.updates:06d}.pt" for label,run in pair}
        return files|{"band_calibrated":RUNS/pair[0][1].parent}
    files={label:RUNS/path for label,path in CHECKPOINTS.items()}
    pair=plans()
    for step in (500,1500,3000,4000):
        paths={f"wavelet_{label}_{step}":RUNS/run.name/f"{step:06d}.pt" for label,run in pair}
        if all(path.is_file() for path in paths.values()):
            files.update(paths)
    return files


@torch.no_grad()
def evaluate(classifier,raw,labels,validation,files):
    held=raw[validation]
    generator=torch.Generator().manual_seed(CLASSIFIER_SEED+1)
    permuted=held.flatten(1)[:,torch.randperm(28*28,generator=generator)].reshape_as(held)
    held_features,held_probabilities=features_and_probabilities(classifier,held)
    reference=feature_moments(held_features)
    comparison={"real":record(reference,held_features,held_probabilities)}
    comparison["real"]["accuracy"]=float((held_probabilities.argmax(1)==labels[validation]).double().mean())
    for name,pixels in (("pixel_shuffle",permuted),("blank",torch.zeros_like(held))):
        comparison[name]=record(reference,*features_and_probabilities(classifier,pixels))
    half=len(held)//2
    comparison["real"]["split_half_feature_distance"]=feature_distance(feature_moments(held_features[:half]),held_features[half:])
    scores={}
    report={}
    for name,path in files.items():
        with path.open("rb") as file:
            digest=hashlib.file_digest(file,"sha256").hexdigest()
        model,_=restore_model(path,"cpu")
        batches=[chunk for seed in SAMPLE_SEEDS for chunk in random_latents(SAMPLES_PER_SEED,model,seed).split(16)]
        pixels=torch.cat([model.decode(chunk)[0].floor().clamp(0,255).to(torch.uint8) for chunk in batches])
        features,probabilities=features_and_probabilities(classifier,pixels)
        scores[name]=probabilities.max(1).values
        report[name]=record(reference,features,probabilities)|dict(checkpoint=str(path.relative_to(RUNS)).replace("\\","/"),
                      sha256=digest,seed_confident_fraction=[float((p>=CONFIDENCE).double().mean()) for p in scores[name].split(SAMPLES_PER_SEED)])
        print(name,report[name],flush=True)
    pairs=[("wavelet","flat"),("copula_energy","copula_continuation")]
    pairs.extend((f"wavelet_attention_{step}",f"wavelet_local_{step}") for step in (500,1500,3000,4000))
    pairs.extend(("band_fusion_content",other) for other in ("band_fusion_position","band_calibrated"))
    pairs.extend(("band_rotation_cross",other) for other in ("band_rotation_detail","band_calibrated"))
    pairs.extend(("coarse_band_attention_content",other) for other in ("coarse_band_attention_position","band_calibrated"))
    pairs.extend(("coarse_band_orientation_content",other) for other in
                 ("coarse_band_orientation_position","coarse_band_attention_parent","band_calibrated"))
    paired={f"{a}_minus_{b}":dict(peak_probability=describe(scores[a]-scores[b]),confident_fraction=describe(
        (scores[a]>=CONFIDENCE).double()-(scores[b]>=CONFIDENCE).double())) for a,b in pairs if a in scores and b in scores}
    return comparison,report,paired


@torch.no_grad()
def evaluate_routing(classifier,raw,labels,validation):
    features,probabilities=features_and_probabilities(classifier,raw[validation])
    reference=feature_moments(features)
    accuracy=float((probabilities.argmax(1)==labels[validation]).double().mean())
    folder=RUNS/plans()[0][1].name
    path=folder/f"{ROUTING_STEP:06d}.pt"
    model,_=restore_model(path,"cpu")
    with path.open("rb") as file:
        digest=hashlib.file_digest(file,"sha256").hexdigest()
    batches=[block for seed in SAMPLE_SEEDS for block in random_latents(SAMPLES_PER_SEED,model,seed).split(16)]
    scores={}
    metrics={}
    paired={}
    samples=folder/"samples"/"routing_diagnostic"
    samples.mkdir(parents=True,exist_ok=True)
    for mode in ("native","position","uniform"):
        with nullcontext() if mode=="native" else intervention(model,mode):
            generated=torch.cat([model.decode(block)[0].floor().clamp(0,255).to(torch.uint8) for block in batches])
        grid(generated[:64],samples/f"{ROUTING_STEP:06d}_{mode}.png")
        features,probabilities=features_and_probabilities(classifier,generated)
        scores[mode]=probabilities.max(1).values
        metrics[mode]=record(reference,features,probabilities)
        if mode!="native":
            paired[mode]=dict(peak_probability=describe(scores[mode]-scores["native"]),confident_fraction=describe(
                (scores[mode]>=CONFIDENCE).double()-(scores["native"]>=CONFIDENCE).double()))
    return dict(real_accuracy=accuracy,checkpoint=str(path.relative_to(RUNS)).replace("\\","/"),sha256=digest),metrics,paired


@torch.no_grad()
def band_substitution_images(model,encoded,prior,modes,decode=None):
    decode=model.decode if decode is None else decode
    sizes=model.pyramid.latent_sizes
    held_groups=encoded.flatten(1).split(sizes,dim=-1)
    gaussian_groups=prior.flatten(1).split(sizes,dim=-1)
    for mode,selection in modes.items():
        groups=[held_groups[i] if i in selection else gaussian_groups[i] for i in range(len(sizes))]
        if mode=="shuffled_middle_with_top":
            groups[1]=groups[1].roll(1,dims=0)
        z=torch.cat(groups,-1).reshape_as(prior)
        images=torch.cat([decode(chunk)[0].floor().clamp(0,255).to(torch.uint8) for chunk in z.split(16)])
        yield mode,images


@torch.no_grad()
def evaluate_bands(classifier,raw,labels,validation):
    indices=validation[:ANCHOR_COUNT]
    held=raw[indices]
    targets=labels[indices]
    held_features,held_probabilities=features_and_probabilities(classifier,held)
    reference=feature_moments(held_features)
    accuracy=float((held_probabilities.argmax(1)==targets).double().mean())
    path=RUNS/CHECKPOINTS["wavelet"]
    model,_=restore_model(path,"cpu")
    continuous=noise_like(held,torch.Generator().manual_seed(ANCHOR_NOISE_SEED),"cpu")
    encoded=torch.cat([model.encode(batch)[0] for batch in continuous.split(16)])
    prior=random_latents(len(held),model,SAMPLE_SEEDS[0])
    modes={"native":(),"top":(2,),"middle_only":(1,),"middle_and_top":(1,2),
           "shuffled_middle_with_top":(1,2),"detail_only":(0,1),"all_held":(0,1,2)}
    folder=path.parent/"samples"/"held_band_recognition"
    folder.mkdir(parents=True,exist_ok=True)
    results={}
    correct={}
    for mode,images in band_substitution_images(model,encoded,prior,modes):
        features,probabilities=features_and_probabilities(classifier,images)
        correct[mode]=(probabilities.argmax(1)==targets).double()
        results[mode]=record(reference,features,probabilities)|dict(held_label_accuracy=describe(correct[mode]))
        print(mode,results[mode]["held_label_accuracy"],flush=True)
        grid(images[:64],folder/f"{mode}.png")
    with path.open("rb") as file:
        digest=hashlib.file_digest(file,"sha256").hexdigest()
    paired={mode:describe(score-correct["native"]) for mode,score in correct.items() if mode!="native"}
    return dict(real_accuracy=accuracy,checkpoint=path.relative_to(RUNS).as_posix(),sha256=digest,
                diagnostic_count=len(held),diagnostic_gaussian_seed=SAMPLE_SEEDS[0],
                diagnostic_dequantization_seed=ANCHOR_NOISE_SEED),results,paired


def main():
    torch.set_num_threads(3)
    data,source_sha=source("mnist")
    labels=load_labels()
    split=partitions("mnist")
    classifier,losses=fit(data,labels,split["train"])
    if ROUTING_STEP:
        references,models,paired=evaluate_routing(classifier,data,labels,split["validation"])
        output=OUTPUT.with_name(f"mnist_routing_recognition_{ROUTING_STEP}.json")
    elif ANCHOR_BANDS:
        references,models,paired=evaluate_bands(classifier,data,labels,split["validation"])
        output=OUTPUT.with_name("mnist_held_band_recognition.json")
    else:
        references,models,paired=evaluate(classifier,data,labels,split["validation"],checkpoints())
        output=OUTPUT.with_name("mnist_band_fusion_recognition.json") if BAND_FUSION_FINAL else OUTPUT
        if BAND_ROTATION_STEP:
            output=OUTPUT.with_name(f"mnist_band_rotation_recognition_{BAND_ROTATION_STEP}.json")
        if COARSE_BAND_ATTENTION_STEP:
            output=OUTPUT.with_name(f"mnist_coarse_band_attention_recognition_{COARSE_BAND_ATTENTION_STEP}.json")
        if COARSE_BAND_ORIENTATION_STEP:
            output=OUTPUT.with_name(f"mnist_coarse_band_orientation_recognition_{COARSE_BAND_ORIENTATION_STEP}.json")
    state=hashlib.sha256()
    for weight in classifier.state_dict().values():
        state.update(weight.numpy().tobytes())
    spec=dict(training_examples=len(split["train"]),validation_examples=len(split["validation"]),classifier_seed=CLASSIFIER_SEED,
              classifier_epochs=EPOCHS,training_cross_entropy=losses,classifier_parameters_sha256=state.hexdigest(),
              images_sha256=source_sha,labels_sha256=LABEL_COMPRESSED_SHA256,torch_version=str(torch.__version__),
              sample_seeds=SAMPLE_SEEDS,samples_per_seed=SAMPLES_PER_SEED,threshold=CONFIDENCE,pixel_bin="floor")
    partial=output.with_suffix(".pending")
    partial.write_text(json.dumps(dict(spec=spec,references=references,models=models,paired=paired),indent=2,allow_nan=False),encoding="utf-8")
    partial.replace(output)


if __name__=="__main__":
    main()
