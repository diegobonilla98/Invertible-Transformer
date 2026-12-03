import hashlib
import json
from functools import partial
from pathlib import Path

import torch

from research.generative_flow.band_fusion_trial import plans as fusion_plans
from research.generative_flow.band_rotation_trial import plans as rotation_plans
from research.generative_flow.coarse_covariance_checkpoint import sha256
from research.generative_flow.data import partitions,source
from research.generative_flow.mnist_recognition import ANCHOR_NOISE_SEED,CLASSIFIER_SEED,EPOCHS,LABEL_COMPRESSED_SHA256,SAMPLE_SEEDS
from research.generative_flow.mnist_recognition import band_substitution_images,feature_moments,features_and_probabilities,fit,load_labels
from research.generative_flow.mnist_recognition import record
from research.generative_flow.paired import describe
from research.generative_flow.samples import grid,random_latents
from research.generative_flow.train import RUNS,noise_like,restore_model


ROOT=Path(__file__).resolve().parent
COUNT=1024
START=1024
ROTATION_STEP=1500
FUSION_STEP=4000
SEED=SAMPLE_SEEDS[0]
SHUFFLE_SEED=703195
MODES={"native":(),"top":(2,),"middle_and_top":(1,2),"shuffled_middle_with_top":(1,2)}


def checkpoints():
    fusion=dict(fusion_plans())["content"]
    rotation=dict(rotation_plans())["cross"]
    return {"calibrated_parent":RUNS/rotation.parent,"band_fusion_content":RUNS/fusion.name/f"{FUSION_STEP:06d}.pt",
            "cross_band_rotation":RUNS/rotation.name/f"{ROTATION_STEP:06d}.pt"}


def centered_kernel(x):
    kernel=(-torch.cdist(x,x).square()/(2*x.size(1))).exp()
    mean=kernel.mean(0,keepdim=True)
    return kernel-mean-mean.mT+mean.mean()


def dependence(model,z):
    bands=z.flatten(1).double().split(model.pyramid.latent_sizes,-1)
    kernels=torch.stack([centered_kernel(band) for band in bands])
    unit=torch.nn.functional.normalize(kernels.flatten(1),dim=1)
    generator=torch.Generator().manual_seed(SHUFFLE_SEED)
    shuffled=[]
    for kernel in kernels:
        order=torch.randperm(len(z),generator=generator)
        shuffled.append(kernel[order[:,None],order].flatten())
    shuffled_unit=torch.nn.functional.normalize(torch.stack(shuffled),dim=1)
    energy=torch.stack([band.square().mean(1) for band in bands])
    return dict(kernel_alignment=(unit@unit.mT).tolist(),shuffled_kernel_alignment=(shuffled_unit@shuffled_unit.mT).tolist(),
                energy_correlation=torch.corrcoef(energy).tolist())


def hierarchy_latents(model,z):
    if model.band_fusion is not None:
        z,_=model.fuse_bands(z,True,False)
    if model.coarse_affine is not None:
        z,_=model.coarse_affine(z,inverse=True)
    if model.coarse_band_attention is not None:
        z,_=model.attend_coarse_bands(z,True,False)
    return z


def decode_hierarchy(model,z):
    image,_=model.pyramid.decode(z.flatten(1),static=model.config.arm=="static")
    return model.unpreprocess(model.pack_patches(image))


@torch.no_grad()
def substitution_metrics(model,encoded,prior,decode,targets,classifier,reference,folder):
    results={}
    correct={}
    folder.mkdir(parents=True,exist_ok=True)
    for mode,images in band_substitution_images(model,encoded,prior,MODES,decode):
        features,probabilities=features_and_probabilities(classifier,images)
        correct[mode]=(probabilities.argmax(1)==targets).double()
        results[mode]=record(reference,features,probabilities)|dict(held_label_accuracy=describe(correct[mode]))
        grid(images[:64],folder/f"{mode}.png")
    aligned=correct["middle_and_top"]
    paired={mode:describe(aligned-correct[mode]) for mode in ("top","shuffled_middle_with_top")}
    return dict(results=results,aligned_minus_control_accuracy=paired),correct


@torch.no_grad()
def measure(model,continuous,targets,classifier,reference,folder):
    encoded=torch.cat([model.encode(x)[0] for x in continuous.split(16)])
    prior=random_latents(len(continuous),model,SEED)
    decoder=partial(decode_hierarchy,model)
    truth=model.decode(prior[:16])[0]
    replay=decoder(hierarchy_latents(model,prior[:16]))[0]
    torch.testing.assert_close(replay,truth,atol=0,rtol=0)
    coordinates={"outer_latents":(encoded,prior,model.decode),
                 "hierarchy_latents":(hierarchy_latents(model,encoded),hierarchy_latents(model,prior),decoder)}
    results={}
    correct={}
    for name,(anchor,noise,decode) in coordinates.items():
        results[name],correct[name]=substitution_metrics(model,anchor,noise,decode,targets,classifier,reference,folder/name)
    dependencies={"encoded":dependence(model,encoded),"gaussian":dependence(model,prior)}
    return dict(coordinates=results,dependence=dependencies,native_replay_max_error=float((replay-truth).abs().max())),correct


def main():
    torch.set_num_threads(3)
    raw,digest=source("mnist")
    labels=load_labels()
    split=partitions("mnist")
    ids=split["validation"][START:START+COUNT]
    held=raw[ids]
    targets=labels[ids]
    continuous=noise_like(held,torch.Generator().manual_seed(ANCHOR_NOISE_SEED),"cpu")
    classifier,_=fit(raw,labels,split["train"])
    with torch.no_grad():
        features,probabilities=features_and_probabilities(classifier,held)
        reference=feature_moments(features)
    weights=hashlib.sha256()
    for value in classifier.state_dict().values():
        weights.update(value.numpy().tobytes())
    spec=dict(validation_start=START,validation_count=len(ids),gaussian_seed=SEED,held_dequantization_seed=ANCHOR_NOISE_SEED,
              kernel_shuffle_seed=SHUFFLE_SEED,kernel="exp(-squared_distance/(2*band_dimensions))",
              real_accuracy=float((probabilities.argmax(1)==targets).double().mean()),source_sha256=digest,torch_version=str(torch.__version__),
              classifier_seed=CLASSIFIER_SEED,classifier_epochs=EPOCHS,classifier_sha256=weights.hexdigest(),labels_sha256=LABEL_COMPRESSED_SHA256)
    results={}
    scores={}
    for name,path in checkpoints().items():
        model,saved=restore_model(path,"cpu")
        if saved["source_sha256"]!=digest:
            raise ValueError(f"Source mismatch for {path}.")
        folder=path.parent/"samples"/f"band_coordination_{path.stem}"
        result,scores[name]=measure(model,continuous,targets,classifier,reference,folder)
        results[name]=dict(checkpoint=path.relative_to(RUNS).as_posix(),sha256=sha256(path),**result)
        for space,values in result["coordinates"].items():
            print(name,space,{mode:metrics["held_label_accuracy"] for mode,metrics in values["results"].items()},flush=True)
    baseline=scores["calibrated_parent"]
    comparisons={name:{space:{mode:describe(accuracy[mode]-baseline[space][mode]) for mode in MODES}
                       for space,accuracy in values.items()} for name,values in scores.items() if name!="calibrated_parent"}
    report=dict(configuration=spec,models=results,accuracy_minus_parent=comparisons)
    output=ROOT/f"mnist_band_coordination_rotation_{ROTATION_STEP}.json"
    partial=output.with_suffix(".pending")
    partial.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    partial.replace(output)


if __name__=="__main__":
    main()
