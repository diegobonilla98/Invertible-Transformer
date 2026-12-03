import hashlib
import json
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock
from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3,URL_INCEPTION_V3
from torch_fidelity.metric_fid import fid_statistics_to_metric
from torch_fidelity.metric_kid import kid_features_to_metric

from research.generative_flow.coarse_covariance_probe import FIT_COUNT,FIT_NOISE_SEED,REGULARIZATION,color_top,fit_for_model
from research.generative_flow.data import source
from research.generative_flow.pyramid_trial import CIFAR_CONFIG,matched_control
from research.generative_flow.train import RUNS,Run,restore_model


CHECKPOINTS=tuple(RUNS/f"cifar_{arm}_d12_s612_logit_dct"/"010000.pt" for arm in ("gram","coupling","directional"))
FORKS=tuple(RUNS/f"cifar_gram_d12_s612_logit_dct{suffix}_fork"/"005000.pt" for suffix in ("_energy",""))
PYRAMIDS=tuple(RUNS/Run(config,0,24,(),jitter_calibration=True).name/"005000.pt"
               for config in (CIFAR_CONFIG,matched_control(CIFAR_CONFIG)))
OUTPUT=RUNS/"cifar_inception_metrics.json"
CACHE=Path(tempfile.gettempdir())/"invertible-transformer-fidelity"
SAMPLES=50000
SEED=89171
DEVICE="cuda"
BATCH=32
CHUNK=1024
FEATURES=2048
KID_SUBSETS=100
KID_SUBSET_SIZE=1000
INCEPTION_SHA256="6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2"
COARSE_COVARIANCE=False


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def write_json(path,record):
    temp=path.with_suffix(".pending")
    temp.write_text(json.dumps(record,indent=2,allow_nan=False),encoding="utf-8")
    temp.replace(path)


def inception(device=None):
    weights=Path(torch.hub.get_dir())/"checkpoints"/URL_INCEPTION_V3.rsplit("/",1)[-1]
    if not weights.exists():
        weights.parent.mkdir(parents=True,exist_ok=True)
        torch.hub.download_url_to_file(URL_INCEPTION_V3,str(weights),hash_prefix=INCEPTION_SHA256,progress=False)
    if sha256(weights)!=INCEPTION_SHA256:
        raise ValueError(f"Inception weights do not match the recorded SHA-256 at {weights}.")
    return FeatureExtractorInceptionV3("inception-v3-compat",[str(FEATURES)],str(weights)).eval().to(DEVICE if device is None else device)


@contextmanager
def feature_file(spec):
    digest=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
    CACHE.mkdir(parents=True,exist_ok=True)
    values_path=CACHE/f"{digest}.npy"
    state_path=CACHE/f"{digest}.json"
    with FileLock(str(state_path.with_suffix(".lock")),timeout=0):
        state=json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else None
        completed=0 if state is None else state["completed"]
        if completed<0 or completed>spec["count"] or (state is not None and state["spec"]!=spec):
            raise ValueError(f"Invalid cache state for {state_path}.")
        shape=(spec["count"],FEATURES)
        matrix=np.lib.format.open_memmap(values_path,mode="r+" if state else "w+",dtype=np.float32,shape=shape)
        if matrix.shape!=shape or matrix.dtype!=np.float32:
            raise ValueError(f"Invalid feature array for {values_path}.")
        yield matrix,state_path,completed


def extract(net,spec,pixels):
    with feature_file(spec) as (features,state_path,completed):
        for start in range(completed,spec["count"],CHUNK):
            stop=min(start+CHUNK,spec["count"])
            for low in range(start,stop,BATCH):
                high=min(low+BATCH,stop)
                features[low:high]=net(pixels(low,high).to(DEVICE))[0].cpu().numpy()
            features.flush()
            write_json(state_path,dict(spec=spec,completed=stop))
            print(spec["name"],stop,"/",spec["count"],"Inception features",flush=True)
        return features


def fid_statistics(features,block_size=CHUNK):
    width=features.shape[1]
    total=np.zeros(width,dtype=np.float64)
    second=np.zeros((width,width),dtype=np.float64)
    for low in range(0,len(features),block_size):
        values=features[low:low+block_size].astype(np.float64)
        total+=values.sum(0)
        second+=values.T@values
    mean=total/len(features)
    covariance=(second-np.outer(total,mean))/(len(features)-1)
    return dict(mu=mean,sigma=covariance)


def specs(name,count):
    return dict(name=name,count=count,batch=BATCH,chunk=CHUNK,inception=INCEPTION_SHA256,
                torch=str(torch.__version__),device=DEVICE)


def score(checkpoint,extractor,reference,reference_stats,source_sha,coarse=None):
    model,saved=restore_model(checkpoint,DEVICE)
    if model.config.dataset!="cifar":
        raise ValueError("The Inception protocol expects CIFAR-10 and RGB output.")
    model_sha=sha256(checkpoint)
    rng=torch.Generator().manual_seed(SEED)
    next_low=0
    name=f"{checkpoint.parent.name}/{checkpoint.stem}"
    calibration={}
    if coarse is not None:
        factor_hash=hashlib.sha256()
        for value in coarse:
            factor_hash.update(value.cpu().contiguous().numpy().tobytes())
        coarse=tuple(value.to(DEVICE) for value in coarse)
        name+="/joint_coarse_covariance"
        calibration=dict(coarse_covariance_sha256=factor_hash.hexdigest(),coarse_fit_count=FIT_COUNT,
                         coarse_fit_dequantization_seed=FIT_NOISE_SEED,coarse_covariance_regularization=REGULARIZATION)

    def pixels(low,high):
        nonlocal next_low
        while next_low<low:
            skipped=min(BATCH,low-next_low,CHUNK-next_low%CHUNK)
            torch.randn(skipped,16,model.width,generator=rng)
            next_low+=skipped
        z=torch.randn(high-low,16,model.width,generator=rng).to(model.mean)
        if coarse is not None:
            z=color_top(z,*coarse)
        next_low=high
        return model.decode(z)[0].floor().clamp(0,255).to(torch.uint8)

    feature_spec=specs(name,SAMPLES)|dict(model_sha256=model_sha,gaussian_seed=SEED,pixel_bin="floor")|calibration
    generated=extract(extractor,feature_spec,pixels)
    metrics=fid_statistics_to_metric(fid_statistics(generated),reference_stats,False)
    metrics.update(kid_features_to_metric(torch.from_numpy(generated),torch.from_numpy(reference),
                   kid_subsets=KID_SUBSETS,kid_subset_size=KID_SUBSET_SIZE,rng_seed=SEED,verbose=False))
    return dict(step=saved["step"],checkpoint_sha256=model_sha,reference_sha256=source_sha,
                reference_set="CIFAR-10 official training images",reference_count=len(reference),
                generated_count=SAMPLES,gaussian_seed=SEED,feature_batch=BATCH,feature_chunk=CHUNK,
                feature_extractor="torch-fidelity Inception v3 2048",
                feature_extractor_sha256=INCEPTION_SHA256,kid_subsets=KID_SUBSETS,kid_subset_size=KID_SUBSET_SIZE,
                metrics={key:float(value) for key,value in metrics.items()})|calibration


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    extractor=inception()
    raw,source_sha=source("cifar")
    reference_spec=specs("CIFAR-10 train",len(raw))|dict(source_sha256=source_sha)
    reference=extract(extractor,reference_spec,lambda low,high:raw[low:high])
    if COARSE_COVARIANCE:
        parent=PYRAMIDS[0]
        model,saved=restore_model(parent,"cpu")
        if saved["source_sha256"]!=source_sha:
            raise ValueError(f"Source mismatch for {parent}.")
        mean,_,lower=fit_for_model(model,raw)
        del raw,model
        data=json.loads(OUTPUT.read_text(encoding="utf-8")) if OUTPUT.exists() else {}
        measured=score(parent,extractor,reference,fid_statistics(reference),source_sha,(mean,lower))
        data[f"{parent.parent.name}/{parent.stem}/joint_coarse_covariance"]=measured
        write_json(OUTPUT,data)
        print(measured,flush=True)
        return
    del raw
    reference_stats=fid_statistics(reference)
    data=json.loads(OUTPUT.read_text(encoding="utf-8")) if OUTPUT.exists() else {}
    paths=CHECKPOINTS+tuple(path for pair in (FORKS,PYRAMIDS) if all(file.is_file() for file in pair) for path in pair)
    for path in paths:
        key=f"{path.parent.name}/{path.stem}"
        previous=data.get(key,{})
        if (previous.get("checkpoint_sha256")==sha256(path) and previous.get("reference_sha256")==source_sha and
                previous.get("generated_count")==SAMPLES and previous.get("gaussian_seed")==SEED and
                previous.get("feature_batch")==BATCH and previous.get("feature_chunk")==CHUNK and
                previous.get("kid_subsets")==KID_SUBSETS and previous.get("kid_subset_size")==KID_SUBSET_SIZE and
                previous.get("feature_extractor_sha256")==INCEPTION_SHA256):
            print(previous,flush=True)
            continue
        data[key]=score(path,extractor,reference,reference_stats,source_sha)
        write_json(OUTPUT,data)
        print(data[key],flush=True)


if __name__=="__main__":
    main()
