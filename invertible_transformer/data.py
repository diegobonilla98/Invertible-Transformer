import gzip
import hashlib
import io
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image


ROOT=Path.cwd()
VALIDATION_SEED=774013
CONFIRMATION_SEED=920013
MNIST_SHA256={
    "train":"440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "t10k":"8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
}


CACHE = ROOT / ".cache" / "attention_discovery_cifar"
REVISION = "0b2714987fa478483af9968de7c934580d0bb9a2"
URL = f"https://huggingface.co/datasets/uoft-cs/cifar10/resolve/{REVISION}/plain_text"
DIGESTS = {"train":"8428b53a88a11ac374111006708df51469e315a22ac6d66470afd9c78d2ae883",
           "test":"841389e6f2d64f28bf17310e430aebac20ec3ba611a3c5e231dc93c645ce84de"}


def _cifar_file(split):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE/f"{split}.parquet"
    if not path.exists():
        temporary = path.with_suffix(".pending")
        with urllib.request.urlopen(f"{URL}/{split}-00000-of-00001.parquet",timeout=60) as response:
            with temporary.open("wb") as stream:
                shutil.copyfileobj(response,stream)
        temporary.replace(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream,"sha256").hexdigest()
    if digest!=DIGESTS[split]:
        raise ValueError(f"Dataset checksum changed for {split}.")
    return path, digest


def _previous_cifar_ids():
    development=torch.randperm(10000,generator=torch.Generator().manual_seed(67421))[:1024]
    choice=torch.randperm(10000,generator=torch.Generator().manual_seed(286031))
    reserved=choice[~torch.isin(choice,development)][:1024]
    return development,reserved


def partitions(dataset):
    count=60000 if dataset=="mnist" else 50000
    indices=torch.randperm(count,generator=torch.Generator().manual_seed(VALIDATION_SEED))
    return dict(train=indices[2048:],validation=indices[:2048],test=confirmation_ids(dataset))


def confirmation_ids(dataset,cohort=0):
    rest=torch.randperm(10000,generator=torch.Generator().manual_seed(CONFIRMATION_SEED))
    if dataset=="cifar":
        observed_a,observed_b=_previous_cifar_ids()
        rest=rest[~torch.isin(rest,torch.cat((observed_a,observed_b)))]
    start=cohort*2048
    if start<0 or start+2048>len(rest):
        raise ValueError(f"No full confirmation cohort {cohort} for {dataset}.")
    return rest[start:start+2048]


def source(dataset,test=False,test_ids=None):
    if test_ids is not None and not test:
        raise ValueError("Test indices require the official test split.")
    split="test" if test else "train"
    if dataset=="mnist":
        label="t10k" if test else "train"
        path=ROOT/".cache"/"mnist"/f"{label}-images-idx3-ubyte.gz"
        if not path.exists():
            path.parent.mkdir(parents=True,exist_ok=True)
            url="https://ossci-datasets.s3.amazonaws.com/mnist/"+path.name
            with urllib.request.urlopen(url,timeout=60) as response:
                download=response.read()
            if hashlib.sha256(download).hexdigest()!=MNIST_SHA256[label]:
                raise ValueError(f"Dataset checksum changed for {path.name}.")
            partial=path.with_suffix(".pending")
            partial.write_bytes(download)
            partial.replace(path)
        compressed=path.read_bytes()
        digest=hashlib.sha256(compressed).hexdigest()
        if digest!=MNIST_SHA256[label]:
            raise ValueError(f"Dataset checksum changed for {path.name}.")
        pixels=np.frombuffer(gzip.decompress(compressed),dtype=np.uint8,offset=16).copy()
        decoded=torch.from_numpy(pixels).reshape(-1,1,28,28)
        return (decoded if test_ids is None else decoded[test_ids]),digest
    path,digest=_cifar_file(split)
    table=pq.ParquetFile(path)
    entries=table.read(columns=["img"]).column(0)
    if test:
        ids=confirmation_ids(dataset) if test_ids is None else test_ids
        entries=entries.take(ids.numpy())
    pixels=np.empty((len(entries),3,32,32),dtype=np.uint8)
    for i,entry in enumerate(entries):
        record=entry.as_py()
        pixels[i]=np.asarray(Image.open(io.BytesIO(record["bytes"])).convert("RGB")).transpose(2,0,1)
    return torch.from_numpy(pixels),digest


def id_digest(indices):
    return hashlib.sha256(indices.numpy().tobytes()).hexdigest()
