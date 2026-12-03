import gzip
import hashlib
import io
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

from research.attention_discovery.cifar_data import acquire
from research.directional_attention.cifar import fresh_ids


ROOT=Path(__file__).resolve().parents[2]
VALIDATION_SEED=774013
CONFIRMATION_SEED=920013


def partitions(dataset):
    count,held=(60000,10000) if dataset=="mnist" else (50000,10000)
    indices=torch.randperm(count,generator=torch.Generator().manual_seed(VALIDATION_SEED))
    rest=torch.randperm(held,generator=torch.Generator().manual_seed(CONFIRMATION_SEED))
    if dataset=="cifar":
        observed_a,observed_b=fresh_ids()
        rest=rest[~torch.isin(rest,torch.cat((observed_a,observed_b)))]
    return dict(train=indices[2048:],validation=indices[:2048],test=rest[:2048])


def source(dataset,test=False):
    split="test" if test else "train"
    if dataset=="mnist":
        label="t10k" if test else "train"
        path=ROOT/".cache"/"mnist"/f"{label}-images-idx3-ubyte.gz"
        compressed=path.read_bytes()
        pixels=np.frombuffer(gzip.decompress(compressed),dtype=np.uint8,offset=16).copy()
        return torch.from_numpy(pixels).reshape(-1,1,28,28),hashlib.sha256(compressed).hexdigest()
    path,digest=acquire(split)
    table=pq.ParquetFile(path)
    entries=table.read(columns=["img"]).column(0)
    if test:
        entries=entries.take(partitions(dataset)["test"].numpy())
    pixels=np.empty((len(entries),3,32,32),dtype=np.uint8)
    for i,entry in enumerate(entries):
        record=entry.as_py()
        pixels[i]=np.asarray(Image.open(io.BytesIO(record["bytes"])).convert("RGB")).transpose(2,0,1)
    return torch.from_numpy(pixels),digest


def id_digest(indices):
    return hashlib.sha256(indices.numpy().tobytes()).hexdigest()
