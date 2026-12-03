import hashlib
import io
import json
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache" / "attention_discovery_cifar"
REVISION = "0b2714987fa478483af9968de7c934580d0bb9a2"
URL = f"https://huggingface.co/datasets/uoft-cs/cifar10/resolve/{REVISION}/plain_text"
DIGESTS = {"train":"8428b53a88a11ac374111006708df51469e315a22ac6d66470afd9c78d2ae883",
           "test":"841389e6f2d64f28bf17310e430aebac20ec3ba611a3c5e231dc93c645ce84de"}


def acquire(split):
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


def load(split):
    if split=="test" and not Path(__file__).with_name("cifar_seal.json").is_file():
        raise ValueError("Seal every fitted weight before decoding official test images.")
    path, digest = acquire(split)
    table = pq.ParquetFile(path)
    expected = 50000 if split=="train" else 10000
    if table.metadata.num_rows!=expected:
        raise ValueError("Official split counts changed.")
    ids = torch.arange(expected)
    if split=="test":
        ids = torch.randperm(expected,generator=torch.Generator().manual_seed(67421))[:1024]
    images = table.read(columns=["img"]).column(0).take(ids.numpy()).to_pylist()
    pixels = np.array([np.array(Image.open(io.BytesIO(entry["bytes"])).convert("RGB")) for entry in images])
    patches = torch.from_numpy(pixels).reshape(-1,4,8,4,8,3).permute(0,1,3,2,4,5).reshape(-1,16,192)
    return patches,dict(file_sha256=digest,count=len(ids),ids_sha256=hashlib.sha256(ids.numpy().tobytes()).hexdigest())


if __name__=="__main__":
    print(json.dumps({split:acquire(split)[1] for split in ("train","test")}))
