import hashlib
import itertools
import json
import re
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
import torch


CACHE = Path(__file__).resolve().parents[3] / ".cache" / "spoken_arabic_digits"
SOURCE = "https://archive.ics.uci.edu/ml/machine-learning-databases/00195"
RELEASE = {
    "train": ("Train_Arabic_Digit.txt", 660, "cecd3ee9951658e5391f0342e9b6467ba7c0e7ecff5c9012b9c1ed9f81b97bc6"),
    "test": ("Test_Arabic_Digit.txt", 220, "de40eac66ce18fca8924bad592002ee7ef646fc84d48b065ce21ac9f88946922"),
}
WINDOW = 8
METADATA = Path(__file__).with_name("source_metadata.json")


def source_bytes(name, digest):
    CACHE.mkdir(parents=True, exist_ok=True)
    target = CACHE / name
    if not target.is_file():
        with TemporaryDirectory(dir=CACHE) as temporary:
            staged = Path(temporary) / name
            with urlopen(f"{SOURCE}/{name}", timeout=60) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"UCI source checksum changed for {name}")
            staged.write_bytes(data)
            staged.replace(target)
    data = target.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Cached UCI checksum differs for {name}")
    return data


def load_windows(split):
    if split not in RELEASE:
        raise ValueError("Choose train or test")
    name, per_digit, digest = RELEASE[split]
    data = source_bytes(name, digest)
    blocks = re.split(rb"\r?\n[ \t]*\r?\n(?:[ \t]*\r?\n)*", data.strip())
    if len(blocks) != 10 * per_digit:
        raise ValueError(f"Block count differs from the authors' {split} file layout")
    windows = []
    labels = []
    for index, block in enumerate(blocks):
        coeff = np.loadtxt(BytesIO(block), dtype=np.float32, ndmin=2)
        if coeff.shape[1] != 13 or not np.isfinite(coeff).all():
            raise ValueError(f"Invalid MFCC frame in {name}, block {index+1}")
        if len(coeff) >= WINDOW:
            start = (len(coeff)-WINDOW) // 2
            windows.append(coeff[start:start+WINDOW, 1:13])
            labels.append(index // per_digit)
    kept = np.bincount(labels, minlength=10)
    metadata = {"split": split, "source_file": name, "source_url": f"{SOURCE}/{name}", "sha256": digest,
                "source_bytes": len(data), "source_count": len(blocks), "eligible_count": len(windows),
                "excluded_count": len(blocks) - len(windows), "source_per_digit": [per_digit]*10,
                "eligible_per_digit": kept.tolist(), "excluded_per_digit": (per_digit-kept).tolist(),
                "window_frames": WINDOW, "coefficient_indices": list(range(1, 13))}
    return torch.from_numpy(np.stack(windows)), torch.tensor(labels, dtype=torch.int64), metadata


def record_training_source():
    x, y, training = load_windows("train")
    verified = 0
    with (CACHE / training["source_file"]).open(encoding="ascii") as lines:
        groups = itertools.groupby(lines, key=lambda row: bool(row.strip()))
        for index, (_, rows) in enumerate(group for group in groups if group[0]):
            frames = list(rows)
            if len(frames) >= WINDOW:
                mid = (len(frames) - WINDOW) // 2
                direct = np.asarray([list(map(float, s.split()[1:13])) for s in frames[mid:mid+WINDOW]], dtype=np.float32)
                if y[verified].item() != index // 660 or not np.array_equal(direct, x[verified].numpy()):
                    raise ValueError(f"Independent midpoint crop differs for training source block {index}")
                verified += 1
    if verified != len(x):
        raise ValueError("Independent source block count differs")
    name, _, digest = RELEASE["test"]
    held_bytes = source_bytes(name, digest)
    record = {"citation": "Bedda, M. and Hammami, N. (2008). Spoken Arabic Digit. UCI Machine Learning Repository. DOI 10.24432/C52C9Q.",
              "license": "CC BY 4.0", "license_url": "https://creativecommons.org/licenses/by/4.0/",
              "landing_page": "https://archive.ics.uci.edu/dataset/195/spoken+arabic+digit",
              "authors_format": f"{SOURCE}/documentation.html",
              "official_speakers_train_test": [66, 22], "training": training,
              "held_file_acquisition_only": {"source_file": name, "source_url": f"{SOURCE}/{name}", "sha256": digest,
                                             "bytes": len(held_bytes)},
              "training_window_tensor_sha256": hashlib.sha256(x.numpy().tobytes()).hexdigest(),
              "training_eligible_digit_labels_sha256": hashlib.sha256(y.numpy().tobytes()).hexdigest(),
              "streaming_parser_independent_exact_crop_and_label_checks_train": verified,
              "order": "Original file block index determines digit prior to excluding short utterances.",
              "speaker_ids": "The release documentation guarantees disjoint subsets; no individual speaker ID is inferred."}
    METADATA.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(training)


if __name__ == "__main__":
    record_training_source()
