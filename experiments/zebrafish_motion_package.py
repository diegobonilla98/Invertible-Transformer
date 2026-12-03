import hashlib
import json
import tempfile
import zipfile
from pathlib import Path

import torch

from experiments import zebrafish_motion_capacity as capacity
from experiments import zebrafish_motion_data as data
from experiments import zebrafish_motion_fit as fit
from experiments import zebrafish_motion_release as release
from experiments.noaa_coherent_prospective_package import _checked_name, _write


ZIP = fit.OUTPUT / "portable_fits.zip"
RECEIPT = fit.OUTPUT / "portable_fits_manifest.json"


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def main():
    torch.set_num_threads(1)
    if ZIP.exists():
        raise FileExistsError(ZIP)
    primary, first_hash, _ = release.verify_lock()
    extra, second_hash = capacity.verify_lock()
    paths = [fit.OUTPUT / path for path in primary["checkpoints"]]
    paths.extend(capacity.ROOT / path for path in extra["checkpoints"])
    paths.extend((fit.OUTPUT / "calibration.pt", data.MANIFEST,
                  fit.OUTPUT / "common_fits.json", fit.OUTPUT / "identity_audit.json",
                  fit.OUTPUT / "lock.json", fit.OUTPUT / "runs.jsonl", fit.OUTPUT / "config.json",
                  capacity.ROOT / "lock.json", capacity.ROOT / "runs.jsonl", capacity.ROOT / "config.json"))
    content = {path.relative_to(fit.ROOT).as_posix(): path.read_bytes() for path in paths}
    checks = {name: {"sha256": digest(blob), "bytes": len(blob)} for name, blob in sorted(content.items())}
    manifest = {"primary_lock_sha256_lf": first_hash, "capacity_lock_sha256_lf": second_hash,
                "format": "repository-root-relative ZIP with original model/checkpoint bytes",
                "checkpoint_files": sum(name.endswith(".pt") for name in content), "payload": checks}
    receipt_name = RECEIPT.relative_to(fit.ROOT).as_posix()
    files = content | {receipt_name: (json.dumps(manifest, indent=2, allow_nan=False) + "\n").encode("utf-8")}
    with tempfile.TemporaryDirectory(prefix="verified-fish-flow-models-") as folder:
        temporary = Path(folder)
        first, second = temporary / "original.zip", temporary / "second.zip"
        _write(first, files)
        _write(second, files)
        if first.read_bytes() != second.read_bytes():
            raise ValueError("the archive is not reproducible")
        with zipfile.ZipFile(first) as stored:
            if len(stored.namelist()) != len(files) or set(stored.namelist()) != set(files):
                raise ValueError("archive names disagree with the manifest")
            for name in stored.namelist():
                relative = _checked_name(name)
                extraction = temporary / "recreated" / relative
                extraction.parent.mkdir(parents=True, exist_ok=True)
                extraction.write_bytes(stored.read(name))
                if extraction.read_bytes() != files[name]:
                    raise ValueError(f"{name} changed after extraction")
                if extraction.suffix == ".pt" and not isinstance(torch.load(extraction, map_location="cpu", weights_only=True), dict):
                    raise ValueError(f"{name} is not a portable state mapping")
        with ZIP.open("xb") as file:
            file.write(first.read_bytes())
    print(json.dumps({"zip": ZIP.relative_to(fit.ROOT).as_posix(), "sha256": digest(ZIP.read_bytes()),
                      "checkpoints": manifest["checkpoint_files"], "bytes": ZIP.stat().st_size}, indent=2))


if __name__ == "__main__":
    main()
