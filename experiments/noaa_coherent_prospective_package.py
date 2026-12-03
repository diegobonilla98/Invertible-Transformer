import hashlib
import json
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

import torch

from experiments import noaa_coherent_prospective_fit as fit
from experiments import noaa_monomial_placement as placement
from experiments import stage_e_monomial_noaa as historical


ROOT = fit.ROOT
OUTPUT = fit.OUTPUT / "prospective_checkpoints_portable.zip"
MANIFEST = (fit.OUTPUT.relative_to(ROOT) / "portable_checkpoint_manifest.json").as_posix()


def _read(path):
    return json.loads(path.read_bytes())


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _canonical(path):
    return path.read_bytes().replace(b"\r\n", b"\n")


def _checked_name(name):
    relative = PurePosixPath(name)
    if relative.is_absolute() or "\\" in name or ":" in name or ".." in relative.parts or relative.as_posix() != name:
        raise ValueError(f"unsafe repository-relative archive member {name!r}")
    return relative


def _selected_payload():
    latest = fit.OUTPUT / "lock.json"
    intermediate = placement.OUTPUT / "lock.json"
    legacy = historical.OUTPUT / "lock.json"
    current, parent, original = (_read(path) for path in (latest, intermediate, legacy))
    tracked = historical.command("show", "HEAD:" + latest.relative_to(ROOT).as_posix())
    if tracked != _canonical(latest):
        raise ValueError("the prospective checkpoint lock must be committed before packaging")
    settings = _read(fit.OUTPUT / "config.json")
    if current["settings"] != settings:
        raise ValueError("the locked fit and its configuration disagree")
    if settings["parent_lock_sha256"] != _sha256(_canonical(intermediate)):
        raise ValueError("the prospective parent checkpoint receipt changed")
    if parent["settings"]["locked_parent"] != _sha256(_canonical(legacy)):
        raise ValueError("the placement parent checkpoint receipt changed")

    ledger = fit.rows()
    declared = {(row["budget"], row["name"], row["seed"]): row for row in ledger}
    if len(ledger) != len(declared) or set(declared) != fit.expected_keys():
        raise ValueError("the complete prospective fit ledger is required")
    names = {"/".join(map(str, key)): row["local_checkpoint"] for key, row in declared.items()}
    hashes = {row["local_checkpoint"]: row["checkpoint_sha256"] for row in ledger}
    if current["updates_name_seed"] != names or current["checkpoints"] != hashes:
        raise ValueError("the registered prospective checkpoints differ from the ledger")

    checkpoints = {}
    for location, receipt in ((fit.OUTPUT, current), (placement.OUTPUT, parent), (historical.OUTPUT, original)):
        for name, expected in receipt["checkpoints"].items():
            path = location / _checked_name(name)
            if path.resolve().parent != location.resolve() or path.suffix != ".pt":
                raise ValueError(f"invalid frozen checkpoint path {path.name}")
            checkpoints[path] = expected
    checkpoints[historical.OUTPUT / "calibration.pt"] = original["calibration"]
    for receipt in (settings, parent["settings"]):
        for name, hash_value in receipt["downstream_sha256"].items():
            if checkpoints[historical.OUTPUT / name] != hash_value:
                raise ValueError(f"the inherited effective checkpoint is inconsistent: {name}")

    payload = {}
    for path, digest in checkpoints.items():
        contents = path.read_bytes()
        if _sha256(contents) != digest:
            raise ValueError(f"frozen numerical artifact changed: {path.name}")
        payload[_checked_name(path.relative_to(ROOT).as_posix()).as_posix()] = contents
    for path in (latest, intermediate, legacy, fit.OUTPUT / "config.json", fit.OUTPUT / "runs.jsonl"):
        payload[_checked_name(path.relative_to(ROOT).as_posix()).as_posix()] = path.read_bytes()
    return payload, current


def _manifest(payload, lock):
    return {"format": "repository-root-relative ZIP with unmodified checkpoint bytes",
            "source_commit": lock["source_commit"],
            "prospective_lock_sha256_lf": _sha256(_canonical(fit.OUTPUT / "lock.json")),
            "payload_bytes": sum(len(value) for value in payload.values()),
            "checkpoint_files": sum(name.endswith(".pt") for name in payload),
            "scope": "Fitted numerical model weights, parent shape calibration, checkpoint locks and fit results. No wind archives.",
            "installation": "Extract the payload paths at the FIT repository root for the named source commit.",
            "payload": {name: {"sha256": _sha256(blob), "bytes": len(blob)} for name, blob in sorted(payload.items())}}


def _write(path, payload):
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_STORED) as archive:
        for name, blob in sorted(payload.items()):
            entry = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, blob)


def _verify(archive_path, destination, manifest):
    with zipfile.ZipFile(archive_path) as archive:
        required = set(manifest["payload"]) | {MANIFEST}
        names = archive.namelist()
        if set(names) != required or len(names) != len(required):
            raise ValueError("the package is missing a payload or contains a duplicate")
        for name in names:
            relative = _checked_name(name)
            path = destination.joinpath(*relative.parts)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archive.read(name))
        receipt = _read(destination / MANIFEST)
        if receipt != manifest:
            raise ValueError("the package manifest changed through extraction")
    for name, expected in manifest["payload"].items():
        extracted = destination / name
        original = ROOT / name
        checked = extracted.read_bytes()
        if checked != original.read_bytes() or len(checked) != expected["bytes"] or _sha256(checked) != expected["sha256"]:
            raise ValueError(f"portable bytes failed independent extraction: {name}")
        if extracted.suffix == ".pt" and not isinstance(torch.load(extracted, map_location="cpu", weights_only=True), dict):
            raise ValueError(f"extracted checkpoint does not contain a portable state mapping: {name}")


def main():
    torch.set_num_threads(1)
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    payload, lock = _selected_payload()
    manifest = _manifest(payload, lock)
    full = payload | {MANIFEST: (json.dumps(manifest, indent=2, allow_nan=False) + "\n").encode("utf-8")}
    with tempfile.TemporaryDirectory(prefix="coherent-checkpoints-portable-") as directory:
        temporary = Path(directory)
        first, second = temporary / "original.zip", temporary / "independent.zip"
        _write(first, full)
        _write(second, full)
        archive = first.read_bytes()
        checksum = _sha256(archive)
        if archive != second.read_bytes():
            raise ValueError("rebuilding the same checkpoint package produced different bytes")
        _verify(first, temporary / "extracted", manifest)
        with OUTPUT.open("xb") as file:
            file.write(archive)
    print(json.dumps({"zip": OUTPUT.relative_to(ROOT).as_posix(), "sha256": checksum,
                      "checkpoint_files": manifest["checkpoint_files"], "bytes": len(archive)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
