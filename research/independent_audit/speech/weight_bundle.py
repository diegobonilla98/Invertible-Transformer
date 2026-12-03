import hashlib
import io
import json
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT/"weights.zip"
WEIGHTS = ROOT/"weights"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def run():
    if not (ROOT/"train_seal.json").is_file():
        raise FileNotFoundError("The training seal must exist before packing fitted weights.")
    if ARCHIVE.exists():
        with zipfile.ZipFile(ARCHIVE) as bundle:
            manifest = json.loads(bundle.read("sha256.json"))
            WEIGHTS.mkdir(exist_ok=True)
            for name,expected in manifest.items():
                if Path(name).name!=name or not name.endswith(".pt"):
                    raise ValueError(f"Unexpected tensor filename {name}")
                data = bundle.read(name)
                target = WEIGHTS/name
                if digest(data)!=expected or (target.exists() and digest(target.read_bytes())!=expected):
                    raise ValueError(f"Checkpoint hash mismatch for {name}")
                if not target.exists():
                    target.write_bytes(data)
    else:
        paths = sorted(WEIGHTS.glob("*.pt"))
        if len(paths)!=13:
            raise ValueError("Expected 12 sealed fitted models and one calibration file.")
        sealed = (ROOT/"train_seal.json").read_text(encoding="utf-8")
        manifest = {p.name:digest(p.read_bytes()) for p in paths}
        if not all(expected in sealed for expected in manifest.values()):
            raise ValueError("A local weight does not match the pre-evaluation seal.")
        output = io.BytesIO()
        with zipfile.ZipFile(output,"w",compression=zipfile.ZIP_DEFLATED) as bundle:
            for path in paths:
                bundle.writestr(path.name,path.read_bytes())
            bundle.writestr("sha256.json",json.dumps(manifest,sort_keys=True))
        ARCHIVE.write_bytes(output.getvalue())
    print(f"Verified {len(manifest)} tensor files.")


if __name__=="__main__":
    run()
