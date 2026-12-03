import hashlib
import json
import zipfile
from pathlib import Path


ROOT=Path(__file__).resolve().parent
BUNDLE=ROOT/"cifar_weights.zip"
MODELS=("cifar","cifar_headwise")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify(name,data):
    result=json.loads((ROOT/f"{name}_results.json").read_text(encoding="utf-8"))
    if digest(data)!=result["seal_sha256"]:
        raise ValueError(f"{name} fitted weights differ from their evaluation seal.")


def run():
    if BUNDLE.exists():
        with zipfile.ZipFile(BUNDLE) as bundle:
            for name in MODELS:
                weights=bundle.read(f"{name}_seal.json")
                verify(name,weights)
                target=ROOT/f"{name}_seal.json"
                if target.exists():
                    verify(name,target.read_bytes())
                else:
                    target.write_bytes(weights)
    else:
        weights={name:(ROOT/f"{name}_seal.json").read_bytes() for name in MODELS}
        for name,data in weights.items():
            verify(name,data)
        with zipfile.ZipFile(BUNDLE,"w",compression=zipfile.ZIP_DEFLATED) as bundle:
            for name,data in weights.items():
                bundle.writestr(f"{name}_seal.json",data)
    print("Both fitted-weight seals verified.")


if __name__=="__main__":
    run()
