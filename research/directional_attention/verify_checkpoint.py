import hashlib
import json
import zipfile
from pathlib import Path

import torch

from research.directional_attention.cifar import fresh_ids
from src.candidates.directional_tiles import DirectionalTiles


ROOT=Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT/name).read_text(encoding="utf-8"))


def sha(content):
    return hashlib.sha256(content).hexdigest()


def archives():
    prospective=read("cifar_results.json")
    development=read("contrast_development.json")
    old,fresh=fresh_ids()
    assert len(fresh)==1024 and not torch.isin(old,fresh).any()
    assert sha(fresh.numpy().tobytes())==prospective["held"]["ids_sha256"]
    assert sha((ROOT/"cifar_calibration.json").read_bytes())==prospective["calibration_sha256"]
    bundles=(("cifar_fitted_weights.zip",prospective["seal_sha256"],20),
             ("contrast_weights.zip",development["signed_seal"],8))
    for name,digest,count in bundles:
        path=ROOT/name
        assert sha(path.read_bytes())==digest
        with zipfile.ZipFile(path) as bundle:
            manifest=json.loads(bundle.read("manifest.json"))
            assert len(manifest["runs"])==count
            for entry in manifest["runs"]:
                assert sha(bundle.read(entry["weight_name"]))==entry["weight_sha256"]
    assert sha((ROOT/"cifar_fitted_weights.zip").read_bytes())==development["main_seal"]
    assert development["development_only"]


def evidence():
    checks=read("checks.json")
    assert max(r["full_logdet"] for r in checks["ambient"])<1e-10
    assert max(r["full_logdet"] for r in read("contrast_oracle.json")["ambient"])<1e-10
    assert max(r["fp64_replay_error"] for r in read("mean_replay.json"))<1e-5
    results=read("retrieval_results.json")
    for seed in (330,552):
        for objective in ("paired","likelihood"):
            comparison={r["arm"]:r["evaluation"]["8"] for r in results if r["objective"]==objective and r["seed"]==seed}
            for metric in ("forward","inverse","address_response","conditional_kl"):
                assert comparison["directional_dense"][metric]<comparison["gram_dense"][metric]
    fresh=read("cifar_results.json")["runs"]
    development=read("contrast_development.json")["runs"]
    for seed in (612,483):
        direction={r["arm"]:r for r in fresh if r["seed"]==seed and r["steps"]==900}
        assert direction["directional_dense"]["nll"]>direction["gram_dense"]["nll"]
        assert direction["directional_dense"]["nll"]>direction["directional_static"]["nll"]
        cuts=direction["directional_dense"]["routing"]["scores"]
        assert sum(r["above_005"]>=8 for r in cuts)>=len(cuts)//2
        signed={r["arm"]:r["nll"] for r in development if r["seed"]==seed and r["steps"]==900}
        assert signed["signed_dense"]>signed["signed_static"]>signed["gram_dense"]


@torch.no_grad()
def current():
    torch.manual_seed(5209)
    torch.set_num_threads(1)
    for length in (1,2,7,13,16):
        context=torch.randn(2,length,4,dtype=torch.float64)
        x,y=torch.randn(2,2,length,12,dtype=torch.float64)
        for signed in (False,True):
            layer=DirectionalTiles(4,12,radix=4,signed_steps=signed).double()
            if signed:
                layer.strength.fill_(-4)
            for inverse,state in ((False,x),(True,y)):
                a,ld=layer(context,state,inverse)
                b,ild=layer(context,a,not inverse)
                assert (b-state).abs().max()<1e-10
                assert (ld+ild).abs().max()<1e-10


if __name__=="__main__":
    archives()
    evidence()
    current()
    print("Both checkpoint archives, split isolation, recorded comparisons and current inverses passed.")
