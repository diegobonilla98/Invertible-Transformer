import ast
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import unquote

import torch

from research.independent_audit.digit_pilot import DigitFlow
from src.candidates.addressed_matern import AddressedMatern
from src.candidates.attention_kernel import bounded_attention
from src.candidates.isolated_pair import IsolatedPairFlow
from src.candidates.signed_fibre_transport import hyperbolic_scaling
from src.candidates.stable_slot_transport import StableSlotFlow


ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT/name).read_text(encoding="utf-8"))


def check_files():
    for path in ROOT.rglob("*.py"):
        ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    for path in ROOT.rglob("*.json"):
        read(path.relative_to(ROOT))
    for path in ROOT.rglob("*.md"):
        for target in re.findall(r"\[[^\]\n]+\]\(([^)\n]+)\)",path.read_text(encoding="utf-8")):
            target = unquote(target.split("#",1)[0].strip("<>"))
            if target and "://" not in target:
                assert (path.parent/target).exists(), (path,target)
    archived = ROOT/"digit_results.json"
    canonical = archived.read_text(encoding="utf-8").encode("utf-8")
    assert hashlib.sha256(canonical).hexdigest()=="1a3edcc303c3bbfe255872a4a01dd857b44b215e08758b5f253ad02ca75a1fd0"


def check_evidence():
    routing = read("implementation/trained_routing.json")
    assert routing["development_windows"]==9315 and abs(routing["mean_frozen_minus_native"])<1e-6
    runs = read("digit_results.json")["runs"]
    for seed in (317,719):
        for budget in ("updates","time"):
            scores = {r["model"]:r["nats_pixel"] for r in runs if r["seed"]==seed and r["budget"]==budget}
            assert scores["coupling"]<scores["matern"]<scores["constant"]<scores["shell"]
    for run in read("slot_digit_results.json")["runs"]:
        assert run["parameters"]==251
    assert max(r["ambient_ld"] for r in read("matern_checks.json")["ambient"])<1e-10
    multi = read("multihead_results.json")["fits"]
    assert max(row["length7"]["forward"] for row in multi if row["heads"]==2)<1e-7
    assert min(row["length7"]["forward"] for row in multi if row["heads"]==1)>0.4
    assert all(r["finite"] for r in read("signed_precision.json")["scalar"])
    assert len(read("proofs/lean_replay.json")["checks"])==9
    speech = read("speech/results.json")
    assert not speech["primary_pass"] and speech["test_source"]["eligible_count"]==2198
    for key,fit in speech["fits"].items():
        if "__isolated__" in key:
            assert all(block["positive_edges"]==0 for block in fit["route_counts"])
            assert fit["fixed_bypass_minus_full"]["mean"]==0
    assert all(contrast["isolated_minus_coupling"]["mean"]>0 for contrast in speech["paired_contrasts"].values())
    seal = (ROOT/"speech/train_seal.json").read_bytes()
    assert hashlib.sha256(seal).hexdigest()==speech["seal_sha256"]
    assert read("retrieval/isolation_trained_flow_results.json")["archived_180_and_240_metrics_exact_replay_all_seeds"]


def check_current_operators():
    torch.manual_seed(4320)
    torch.set_num_threads(1)
    for model in (AddressedMatern(8).double(),StableSlotFlow(8).double(),IsolatedPairFlow(2,2).double(),DigitFlow("matern").double()):
        tokens = 8 if isinstance(model,DigitFlow) else 17
        x,y = torch.randn(2,1,tokens,8,dtype=torch.float64)
        settings = {"ordered":True} if isinstance(model,AddressedMatern) else {}
        for state,inverse in ((x,False),(y,True)):
            transformed,ld = model(state,inverse=inverse,**settings)
            result,ild = model(transformed,inverse=not inverse,**settings)
            assert torch.allclose(state,result,atol=2e-12,rtol=0)
            assert (ld+ild).abs().max()<1e-10
    for nq,nk in ((2,7),(7,2)):
        q = torch.zeros(1,nq,3)
        k = torch.zeros(1,nk,3)
        result = bounded_attention(q,k,torch.ones(1,nk,4),"linear")
        assert torch.allclose(result,torch.ones_like(result))
    x = torch.tensor([12,14,16],dtype=torch.float16)
    y,ld = hyperbolic_scaling(x,torch.full_like(x,0.5))
    assert torch.isfinite(y+ld).all()


if __name__=="__main__":
    check_files()
    check_evidence()
    check_current_operators()
    print("Checkpoint files, archived comparisons and current two-sided operators passed.")
