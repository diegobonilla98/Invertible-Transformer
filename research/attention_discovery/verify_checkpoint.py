import ast
import hashlib
import json
import re
import zipfile
from pathlib import Path
from urllib.parse import unquote

import torch

from src.candidates.headwise_tiles import HeadwiseTiles


ROOT=Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT/name).read_text(encoding="utf-8"))


def check_files():
    for path in ROOT.glob("*.py"):
        ast.parse(path.read_text(encoding="utf-8"),filename=str(path))
    for path in ROOT.glob("*.md"):
        for target in re.findall(r"\[[^\]\n]+\]\(([^)\n]+)\)",path.read_text(encoding="utf-8")):
            target=unquote(target.split("#",1)[0].strip("<>"))
            if target and "://" not in target:
                assert (path.parent/target).is_file(),(path,target)
    with zipfile.ZipFile(ROOT/"cifar_weights.zip") as packed:
        for name,count in (("cifar",12),("cifar_headwise",8)):
            data=packed.read(f"{name}_seal.json")
            seal=json.loads(data)
            result=read(f"{name}_results.json")
            assert hashlib.sha256(data).hexdigest()==result["seal_sha256"]
            assert hashlib.sha256((ROOT/f"{name}_protocol.md").read_bytes()).hexdigest()==seal["protocol_sha256"]
            assert len(seal["runs"])==len(result["fits"])==count


def check_evidence():
    exact=read("checks.json")
    assert max(r["logdet"] for r in exact["ambient"])<1e-10
    assert [r["above_005"] for r in exact["witness"]]==[3,48]
    original=read("cifar_results.json")["fits"]
    wide=read("cifar_headwise_results.json")["fits"]
    for seed in (612,483):
        for budget in ("updates","time"):
            comparison=next(r for r in original if (r["seed"],r["budget"],r["arm"])==(seed,budget,"coupling"))
            candidate=next(r for r in wide if (r["seed"],r["budget"],r["arm"])==(seed,budget,"dynamic"))
            assert (candidate["mean"]<comparison["mean"])==(budget=="updates")
    assert max(r["archive_error"] for r in read("cifar_replay.json"))<1e-6
    for archive in ("tiled_results.json","headwise_results.json"):
        rows=read(archive)
        for seed in (330,552):
            for objective,metric in (("likelihood","exact_excess_nats_coordinate"),("paired","forward")):
                ordered=[r["evaluation"]["8"][metric] for r in rows if r["seed"]==seed and r["objective"]==objective]
                assert len(ordered)==2 and ordered[0]<ordered[1]


@torch.no_grad()
def check_current():
    torch.manual_seed(3460)
    torch.set_num_threads(1)
    for length in (1,2,3,7,13,16,33):
        a=torch.randn(2,length,4,dtype=torch.float64)
        x,y=torch.randn(2,2,length,12,dtype=torch.float64)
        dense=HeadwiseTiles(4,12).double()
        fast=HeadwiseTiles(4,12,analytic=True).double()
        fast.load_state_dict(dense.state_dict())
        for state,inverse in ((x,False),(y,True)):
            first,ld=fast(a,state,inverse)
            second,rd=dense(a,state,inverse)
            back,bd=fast(a,first,not inverse)
            assert (first-second).abs().max()<1e-11
            assert (ld-rd).abs().max()<1e-10
            assert (back-state).abs().max()<1e-11
            assert (ld+bd).abs().max()<1e-10


if __name__=="__main__":
    check_files()
    check_evidence()
    check_current()
    print("Both weight seals, recorded decisions and two-sided closed-form checks passed.")
