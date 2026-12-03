import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parents[1]/"tmp"/"generative_flow"
PYRAMID="cifar_gram_d18_s612_logit_pyramid_jitter_calibration"
CASES=tuple((PYRAMID,step) for step in (500,1500,3000,5000))+(
    ("cifar_gram_d12_s612_logit_dct_energy_fork",5000),("cifar_coupling_d12_s612_logit_dct",10000))
SIDE=32
GAP=2
ZOOM=2
GRID_SIDE=8


def images(path):
    with Image.open(path) as grid:
        pixels=np.array(grid)[::ZOOM,::ZOOM]
    pitch=SIDE+GAP
    extent=GRID_SIDE*pitch-GAP
    if pixels.shape!=(extent,extent,3):
        raise ValueError(f"Unexpected RGB grid size for {path}.")
    offsets=range(0,GRID_SIDE*pitch,pitch)
    return np.stack([pixels[row:row+SIDE,col:col+SIDE] for row in offsets for col in offsets]).astype(np.float64)/256


def edge_profile(pixels):
    jump=np.diff(pixels,axis=2)**2
    result={}
    for stride in (2,4,8):
        border=np.arange(1,SIDE)%stride==0
        boundary_rms=float(np.sqrt(jump[:,:,border].mean()))
        interior_rms=float(np.sqrt(jump[:,:,~border].mean()))
        result[str(stride)]=dict(boundary_rms=boundary_rms,interior_rms=interior_rms,ratio=boundary_rms/interior_rms)
    return result


def main():
    result={}
    for run,step in CASES:
        path=RUNS/run/"samples"/f"{step:06d}_fixed.png"
        if not path.exists():
            continue
        result[f"{run}/{step:06d}"]=dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                         horizontal=edge_profile(images(path)))
    report=dict(count=GRID_SIDE**2,seed=550702,quantization="floor to uint8",results=result)
    (ROOT/"cifar_pyramid_early_seams.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print(report,flush=True)


if __name__=="__main__":
    main()
