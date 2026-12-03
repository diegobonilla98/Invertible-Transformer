import json
from pathlib import Path

import matplotlib
import torch

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from research.generative_flow.data import partitions,source
from research.generative_flow.interface import ENDPOINT_CORRECTION_BPD
from research.generative_flow.model import bits_per_dimension
from research.generative_flow.samples import grid,random_latents
from research.generative_flow.train import RUNS,noise_like,restore_model


ROOT=Path(__file__).resolve().parent
RECORD=ROOT/"milestones.json"
CURVES=RUNS/"validation_curves.png"
BASELINES=RUNS/"calibration"
CHECK_SAMPLE_COUNT=512
VISUAL_STAT_COUNT=256
RUN_CALIBRATION=True
REFERENCE_UPDATES={"cifar":5000,"mnist":2000}
DEVICE="cuda"


def publishable_metrics():
    rows=[]
    for path in sorted(RUNS.glob("*/metrics.json")):
        if path.parent.name=="mnist_gram_d6_s612":
            continue
        history=json.loads(path.read_text(encoding="utf-8"))
        for row in history:
            for name in ("training_bpd","validation_bpd"):
                if name in row:
                    row[name]+=ENDPOINT_CORRECTION_BPD
        rows.append(dict(run=path.parent.name,history=history))
    return rows


@torch.no_grad()
def baseline(model,images,path):
    rng=torch.Generator().manual_seed(486191)
    scores=[]
    for pixels in images[:CHECK_SAMPLE_COUNT].split(32):
        x=noise_like(pixels,rng,model.mean.device)
        z,ld=model.preprocess(x)
        if model.pyramid is not None:
            prior,pyramid_ld=model.pyramid.encode(model.unpack_patches(z),use_blocks=False)
            z,ld=prior.reshape_as(z),ld+pyramid_ld
        scores.append(bits_per_dimension(z,ld).cpu())
    latent=random_latents(64,model,550702)
    images=[]
    for z in latent.split(16):
        if model.pyramid is not None:
            pixels,_=model.pyramid.decode(z.flatten(1),use_blocks=False)
            z=model.pack_patches(pixels)
        images.append(model.unpreprocess(z)[0])
    grid(torch.cat(images),path)
    return float(torch.cat(scores).mean())+ENDPOINT_CORRECTION_BPD


@torch.no_grad()
def value_cut(model,image):
    x,_=model.preprocess(image)
    if model.pyramid is None:
        x=x[...,model.permutation[0]]
        block=model.blocks[0]
        pos=model.pos
    else:
        stage=model.pyramid.stages[0]
        coordinates=model.pyramid.calibration_features(model.unpack_patches(x))[0]
        x=((coordinates-stage.mean)/stage.std)[...,stage.order[0]]
        block=stage.blocks[0]
        pos=stage.position
    if not hasattr(block,"transport"):
        return None
    raw,value=x.split((block.address,x.size(-1)-block.address),-1)
    statistic=raw+.3*block.chart(value).tanh()
    if model.config.arm=="static":
        statistic=torch.zeros_like(statistic)
    context=torch.cat((statistic,pos.expand(len(x),-1,-1)),-1)
    width=value.size(-1)
    tokens=x.size(1)
    basis=torch.zeros(width,tokens,width,device=x.device,dtype=x.dtype)
    basis[:,-1]=torch.eye(width,device=x.device,dtype=x.dtype)
    operators=[]
    for s in context.split(1):
        response=torch.cat([block.transport(s.expand(len(batch),-1,-1),batch)[0][:,:tokens//2] for batch in basis.split(24)])
        operators.append(response.flatten(1))
    raw=[]
    changed=[]
    for a,b in zip(operators,operators[-1:]+operators[:-1]):
        raw.append(torch.linalg.svdvals(a))
        changed.append(torch.linalg.svdvals(a-b))
    return dict(raw_median=float(torch.stack(raw)[:,0].median()),difference_median=float(torch.stack(changed)[:,0].median()),
                count_above_005=float((torch.stack(raw)>.05).sum(1).float().median()))


def image_statistics(raw):
    pixels=raw.float().clamp(0,255)/255
    flattened=pixels.permute(1,0,2,3).flatten(1)
    color=torch.corrcoef(flattened) if flattened.size(0)>1 else None
    return dict(rgb_correlation=color.tolist() if color is not None else None,
                near_black_fraction=float((pixels<.02).float().mean()),
                near_white_fraction=float((pixels>.98).float().mean()),
                horizontal_rmse=float((pixels[...,1:]-pixels[...,:-1]).square().mean().sqrt()),
                vertical_rmse=float((pixels[...,1:,:]-pixels[...,:-1,:]).square().mean().sqrt()))


@torch.no_grad()
def early_visual_stats(model,real):
    latents=random_latents(VISUAL_STAT_COUNT,model,941842)
    generated=torch.cat([model.decode(chunk)[0].cpu() for chunk in latents.split(16)])
    return dict(seed=941842,count=VISUAL_STAT_COUNT,generated=image_statistics(generated),
                real_validation=image_statistics(real[:VISUAL_STAT_COUNT]))


@torch.no_grad()
def independent_diagnostics(rows):
    result={}
    BASELINES.mkdir(parents=True,exist_ok=True)
    for dataset in ("mnist","cifar"):
        relevant=[row for row in rows if row["run"].startswith(dataset+"_")]
        if not relevant:
            continue
        images,_=source(dataset)
        held=images[partitions(dataset)["validation"]]
        seen={}
        for row in relevant:
            milestones=[r for r in row["history"] if "validation_bpd" in r]
            if not milestones:
                continue
            latest=milestones[-1]["step"]
            steps={latest} | {r["step"] for r in milestones if r["step"]==REFERENCE_UPDATES[dataset]}
            for step in sorted(steps):
                model_path=RUNS/row["run"]/f"{step:06d}.pt"
                model,saved=restore_model(model_path,DEVICE)
                layout="pyramid" if model.config.pyramid else ("spatial" if model.config.spatial_tokens else "global")
                calibration="jitter" if saved["run"].get("jitter_calibration",False) else "midpoint"
                kind=f"{model.config.preprocessing}_{layout}_{calibration}"
                if kind not in seen:
                    name=f"{dataset}_{kind}_fixed.png"
                    seen[kind]=baseline(model,held,BASELINES/name)
                cut=value_cut(model,noise_like(held[:8],torch.Generator().manual_seed(1943),DEVICE))
                name=row["run"] if step==latest else f"{row['run']}_{step:06d}"
                result[name]=dict(shared_calibration_bpd=seen[kind],calibration_samples=CHECK_SAMPLE_COUNT,
                                  signed_value_cut=cut,update=step,visual_statistics=early_visual_stats(model,held))
    return result


def plots(rows):
    figure,panels=plt.subplots(1,2,figsize=(11,4.2),layout="constrained")
    for dataset,axis in zip(("mnist","cifar"),panels):
        for entry in rows:
            if not entry["run"].startswith(dataset+"_"):
                continue
            values=[r for r in entry["history"] if "validation_bpd" in r]
            if values:
                line=axis.plot([r["step"] for r in values],[r["validation_bpd"] for r in values],
                               marker="o",label=entry["run"].removeprefix(dataset+"_"))[0]
                train=[r for r in entry["history"] if "training_bpd" in r]
                axis.plot([r["step"] for r in train],[r["training_bpd"] for r in train],color=line.get_color(),lw=.8,alpha=.3)
        axis.set(xlabel="Optimizer updates",ylabel="Bits per dimension",title=dataset.upper())
        axis.grid(alpha=.22)
        if axis.get_legend_handles_labels()[0]:
            axis.legend(fontsize=7)
    figure.savefig(CURVES,dpi=160)
    plt.close(figure)


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    rows=publishable_metrics()
    plots(rows)
    validation=independent_diagnostics(rows) if RUN_CALIBRATION else {}
    RECORD.write_text(json.dumps(dict(dequantization_endpoint_correction_bpd=ENDPOINT_CORRECTION_BPD,
                runs=rows,diagnostics=validation),indent=2,allow_nan=False),encoding="utf-8")
    print([(row["run"],[(r["step"],round(r["validation_bpd"],5)) for r in row["history"] if "validation_bpd" in r]) for row in rows])


if __name__=="__main__":
    main()
