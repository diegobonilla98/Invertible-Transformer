import hashlib
import json
import math
from dataclasses import asdict,dataclass
from pathlib import Path

import torch

from research.generative_flow.data import id_digest,partitions,source
from research.generative_flow.model import ImageGenerator,ModelConfig,bits_per_dimension,parameter_count
from research.generative_flow.samples import random_latents,write_samples


ROOT=Path(__file__).resolve().parents[2]
RUNS=ROOT/"tmp"/"generative_flow"
DEVICE="cuda"
MNIST_STEPS=1500
CIFAR_STEPS=5000
MNIST_DEPTH=6
CIFAR_DEPTH=12
CIFAR_ORDER=("gram","directional","coupling")
USE_MNIST=True
USE_CIFAR=False


@dataclass(frozen=True)
class Run:
    model: ModelConfig
    updates: int
    batch: int
    milestones: tuple
    learning_rate: float=.0015
    decay_horizon: int=25000
    parent: str = ""
    jitter_calibration: bool = False

    @property
    def name(self):
        name=f"{self.model.dataset}_{self.model.arm}_d{self.model.depth}_s{self.model.seed}_{self.model.preprocessing}"
        architecture="_energy" if self.model.energy_scale else ""
        if self.model.spatial_tokens:
            architecture+="_spatial"
        if self.model.coarse_frequency_reblock:
            architecture+="_coarse_frequency_reblock"
        if self.model.pyramid:
            architecture+="_pyramid"
        if self.model.coarse_reblock:
            architecture+="_coarse_reblock"
        if self.model.coarse_affine:
            architecture+="_coarse_affine"
            if self.model.coarse_affine_bands!=1:
                architecture+=f"_bands{self.model.coarse_affine_bands}"
        if self.model.coarse_directional:
            architecture+=f"_coarse_directional_{self.model.coarse_directional}"
        if self.model.coarse_joint:
            architecture+=f"_coarse_joint_{self.model.coarse_joint}"
        if self.model.band_fusion:
            architecture+=f"_band_fusion_{self.model.band_fusion}"
        if self.model.band_rotation:
            architecture+=f"_band_rotation_{self.model.band_rotation}"
        if self.model.coarse_band_attention:
            architecture+=f"_coarse_band_attention_{self.model.coarse_band_attention}_d{self.model.coarse_band_attention_depth}"
        if self.model.coarse_band_orientation:
            architecture+=f"_coarse_band_orientation_{self.model.coarse_band_orientation}"
        if self.model.coarse_read_width:
            mode="local" if self.model.coarse_read_local else "attention"
            architecture+=f"_coarse_{mode}_{self.model.coarse_read_width}"
        if self.jitter_calibration:
            architecture+="_jitter_calibration"
        return name+architecture+("_fork" if self.parent else "")


def checkpoint(path):
    return torch.load(path,weights_only=True,map_location="cpu")


def restore_model(path,device=DEVICE):
    saved=checkpoint(path)
    model=ImageGenerator(ModelConfig(**saved["run"]["model"])).to(device)
    model.load_state_dict(saved["model"])
    return model.eval(),saved


def write_checkpoint(path,record):
    temporary=path.with_suffix(".pending")
    torch.save(record,temporary)
    temporary.replace(path)


def save_history(path,rows):
    partial=path.with_suffix(".pending")
    partial.write_text(json.dumps(rows,indent=2,allow_nan=False),encoding="utf-8")
    partial.replace(path)


def load_fork(model,parent_path,source_sha,jitter_calibration):
    parent=checkpoint(parent_path)
    config=model.config
    base=ModelConfig(**parent["run"]["model"])
    allowed=("energy_scale","coarse_read_width","coarse_read_local","coarse_directional","coarse_joint","band_fusion","band_rotation",
             "coarse_band_attention","coarse_band_attention_depth","coarse_band_orientation")
    expected=asdict(config)|{key:getattr(base,key) for key in allowed}
    assert asdict(base)==expected and parent["source_sha256"]==source_sha
    assert parent["run"].get("jitter_calibration",False)==jitter_calibration
    added_scale=config.energy_scale and not base.energy_scale
    added_read=config.coarse_read_width and not base.coarse_read_width
    added_directional=config.coarse_directional and not base.coarse_directional
    added_joint=config.coarse_joint and not base.coarse_joint
    added_fusion=config.band_fusion and not base.band_fusion
    added_rotation=config.band_rotation and not base.band_rotation
    added_coarse_band_attention=config.coarse_band_attention and not base.coarse_band_attention
    added_orientation=config.coarse_band_orientation and not base.coarse_band_orientation
    expected_missing={name for name in model.state_dict()
                      if (added_scale and name.endswith(".energy_scale")) or (added_read and ".context_read." in name)
                      or (added_directional and name.endswith(".directional_gain")) or (added_joint and ".joint." in name)
                      or (added_fusion and name.startswith("band_fusion."))
                      or (added_rotation and name.endswith(".band_angles"))
                      or (added_coarse_band_attention and name.startswith("coarse_band_attention."))
                      or (added_orientation and name.endswith(".orientation_gain"))}
    loaded=model.load_state_dict(parent["model"],strict=False)
    assert not loaded.unexpected_keys and set(loaded.missing_keys)==expected_missing
    return parent


def noise_like(images,generator,device):
    jitter=(1-2**-14)*torch.rand(images.shape,generator=generator)+2**-15
    return (images.float()+jitter).to(device)


@torch.no_grad()
def calibrate(model,images,indices,jitter=False):
    if model.config.preprocessing=="copula":
        install_copula(model,images,indices)
    calibrate_features(model,images,indices,jitter)


@torch.no_grad()
def calibrate_features(model,images,indices,jitter):
    scales=(model,) if model.pyramid is None else (*model.pyramid.stages,model.pyramid.coarse)
    moments=[torch.zeros_like(stage.mean,dtype=torch.float64) for stage in scales]
    power=[torch.zeros_like(stage.mean,dtype=torch.float64) for stage in scales]
    rng=torch.Generator().manual_seed(43409)
    for ids in indices.split(256):
        data=noise_like(images[ids],rng,model.mean.device) if jitter else images[ids].to(model.mean)+.5
        prepared,_=model.pixel_chart(data)
        features=(model.pixels_to_coefficients(prepared),) if model.pyramid is None else model.pyramid.calibration_features(prepared)
        for stage,patches in enumerate(features):
            patches=patches.double()
            moments[stage]+=patches.sum(0)
            power[stage]+=patches.square().sum(0)
    for stage,total,square in zip(scales,moments,power):
        mean=total/len(indices)
        var=square/len(indices)-mean.square()
        if model.config.preprocessing=="linear_dct" and not jitter:
            var=var+1/12
        stage.mean.copy_(mean)
        stage.std.copy_(var.clamp_min(0).sqrt().clamp_min(.08))


@torch.no_grad()
def install_copula(model,images,indices):
    dimensions=model.side**2*model.channels
    classes=torch.arange(dimensions,dtype=torch.int64)*256
    histogram=torch.full((dimensions,256),.25,dtype=torch.float64)
    for ids in indices.split(1024):
        flattened=images[ids].flatten(1).long()
        counts=torch.bincount((classes+flattened).flatten(),minlength=dimensions*256)
        histogram+=counts.reshape_as(histogram)
    cdf=(histogram/histogram.sum(1,keepdim=True)).cumsum(1)
    cdf[:,-1]=1.
    model.cdf.copy_(torch.nn.functional.pad(cdf,(1,0)))
    vectors=[]
    jitter=torch.Generator().manual_seed(43401)
    for ids in indices.split(256):
        pixels=noise_like(images[ids],jitter,model.mean.device)
        vectors.append(model.fit_gaussian_rank(pixels)[0].double())
    x=torch.cat(vectors)
    center=x.mean(0)
    centered=x-center
    covariance=centered.mT@centered/len(indices)
    covariance+=.03*torch.eye(dimensions,device=x.device,dtype=x.dtype)
    color=torch.linalg.cholesky(covariance).float()
    model.color.copy_(color)
    model.whiten.copy_(torch.linalg.inv(color.double()))
    model.gaussian_center.copy_(center)
    model.copula_ld.copy_(-torch.linalg.slogdet(color.double()).logabsdet)


@torch.no_grad()
def evaluate(model,held,device=DEVICE,count=2048):
    generator=torch.Generator().manual_seed(486191)
    scores=[]
    all_z=[]
    for block in held[:count].split(32):
        x=noise_like(block,generator,device).to(model.mean)
        z,ld=model.encode(x)
        scores.append(bits_per_dimension(z,ld).cpu())
        all_z.append(z.cpu())
    pooled=torch.cat(all_z)
    probe=noise_like(held[:16],torch.Generator().manual_seed(1943),device).to(model.mean)
    z,ld=model.encode(probe)
    reconstructed,ild=model.decode(z)
    noise=random_latents(16,model,395100)
    x,x_ld=model.decode(noise)
    if model.config.preprocessing=="linear_dct":
        valid=torch.isfinite(x).flatten(1).all(-1)
    else:
        valid=((x>0)&(x<256)&torch.isfinite(x)).flatten(1).all(-1)
    ret,x_back_ld=model.encode(x[valid]) if valid.any() else (None,None)
    q=torch.cat(scores)
    token_energy=torch.corrcoef(pooled.square().mean(-1).mT)
    off_diagonal=~torch.eye(token_energy.size(0),dtype=torch.bool)
    contrast={}
    if model.config.arm in ("gram","directional","hybrid"):
        changed,c_ld=model.encode(probe,mismatch=True)
        contrast["fixed_mismatched_address_bpd"]=float((bits_per_dimension(changed,c_ld)-bits_per_dimension(z,ld)).mean())
    statistics=dict(validation_bpd=float(q.mean()),validation_standard_error=float(q.std()/len(q)**.5),
                    samples=len(q),latent_mean=float(pooled.mean()),latent_std=float(pooled.std()),
                    latent_excess_kurtosis=float(((pooled-pooled.mean())/pooled.std()).pow(4).mean()-3),
                    latent_coordinate_mean_rms=float(pooled.mean(0).square().mean().sqrt()),
                    latent_token_energy_corr_rms=float(token_energy[off_diagonal].square().mean().sqrt()),
                    pixel_reconstruction_max=float((reconstructed-probe).abs().max()),
                    latent_reconstruction_max=float((ret-noise[valid]).abs().max()) if valid.any() else None,
                    latent_reconstruction_relative=float((ret-noise[valid]).norm()/noise[valid].norm()) if valid.any() else None,
                    valid_inverse_roundtrips=int(valid.sum()),inverse_roundtrip_examples=len(valid),
                    inverse_logdet_max=float((ld+ild).abs().max()),
                    forward_logdet_max=float((x_ld[valid]+x_back_ld).abs().max()) if valid.any() else None)|contrast
    return statistics,probe


def train(run,data=None,device=DEVICE):
    out=RUNS/run.name
    out.mkdir(parents=True,exist_ok=True)
    split=partitions(run.model.dataset)
    images,source_sha=source(run.model.dataset) if data is None else data
    train_ids=split["train"]
    held=images[split["validation"]]
    torch.manual_seed(run.model.seed)
    model=ImageGenerator(run.model).to(device)
    rng=torch.Generator().manual_seed(run.model.seed+4321)
    optimizer=torch.optim.Adam(model.parameters(),lr=run.learning_rate)
    latest=out/"latest.pt"
    begin=0
    history=[]
    if latest.exists():
        old=checkpoint(latest)
        assert ModelConfig(**old["run"]["model"])==run.model and old["source_sha256"]==source_sha
        assert old["run"].get("parent","")==run.parent
        assert old["run"].get("jitter_calibration",False)==run.jitter_calibration
        assert all(old["run"][key]==getattr(run,key) for key in ("batch","learning_rate","decay_horizon"))
        optimizer.load_state_dict(old["optimizer"])
        model.load_state_dict(old["model"])
        rng.set_state(old["rng"])
        begin=old["step"]
        history=[{key:(None if isinstance(value,float) and not math.isfinite(value) else value)
                  for key,value in row.items()} for row in old["history"]]
    elif run.parent:
        load_fork(model,RUNS/run.parent,source_sha,run.jitter_calibration)
        rng.manual_seed(run.model.seed+43301)
    else:
        calibrate(model,images,train_ids,run.jitter_calibration)
    print(run.name,"parameters",parameter_count(model),"start",begin,"target",run.updates,flush=True)
    losses=[]
    for step in range(begin+1,run.updates+1):
        ids=train_ids[torch.randint(len(train_ids),(run.batch,),generator=rng)]
        x=noise_like(images[ids],rng,device)
        warm=min(1.,step/150)
        cosine=.2+.8*(.5+.5*math.cos(math.pi*min(step/run.decay_horizon,1.)))
        optimizer.param_groups[0]["lr"]=run.learning_rate*warm*cosine
        z,ld=model.encode(x)
        loss=bits_per_dimension(z,ld).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),10.,error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach()))
        if step%100==0:
            row=dict(step=step,training_bpd=sum(losses)/len(losses),gradient_norm=float(grad))
            history.append(row)
            print(run.name,row,flush=True)
            losses=[]
        if step in run.milestones or step==run.updates:
            model.eval()
            diagnostics,probe=evaluate(model,held,device,count=1024)
            render=write_samples(model,probe,out/"samples",step)
            row=dict(step=step,parameters=parameter_count(model))|diagnostics|render
            history.append(row)
            record=dict(step=step,run=asdict(run),model=model.state_dict(),optimizer=optimizer.state_dict(),
                        rng=rng.get_state(),history=history,source_sha256=source_sha,
                        train_ids_sha256=id_digest(train_ids),validation_ids_sha256=id_digest(split["validation"]))
            write_checkpoint(latest,record)
            model_file=out/f"{step:06d}.pt"
            write_checkpoint(model_file,{k:v for k,v in record.items() if k not in ("optimizer","rng")})
            with model_file.open("rb") as stream:
                row["checkpoint_sha256"]=hashlib.file_digest(stream,"sha256").hexdigest()
            save_history(out/"metrics.json",history)
            model.train()
            print(run.name,"checkpoint",step,"validation bpd",row["validation_bpd"],flush=True)
        elif step%250==0:
            record=dict(step=step,run=asdict(run),model=model.state_dict(),optimizer=optimizer.state_dict(),
                        rng=rng.get_state(),history=history,source_sha256=source_sha,
                        train_ids_sha256=id_digest(train_ids),validation_ids_sha256=id_digest(split["validation"]))
            write_checkpoint(latest,record)
    return latest


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    if USE_MNIST:
        train(Run(ModelConfig("mnist","gram",MNIST_DEPTH,612,preprocessing="logit_dct"),MNIST_STEPS,48,(100,300,750,1500)))
    if USE_CIFAR:
        data=source("cifar")
        for arm in CIFAR_ORDER:
            train(Run(ModelConfig("cifar",arm,CIFAR_DEPTH,612,preprocessing="logit_dct"),CIFAR_STEPS,24,(100,1000,2500,5000)),data)


if __name__=="__main__":
    main()
