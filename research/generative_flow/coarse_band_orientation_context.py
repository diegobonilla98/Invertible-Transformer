import hashlib
import json
from contextlib import contextmanager,nullcontext
from pathlib import Path

import torch

from research.generative_flow.coarse_band_attention_context import COUNT,DONOR_COUNT,GAUSSIAN_COUNT,GAUSSIAN_SEED
from research.generative_flow.coarse_band_attention_context import GRADIENT_COUNT,HELD_SEED,corner_jacobian,inverse_inputs
from research.generative_flow.coarse_band_attention_context import without_gram
from research.generative_flow.coarse_band_attention_trial import plans as gram_plans
from research.generative_flow.coarse_band_orientation_trial import plans
from research.generative_flow.coarse_covariance_checkpoint import held_images,numerical_check,sha256
from research.generative_flow.data import partitions,source
from research.generative_flow.mnist_band_polar import centered_coarse,distribution_gap
from research.generative_flow.mnist_recognition import CLASSIFIER_SEED,CONFIDENCE,EPOCHS,LABEL_COMPRESSED_SHA256
from research.generative_flow.mnist_recognition import SAMPLE_SEEDS,SAMPLES_PER_SEED
from research.generative_flow.mnist_recognition import feature_moments,features_and_probabilities,fit,load_labels,record
from research.generative_flow.model import bits_per_dimension
from research.generative_flow.paired import describe
from research.generative_flow.pyramid_context import likelihood,position_factors,position_routes,samples
from research.generative_flow.samples import random_latents
from research.generative_flow.train import RUNS,noise_like,restore_model


ROOT=Path(__file__).resolve().parent
STEP=500
MODE="content"
PAYLOAD_COUNT=16
SAMPLE_QUALITY=False
SAMPLE_FACTOR="orientation"


@contextmanager
def zero_orientation(blocks):
    gains=[block.orientation_gain for block in blocks]
    saved=[gain.detach().clone() for gain in gains]
    with torch.no_grad():
        for gain in gains:
            gain.zero_()
    try:
        yield
    finally:
        with torch.no_grad():
            for gain,original in zip(gains,saved,strict=True):
                gain.copy_(original)


def controls(blocks):
    return (("zero_orientation",zero_orientation(blocks)),
            ("position_orientation",position_factors(blocks,"orientation")))


def coarse(model,latent):
    return torch.cat([centered_coarse(model,chunk) for chunk in latent.split(16)])


@torch.no_grad()
def interventions(model,held):
    prior=random_latents(GAUSSIAN_COUNT,model,GAUSSIAN_SEED)
    independent=random_latents(GAUSSIAN_COUNT,model,GAUSSIAN_SEED+1)
    held_latent=torch.cat([model.encode(batch)[0] for batch in held[:GAUSSIAN_COUNT].split(16)])
    held_coarse=coarse(model,held_latent)
    native_scores=likelihood(model,held)
    native_images=samples(model,prior)
    native_distribution=distribution_gap(coarse(model,prior),held_coarse,coarse(model,independent))
    records={}
    for label,control in controls(model.coarse_band_attention.blocks):
        with control:
            scores=likelihood(model,held)
            images=samples(model,prior)
            gap=distribution_gap(coarse(model,prior),held_coarse,coarse(model,independent))
        records[label]=dict(delta_bpd=describe(scores-native_scores),
                            unit_pixel_rmse=float((images-native_images).square().mean().sqrt()/256),
                            distribution=gap)
    return dict(native_bpd=describe(native_scores),native_distribution=native_distribution,interventions=records)


@torch.no_grad()
def head_movement(model,held):
    energy_errors=[]
    movements=[]

    def observe(block,args):
        x,pos,_,_,_=args
        raw,value=x.split((block.address,x.size(-1)-block.address),-1)
        context=torch.cat((raw+.3*block.chart(value).tanh(),pos),-1)
        value=block.transport(context,value,False)[0]
        moved=block.oriented_payload(context,pos,value,False)
        heads=block.transport.heads
        before=value.unflatten(-1,(heads,-1)).square().sum((1,3))
        after=moved.unflatten(-1,(heads,-1)).square().sum((1,3))
        displacement=(moved-value).unflatten(-1,(heads,-1)).square().sum((1,3))
        energy_errors.append(((after-before).abs()/before.clamp_min(1e-12)).flatten())
        movements.append((displacement/before.clamp_min(1e-12)).sqrt().flatten())

    handles=[block.register_forward_pre_hook(observe) for block in model.coarse_band_attention.blocks]
    try:
        model.encode(held[:PAYLOAD_COUNT])
    finally:
        for handle in handles:
            handle.remove()
    movement=torch.cat(movements)
    return dict(count=movement.numel(),median=float(movement.median()),maximum=float(movement.max()),
                maximum_relative_energy_error=float(torch.cat(energy_errors).max()))


def gain_statistics(model,held):
    gains=tuple(block.orientation_gain for block in model.coarse_band_attention.blocks)
    gradient=torch.autograd.grad(bits_per_dimension(*model.encode(held[:GRADIENT_COUNT])).mean(),gains)
    gain_values=torch.cat([gain.detach().flatten() for gain in gains])
    slope=torch.cat([value.flatten() for value in gradient])
    return dict(maximum_abs=float(gain_values.abs().max()),rms=float(gain_values.square().mean().sqrt()),
                gradient_rms=float(slope.square().mean().sqrt()))


def transport(model):
    stack=model.coarse_band_attention
    inputs=inverse_inputs(model)
    native=torch.stack([corner_jacobian(stack,row) for row in inputs]).detach()
    matrices={"native": native}
    for label,control in controls(stack.blocks):
        with control:
            matrix=torch.stack([corner_jacobian(stack,row) for row in inputs]).detach()
        matrices[label]=matrix
        matrices[f"native_minus_{label}"]=native-matrix
    return {name:dict(opposite_median_largest=float(torch.linalg.svdvals(matrix)[:,0].median()),
                      top_to_middle_median_norm=float(matrix[:,:3,3].norm(dim=-1).median()))
            for name,matrix in matrices.items()}


@torch.no_grad()
def recognition(model,classifier,raw,labels,validation,interventions=None):
    features,probabilities=features_and_probabilities(classifier,raw[validation])
    reference=feature_moments(features)
    held_accuracy=float((probabilities.argmax(1)==labels[validation]).double().mean())
    batches=[block for seed in SAMPLE_SEEDS for block in random_latents(SAMPLES_PER_SEED,model,seed).split(16)]
    if interventions is None:
        interventions=controls(model.coarse_band_attention.blocks)
    reports={}
    scores={}
    for label,control in (("native",nullcontext()),*interventions):
        with control:
            pixels=torch.cat([model.decode(batch)[0].floor().clamp(0,255).to(torch.uint8) for batch in batches])
        features,probabilities=features_and_probabilities(classifier,pixels)
        peak=probabilities.amax(1)
        confidence=(peak>=CONFIDENCE).double()
        scores[label]=dict(peak=peak,confidence=confidence)
        reports[label]=record(reference,features,probabilities)|dict(
            seed_confident_fraction=[float(value.mean()) for value in confidence.split(SAMPLES_PER_SEED)])
    paired={label:dict(peak_probability=describe(scores["native"]["peak"]-score["peak"]),
                       confident_fraction=describe(scores["native"]["confidence"]-score["confidence"]))
            for label,score in scores.items() if label!="native"}
    return dict(held_accuracy=held_accuracy,models=reports,native_minus_ablation=paired)


def main():
    torch.set_num_threads(2)
    raw,digest=source("mnist")
    ids=partitions("mnist")["validation"][:COUNT]
    held=noise_like(raw[ids],torch.Generator().manual_seed(HELD_SEED),"cpu")
    path=RUNS/dict(plans())[MODE].name/f"{STEP:06d}.pt"
    model,saved=restore_model(path,"cpu")
    if saved["source_sha256"]!=digest:
        raise ValueError(f"Source mismatch for {path}.")
    results=interventions(model,held)
    results["head_movement"]=head_movement(model,held)
    results["gain_statistics"]=gain_statistics(model,held)
    results["inverse_stack_transport"]=transport(model.double())
    report=dict(count=COUNT,donors=DONOR_COUNT,gaussian_count=GAUSSIAN_COUNT,gaussian_seed=GAUSSIAN_SEED,held_seed=HELD_SEED,
                gradient_count=GRADIENT_COUNT,payload_count=PAYLOAD_COUNT,source_sha256=digest,step=STEP,mode=MODE,
                sha256=sha256(path),results=results)
    output=ROOT/f"mnist_coarse_band_orientation_context_{MODE}_{STEP}.json"
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(STEP,results["interventions"],flush=True)


def measure_sample_quality():
    torch.set_num_threads(3)
    raw,digest=source("mnist")
    labels=load_labels()
    split=partitions("mnist")
    trial,trial_plans={"orientation":("orientation",plans),"gram":("attention",gram_plans)}[SAMPLE_FACTOR]
    path=RUNS/dict(trial_plans())[MODE].name/f"{STEP:06d}.pt"
    model,saved=restore_model(path,"cpu")
    if saved["source_sha256"]!=digest:
        raise ValueError(f"Source mismatch for {path}.")
    classifier,losses=fit(raw,labels,split["train"])
    classifier_state=hashlib.sha256()
    for parameter in classifier.state_dict().values():
        classifier_state.update(parameter.numpy().tobytes())
    interventions=None
    if SAMPLE_FACTOR=="gram":
        stack=model.coarse_band_attention
        interventions=(("zero_gram",without_gram(stack)),("position_routing",position_routes(stack.blocks)))
    scores=recognition(model,classifier,raw,labels,split["validation"],interventions)
    report=dict(step=STEP,mode=MODE,sha256=sha256(path),source_sha256=digest,labels_sha256=LABEL_COMPRESSED_SHA256,
                classifier_seed=CLASSIFIER_SEED,classifier_epochs=EPOCHS,training_cross_entropy=losses,
                classifier_parameters_sha256=classifier_state.hexdigest(),seed_samples=SAMPLES_PER_SEED,
                sample_seeds=SAMPLE_SEEDS,threshold=CONFIDENCE,pixel_bin="floor",torch_version=str(torch.__version__),
                training_examples=len(split["train"]),validation_examples=len(split["validation"]),results=scores)
    output=ROOT/f"mnist_coarse_band_{trial}_sample_quality_{MODE}_{STEP}.json"
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(STEP,scores["native_minus_ablation"],flush=True)


@torch.no_grad()
def held_cycle(model,held):
    x=held.to(model.mean)
    prelogit,pld=model.preprocess(x)
    z,ld=model.transform(prelogit)
    reversed_prelogit,ild=model.transform(z,inverse=True)
    pixels,sl=model.unpreprocess(reversed_prelogit)
    chart_only,cld=model.unpreprocess(prelogit)
    errors=(pixels-x).abs()
    worst=torch.unravel_index(errors.argmax(),x.shape)
    return dict(held_raw_pixel_max=float(errors.max()),held_exact_pixel_value=float(x[worst]),
                held_returned_pixel_value=float(pixels[worst]),pixel_chart_only_max=float((chart_only-x).abs().max()),
                held_prelogit_max=float((reversed_prelogit-prelogit).abs().max()),
                held_flow_logdet_max=float((ld+ild).abs().max()),held_chart_logdet_cycle_max=float((pld+cld).abs().max()),
                held_full_logdet_cycle_max=float((ld+pld+ild+sl).abs().max()))


def measure_numerical_replay():
    torch.set_num_threads(2)
    raw,digest=source("mnist")
    held=held_images(raw,"mnist")
    path=RUNS/dict(plans())[MODE].name/f"{STEP:06d}.pt"
    model,saved=restore_model(path,"cpu")
    if saved["source_sha256"]!=digest:
        raise ValueError(f"Source mismatch for {path}.")
    scores={}
    for precision in (torch.float32,torch.float64):
        model.to(dtype=precision)
        scores[f"{precision}_native"]=held_cycle(model,held)
        with zero_orientation(model.coarse_band_attention.blocks):
            scores[f"{precision}_zero_orientation"]=held_cycle(model,held)
    scores["fp64_independent_and_held"]=numerical_check(model,held)
    report=dict(checkpoint_sha256=sha256(path),source_sha256=digest,step=saved["step"],results=scores)
    output=ROOT/f"mnist_coarse_band_orientation_numerics_{STEP}.json"
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(STEP,scores,flush=True)


@torch.no_grad()
def measure_upper_tail():
    torch.set_num_threads(2)
    path=RUNS/dict(plans())[MODE].name/f"{STEP:06d}.pt"
    model,saved=restore_model(path,"cpu")
    model.double()
    latent=random_latents(256,model,643901)
    prelogit=torch.cat([model.transform(chunk,inverse=True)[0] for chunk in latent.split(16)])
    original=256*model.unpack_patches(prelogit).sigmoid()
    stable=model.unpreprocess(prelogit)[0]
    metrics={}
    for label,pixels in (("original",original),("stable",stable)):
        valid=((pixels>0)&(pixels<256)).flatten(1).all(-1)
        recovered=torch.cat([model.encode(chunk)[0] for chunk in pixels[valid].split(16)])
        errors=(recovered-latent[valid]).abs().flatten(1).amax(1)
        margin=(256-pixels[valid]).flatten(1).amin(1)
        metrics[label]=dict(valid_count=int(valid.sum()),maximum_latent_error=float(errors.max()),
                            p99_latent_error=float(errors.quantile(.99)),
                            worst_sample_distance_from_256=float(margin[errors.argmax()]))
    report=dict(checkpoint_sha256=sha256(path),step=saved["step"],count=len(latent),seed=643901,
                same_eight_bit_pixels=bool(torch.equal(original.floor().clamp(0,255),stable.floor().clamp(0,255))),
                results=metrics)
    output=ROOT/f"mnist_coarse_band_orientation_upper_tail_{STEP}.json"
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(report,flush=True)


if __name__=="__main__":
    if SAMPLE_QUALITY:
        measure_sample_quality()
    else:
        main()
