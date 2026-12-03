import gc
import json

import numpy as np
import torch

from experiments import stage_d_signed_carrier_fit as carrier
from experiments import stage_d_sparse_banded_fit as study
from experiments import sparse_banded_rank_diagnostics as probes
from experiments.stage_d_gram_lift import load_split
from experiments.stage_d_mnist import preprocess


OUTPUT = carrier.OUTPUT / "modulation_ablation.json"
ARMS = ("carrier_adaptive", "carrier_hybrid")


@torch.no_grad()
def cut_spectrum(model, images):
    states = images
    for level, block in enumerate(model.layers):
        state, _ = block.features(states)
        lattice = block.mixer
        if level == 1:
            ordered = lattice._chart(state)
            return [probes.differential(lattice.fibre, row)["singular_values"][:8] for row in ordered]
        states, _ = lattice(state)


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    if not (carrier.OUTPUT / "summary.json").is_file():
        raise FileNotFoundError("complete the registered fits before running the modulation ablation")
    _, dev, digest = load_split("cpu")
    assert digest == json.loads((carrier.OUTPUT / "config.json").read_text(encoding="utf-8"))["split_sha256"]
    generator = torch.Generator(device="cpu").manual_seed(probes.INDEX_SEED)
    indices = torch.randperm(len(dev), generator=generator)[:probes.SAMPLE_COUNT]
    _, states, changes, mean, scale, _ = study.prepare()
    rows = []
    for name in ARMS:
        for budget in study.BUDGETS:
            for seed in study.SEEDS:
                weights = torch.load(carrier.OUTPUT / f"{budget}_{name}_{seed}.pt", map_location="cpu", weights_only=True)
                assert (weights["name"], weights["budget"], weights["seed"]) == (name, budget, seed)
                assert torch.equal(weights["logit_mean"], mean.cpu()) and torch.equal(weights["logit_std"], scale.cpu())
                original = carrier.build(name, "fused").cuda().eval()
                relative = carrier.build(name, "native").double().eval()
                original.load_state_dict(weights["model"])
                relative.load_state_dict(weights["model"])
                random = torch.Generator(device="cpu").manual_seed(probes.IMAGE_NOISE_SEED)
                images = preprocess(dev[indices], random, weights["logit_mean"], weights["logit_std"])[0].double()
                reference = study.measure(original, states, changes)
                original_spectrum = cut_spectrum(relative, images)
                for model in (original, relative):
                    for block in model.layers:
                        block.mixer.fibre.fibre.modulation = 0.0
                removed = study.measure(original, states, changes)
                removed_spectrum = cut_spectrum(relative, images)
                differences = np.asarray(removed["per_image_bpd"]) - np.asarray(reference["per_image_bpd"])
                rows.append({"name": name, "budget": budget, "seed": seed,
                             "modulation_disabled_minus_trained_bpd": float(differences.mean()),
                             "disabled_minus_trained_paired_image_95": study.interval(differences),
                             "trained_spectrum": original_spectrum, "disabled_spectrum": removed_spectrum,
                             "disabled_closure": removed["closure"]})
                del original, relative
                gc.collect()
                torch.cuda.empty_cache()
    study.write(OUTPUT, {"indices": indices.tolist(), "rows": rows})
    print("Saved paired development and four-band response ablations", flush=True)


if __name__ == "__main__":
    main()
