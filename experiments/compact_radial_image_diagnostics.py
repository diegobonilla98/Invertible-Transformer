import json
import math

import torch

from experiments.stage_d_compact_radial import TIME_CONFIG, TIME_OUTPUT, build_model
from experiments.stage_d_gram_lift import ROOT, load_split
from experiments.stage_d_mnist import preprocess
from src.architectures.fit import SequenceFlow
from src.architectures.hybrid import Composition
from src.candidates.compact_pair_radial import CompactPairRadialTransport
from src.evaluators.synthetic import gaussian_log_density


OUTPUT = ROOT / "compact_radial_image_diagnostics.json"
MODELS = ("radial_only", "radial_spectral", "radial_rotary")
COUNT = 384


def bpd(state, logdet, preprocessing):
    return (8 - (gaussian_log_density(state) + logdet + preprocessing) / (784 * math.log(2))).mean().item()


def stages(model: SequenceFlow, x):
    rows = []
    for level, block in enumerate(model.layers):
        after_features, _ = block.features(x)
        radial = block.mixer.layers[0] if isinstance(block.mixer, Composition) else block.mixer
        after_radial, ld = radial(after_features)
        fibre = radial.fibre
        guard, active = fibre.pair_guards(radial._chart(after_features))
        relative = (after_radial - after_features).norm() / after_features.norm()
        x, _ = block.mixer(after_features)
        angular = (x - after_radial).norm() / after_radial.norm()
        rows.append({"stage": level, "radial_activity": active.float().mean().item(),
                     "mean_source_guard": guard.mean().item(), "radial_relative_motion": relative.item(),
                     "directional_relative_motion": angular.item(), "radial_mean_logdet_per_pixel": ld.mean().item() / 784})
    return rows


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    _, development, split_hash = load_split("cpu")
    random = torch.Generator().manual_seed(TIME_CONFIG["dequantization_seed"])
    pixels = development[:COUNT]
    rng_state = random.get_state()
    rows = []
    for name in MODELS:
        for seed in TIME_CONFIG["seeds"]:
            path = TIME_OUTPUT / f"{name}_{seed}.pt"
            with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
                checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            model = build_model(name).eval()
            model.load_state_dict(checkpoint["model"])
            random.set_state(rng_state)
            x, preprocessing = preprocess(pixels, random, checkpoint["logit_mean"], checkpoint["logit_std"])
            stage_rows = stages(model, x)
            full = bpd(*model(x), preprocessing)
            modules = [module for module in model.modules() if isinstance(module, CompactPairRadialTransport)]
            for module in modules:
                module.mean_query = True
            tied = bpd(*model(x), preprocessing)
            for module in modules:
                module.readout.weight.zero_()
            static = bpd(*model(x), preprocessing)
            rows.append({"model": name, "seed": seed, "stages": stage_rows, "full_bpd": full,
                         "same_weight_mean_query_minus_full_bpd": tied - full,
                         "no_radial_attention_minus_full_bpd": static - full})
    result = {"device": "cpu", "split_sha256": split_hash, "development_images": COUNT,
              "scope": "post hoc, fixed checkpoints, fixed noise, no refitting", "rows": rows}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
