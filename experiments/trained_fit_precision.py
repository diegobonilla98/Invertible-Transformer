import json
from pathlib import Path

import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from experiments.stage_d_gram_followup import OUTPUT as FOLLOWUP
from experiments.stage_d_gram_followup import build_model as followup_model
from experiments.stage_d_gram_lift import OUTPUT as INITIAL
from experiments.stage_d_gram_lift import build_model as initial_model
from experiments.stage_d_gram_lift import load_split
from experiments.stage_d_mnist import preprocess


ROOT = Path(__file__).parent / "results"
SEED = 227
INDICES = [0, 7, 11, 19, 47, 74, 81, 92]
DTYPES = (torch.float32, torch.float16, torch.bfloat16)
STACK_COUNTS = (1, 2, 4)
MODELS = {
    "spline_torus": (INITIAL, initial_model),
    "spline_coupling": (INITIAL, initial_model),
    "directional_probe": (FOLLOWUP, followup_model),
    "normalized_singular": (FOLLOWUP, followup_model),
}


class PromotedCoupling(nn.Module):
    def __init__(self, mixer):
        super().__init__()
        self.mixer = mixer

    def forward(self, x):
        y, logdet = self.mixer(x.float())
        return y.to(x), logdet

    def inverse(self, y):
        x, logdet = self.mixer.inverse(y.float())
        return x.to(y), logdet


def total(function, state, repetitions):
    logdet = state.new_zeros(state.shape[:-2], dtype=torch.float64 if state.dtype == torch.float64 else torch.float32)
    for _ in range(repetitions):
        state, increment = function(state)
        logdet = logdet + increment
    return state, logdet


def absolute_max(value):
    return float(value.abs().max()) if value.isfinite().all() else None


def relative_max(value, target):
    residual = (value.double() - target.double()).norm(dim=(-2, -1))
    denominator = target.double().norm(dim=(-2, -1)).clamp_min(1e-12)
    return absolute_max(residual / denominator)


def evaluate(model, reference, x, independent, dtype, repetitions):
    x = x.to(dtype)
    independent = independent.to(dtype)
    y, ld = total(model, x, repetitions)
    x_round, ild = total(model.inverse, y, repetitions)
    preimage, independent_ild = total(model.inverse, independent, repetitions)
    independent_round, independent_ld = total(model, preimage, repetitions)
    ref_y, ref_ld = total(reference, x.double(), repetitions)
    ref_preimage, ref_ild = total(reference.inverse, independent.double(), repetitions)
    return {
        "state_roundtrip_inverse_forward": relative_max(x_round, x),
        "state_roundtrip_forward_inverse": relative_max(independent_round, independent),
        "state_forward_reference": relative_max(y, ref_y),
        "state_inverse_reference": relative_max(preimage, ref_preimage),
        "image_forward_logdet_reference": absolute_max(ld - ref_ld),
        "image_inverse_logdet_reference": absolute_max(independent_ild - ref_ild),
        "image_forward_logdet_closure": absolute_max(ld + ild),
        "image_inverse_logdet_closure": absolute_max(independent_ild + independent_ld),
    }


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    _, dev, data_hash = load_split("cpu")
    rows = []
    with sdpa_kernel(SDPBackend.MATH):
        for name, (directory, factory) in MODELS.items():
            path = directory / f"{name}_{SEED}.pt"
            with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
                weights = torch.load(path, map_location="cpu", weights_only=True)
            assert weights["config"]["split_sha256"] == data_hash
            model, reference = factory(name).eval(), factory(name).double().eval()
            model.load_state_dict(weights["model"])
            reference.load_state_dict(weights["model"])
            if name == "spline_coupling":
                for block in model.layers:
                    block.mixer = PromotedCoupling(block.mixer)
            random = torch.Generator().manual_seed(48372)
            data, _ = preprocess(dev[INDICES], random, weights["logit_mean"], weights["logit_std"])
            independent = torch.randn(data.shape, dtype=torch.float64, generator=random)
            for dtype in DTYPES:
                for repetitions in STACK_COUNTS:
                    check = evaluate(model, reference, data, independent, dtype, repetitions)
                    rows.append({"model": name, "dtype": str(dtype), "layers": repetitions * 4, **check})
                    print(name, dtype, repetitions * 4, check["state_roundtrip_inverse_forward"],
                          check["image_forward_logdet_reference"], flush=True)
    report = {"scope": "A trained four-layer stack is repeated with identical weights. We store reduced-precision inter-module states and explicitly promote the baseline coupling kernel to FP32. FP64 reference uses the same rounded initial states. Independent outputs are standard Gaussian. Null denotes a nonfinite comparison.",
              "training_seed": SEED, "development_indices": INDICES, "records": rows}
    (ROOT / "trained_fit_precision.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                                   encoding="utf-8")


if __name__ == "__main__":
    main()
