import json

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from experiments.stage_d_gram_lift import load_split
from experiments.stage_d_mnist import preprocess
from experiments.stage_d_pair_polar import CONFIG, OUTPUT, ROOT, build_model
from experiments.trained_fit_precision import DTYPES, INDICES, PromotedCoupling, evaluate


SEED = 227
STACK_COUNTS = (1, 2, 4, 8)


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    _, development, split_hash = load_split("cpu")
    rows = []
    with sdpa_kernel(SDPBackend.MATH):
        for name in CONFIG["models"]:
            path = OUTPUT / f"{name}_{SEED}.pt"
            with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
                weights = torch.load(path, map_location="cpu", weights_only=True)
            assert weights["config"]["split_sha256"] == split_hash
            model, reference = build_model(name).eval(), build_model(name).double().eval()
            model.load_state_dict(weights["model"])
            reference.load_state_dict(weights["model"])
            if name == "position_coupling":
                for block in model.layers:
                    block.mixer = PromotedCoupling(block.mixer)
            random = torch.Generator().manual_seed(48372)
            data, _ = preprocess(development[INDICES], random, weights["logit_mean"], weights["logit_std"])
            independent = torch.randn(data.shape, dtype=torch.float64, generator=random)
            for dtype in DTYPES:
                for repetitions in STACK_COUNTS:
                    check = evaluate(model, reference, data, independent, dtype, repetitions)
                    rows.append({"model": name, "dtype": str(dtype), "layers": repetitions * CONFIG["depth"], **check})
    report = {"scope": "CPU repeated-weight precision stress. Each module returns inter-stage states in the named dtype. "
                       "All modules promote reduced storage before computations; models have FP32 parameters. "
                       "Reference is FP64 from the same rounded initial states. Independent outputs are standard Gaussian. "
                       "Null denotes a nonfinite comparison.",
              "training_seed": SEED, "development_indices": INDICES, "split_sha256": split_hash, "records": rows}
    (ROOT / "trained_pair_polar_precision.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                                          encoding="utf-8")


if __name__ == "__main__":
    main()
