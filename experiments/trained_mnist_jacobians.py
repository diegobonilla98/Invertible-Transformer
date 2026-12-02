import json
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from experiments.stage_d_mnist import FILES, load_images, make_model, preprocess
from experiments.stage_d_mnist_extension import make_model as build_pair_model
from experiments.stage_d_mnist_spectral import make_model as build_spectral_model


ROOT = Path(__file__).parent / "results"
STUDIES = {
    "stage_d_mnist_v1": (make_model, ("balanced_edge", "mixed_torus", "matched_coupling")),
    "stage_d_mnist_extension_v1": (build_pair_model, ("projective",)),
    "stage_d_mnist_spectral_v1": (build_spectral_model, ("spectral_premix", "spectral_coupling")),
}
SEED = 113


def spectral_norm_lower_bound(function, x, random):
    estimate = torch.randn(x.shape, dtype=x.dtype, generator=random)
    estimate = estimate / estimate.norm()
    _, adjoint = torch.func.vjp(function, x)
    for _ in range(12):
        image = torch.func.jvp(function, (x,), (estimate,))[1]
        estimate = adjoint(image)[0]
        estimate = estimate / estimate.norm().clamp_min(1e-14)
    return float(torch.func.jvp(function, (x,), (estimate,))[1].detach().norm())


def measure(model, x, random):
    forward = lambda value: model(value)[0]
    inverse = lambda value: model.inverse(value)[0]
    y = forward(x).detach()
    jacobian_norm = spectral_norm_lower_bound(forward, x, random)
    inverse_norm = spectral_norm_lower_bound(inverse, y, random)
    return {
        "forward_operator_norm_lower_bound": jacobian_norm,
        "inverse_operator_norm_lower_bound": inverse_norm,
        "condition_lower_bound": jacobian_norm * inverse_norm,
    }


def main():
    torch.set_num_threads(2)
    random = torch.Generator().manual_seed(24937)
    images_name = "t10k-images-idx3-ubyte.gz"
    images = load_images(images_name, FILES[images_name])[[0, 4]]
    results = []
    with sdpa_kernel(SDPBackend.MATH):
        for study, (factory, models) in STUDIES.items():
            for name in models:
                weights_path = ROOT / study / f"{name}_{SEED}.pt"
                if not weights_path.exists():
                    continue
                weights = torch.load(weights_path, map_location="cpu", weights_only=True)
                torch.manual_seed(SEED)
                model = factory(name).double()
                noise = torch.Generator().manual_seed(53753)
                samples, _ = preprocess(images, noise, weights["logit_mean"], weights["logit_std"])
                samples = samples.double()
                initial = [measure(model, point, random) for point in samples]
                model.load_state_dict(weights["model"])
                trained = [measure(model, point, random) for point in samples]
                record = {"model": name, "study": study, "config_seed": SEED, "tokens": 49, "features": 16,
                          "test_image_indices": [0, 4], "power_iterations": 12, "initial": initial, "trained": trained}
                results.append(record)
                print(name, [row["condition_lower_bound"] for row in trained], flush=True)
    (ROOT / "trained_mnist_jacobians.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n",
                                                    encoding="utf-8")


if __name__ == "__main__":
    main()
