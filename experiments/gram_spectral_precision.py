import json
from pathlib import Path

import torch

from src.candidates.singular_value import SingularValueTransport


ROOT = Path(__file__).parent / "results"
SCALES = (1, 16, 256, 4096, 65536, 1e6, 1e8)


def observe(model, state, probe):
    x = state.detach().clone().requires_grad_()
    y, ld = model(x)
    restored, ild = model.inverse(y)
    objective = (y * probe).mean() + ld.mean() / x.numel()
    dx, da = torch.autograd.grad(objective, (x, model.shape))
    return tuple(value.detach() for value in (y, ld, restored, ild, dx, da))


def main():
    torch.manual_seed(8714)
    torch.set_num_threads(2)
    base = SingularValueTransport(initial_a=0.56).double()
    candidates = {name: SingularValueTransport(initial_a=0.56, backend=name).float()
                  for name in ("svd", "gram", "gram_rayleigh")}
    tall = torch.linalg.qr(torch.randn(49, 16, dtype=torch.float64)).Q
    wide = torch.linalg.qr(torch.randn(16, 16, dtype=torch.float64)).Q
    probe = torch.randn(49, 16, dtype=torch.float32)
    results = []
    for form in ("rank_one_before_cast", "mixed_scales", "geometric_scales"):
        for scale in SCALES:
            if form == "rank_one_before_cast":
                spectrum = torch.zeros(16, dtype=torch.float64)
                spectrum[0] = scale
            elif form == "mixed_scales":
                spectrum = torch.tensor([scale] * 4 + [2.0, 1.0, .8, .5, .25, .1, .05] + [0.0] * 5, dtype=torch.float64)
            else:
                spectrum = torch.logspace(-2, torch.tensor(scale).log10().item(), 16, dtype=torch.float64)
            x = ((tall * spectrum) @ wide.mT).float()
            y_ref, ld_ref, _, _, dx_ref, da_ref = observe(base, x.double(), probe.double())
            checks = {}
            for name, model in candidates.items():
                y, ld, restored, ild, dx, da = observe(model, x, probe)
                checks[name] = {
                    "relative_map_error": float((y.double() - y_ref).norm() / (1 + y_ref.norm())),
                    "absolute_logdet_error": float((ld.double() - ld_ref).abs()),
                    "relative_roundtrip": float((restored - x).norm() / (1 + x.norm())),
                    "absolute_logdet_closure": float((ld + ild).abs()),
                    "relative_input_vjp_error": float((dx.double() - dx_ref).norm() / dx_ref.norm()),
                    "relative_shape_vjp_error": float((da.double() - da_ref).abs() / (1 + da_ref.abs())),
                }
            results.append({"case": form, "largest_singular_before_cast": scale, "checks": checks})
    (ROOT / "gram_spectral_precision.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n",
                                                      encoding="utf-8")
    for row in results:
        print(row["case"], row["largest_singular_before_cast"],
              {key: round(value["absolute_logdet_error"], 6) for key, value in row["checks"].items()})


if __name__ == "__main__":
    main()
