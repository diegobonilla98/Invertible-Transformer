import json
from pathlib import Path

import torch

from experiments.gram_spectral_backend_checks import observe
from src.candidates.singular_value import SingularValueTransport


ROOT = Path(__file__).parent / "results"


def main():
    torch.manual_seed(453121)
    torch.set_num_threads(2)
    base = SingularValueTransport(initial_a=0.56).double()
    qr_double = SingularValueTransport(initial_a=0.56, backend="qr").double()
    normal = []
    for tokens, features in ((9, 5), (5, 9), (8, 8), (1, 3)):
        for kind in ("general", "repeated", "zero"):
            state = torch.randn(4, tokens, features, dtype=torch.float64)
            if kind != "general":
                state.zero_()
            if kind == "repeated":
                width = max(1, min(tokens, features) // 2)
                state[..., :width, :width] = 2 * torch.eye(width, dtype=state.dtype)
            probe = torch.randn_like(state)
            for inverse in (False, True):
                expected = observe(base, state, probe, inverse)
                result = observe(qr_double, state, probe, inverse)
                scores = [float((entry - target).norm() / (1 + target.norm()))
                          for entry, target in zip(result[:4], expected[:4])]
                assert max(scores) < 3e-13, (tokens, features, kind, inverse, scores)
                normal.append({"shape": [tokens, features], "kind": kind, "inverse": inverse,
                               "scaled_errors_y_ld_xgrad_agrad": scores})
    tall = torch.linalg.qr(torch.randn(49, 16, dtype=torch.float64)).Q
    wide = torch.linalg.qr(torch.randn(16, 16, dtype=torch.float64)).Q
    result = []
    for peak in (1, 32, 256, 4096, 65536, 1e6, 1e8):
        scales = torch.tensor([peak] * 4 + [2., 1., .8, .5, .25, .1, .05] + [0.] * 5, dtype=torch.float64)
        input32 = ((tall * scales) @ wide.mT).float()
        with torch.no_grad():
            y_ref, ld_ref = base(input32.double())
            checks = {}
            for dtype, name in ((torch.float32, "svd"), (torch.float32, "qr"), (torch.float64, "qr")):
                action = SingularValueTransport(initial_a=0.56, backend=name).to(dtype=dtype)
                mapped, logdet = action(input32.to(dtype))
                checks[f"{name}_{dtype}"] = {"abs_logdet_error": float((logdet.double() - ld_ref).abs()),
                                             "relative_map_error": float((mapped.double() - y_ref).norm() /
                                                                         (1 + y_ref.norm()))}
        result.append({"largest_singular_before_cast": peak, "checks": checks})
    (ROOT / "qr_spectral_checks.json").write_text(json.dumps({"float64": normal, "stress": result},
                                                             indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print({"exact_cpu_equivalence_cases": len(normal), "stress": result[-2:]}, flush=True)


if __name__ == "__main__":
    main()
