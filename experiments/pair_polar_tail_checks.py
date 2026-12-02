import json
import math
from pathlib import Path

import torch

from src.architectures.hybrid import Composition
from src.candidates.pair_polar_transport import PairPolarTransport


OUTPUT = Path(__file__).parent / "results" / "pair_polar_tail_checks.json"
TOKENS = 12
FEATURES = 4
OUTER = 1.5


def tail_probability(scale, radius):
    q = (radius / scale)**2 / 2
    per_token = math.exp(-q) * (1 + q)
    return -math.expm1(TOKENS * math.log1p(-per_token))


def main():
    torch.manual_seed(9287)
    torch.set_num_threads(2)
    radius = math.exp(OUTER)
    layers = [PairPolarTransport(FEATURES, width=5, shift=offset, positional=True,
                                 initial_amount=(0.11, -0.07, 0.08)).double() for offset in range(10)]
    with torch.no_grad():
        for layer in layers:
            layer.readout.weight.normal_(std=0.30)
        model = Composition(layers)
        x = torch.randn(24, TOKENS, FEATURES, dtype=torch.float64)
        x[:, 2, :] = 0
        x[:, 2, 0] = 50
        x[:, 8, 1] = -radius * 1.21
        changed = x.clone()
        changed[:, 2] = torch.tensor([0.0, -26.0, 3.0, 53.0], dtype=x.dtype)
        y, ld = model(x)
        changed_y, changed_ld = model(changed)
        oversize = x.norm(dim=-1) >= radius
        assert torch.equal(oversize, y.norm(dim=-1) >= radius)
        assert torch.equal(x[oversize], y[oversize])
        keep = torch.arange(TOKENS) != 2
        assert torch.equal(y[:, keep], changed_y[:, keep]) and torch.equal(ld, changed_ld)
        recovered, inverse_ld = model.inverse(y)
        assert not torch.equal(y, x)
    moderate = tail_probability(1.0, radius)
    wide = tail_probability(2.0, radius)
    result = {"depth": len(layers), "tokens": TOKENS, "features": FEATURES, "rows": len(x), "radius": radius,
              "oversized_positions": int(oversize.sum()), "mask_invariant": True,
              "other_token_influence_max": float((y[:, keep] - changed_y[:, keep]).abs().max()),
              "logdet_influence_max": float((ld - changed_ld).abs().max()),
              "relative_reconstruction": float((recovered - x).norm() / x.norm()),
              "logdet_closure_max": float((ld + inverse_ld).abs().max()),
              "moderate_gaussian_mask_probability": moderate, "wide_gaussian_mask_probability": wide,
              "analytical_total_variation_lower_bound": wide - moderate}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
