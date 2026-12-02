import json
from pathlib import Path

import torch

from src.architectures.pair_transformer import pair_transformer
from src.candidates.projective_pair import ProjectivePairAttention
from src.candidates.radial_pair import RadialPairAttention
from src.evaluators.mathematics import relative_error


ROOT = Path(__file__).parent / "results"


def check_low_precision():
    cases = []
    for mode in ("amplitude", "angular_amplitude", "projective"):
        for dtype in (torch.float16, torch.bfloat16):
            model = pair_transformer(8, 3, mode=mode).to(dtype=dtype)
            x = torch.randn(4, 7, 8).to(dtype)
            fixed_state, logdet = model(x)
            inverse, inverse_logdet = model.inverse(fixed_state)
            independent = torch.randn_like(x)
            independent_roundtrip = model(model.inverse(independent)[0])[0]
            row = {
                "mode": mode, "dtype": str(dtype), "state_dtype_retained": fixed_state.dtype == dtype,
                "logdet_dtype": str(logdet.dtype),
                "forward_inverse": relative_error(inverse.float(), x.float()),
                "inverse_forward_independent": relative_error(independent_roundtrip.float(), independent.float()),
                "max_logdet_closure": float((logdet + inverse_logdet).abs().max()),
            }
            assert row["state_dtype_retained"] and max(row["forward_inverse"], row["inverse_forward_independent"]) < 0.02
            cases.append(row)
    return cases


def check_near_sharp_limit():
    cases = []
    for factory in (RadialPairAttention, ProjectivePairAttention):
        model = factory(2, width=2, kernel="linear", limit=1 - 1e-10, damp_context=False)
        model.local.fill_(-500)
        if isinstance(model, ProjectivePairAttention):
            model.read_direction.zero_()
            model.write_direction.zero_()
            model.read_direction[..., 0] = 1e16
            model.write_direction[..., 0] = 1e16
        x = torch.tensor([[1e8, 0.0], [1e-5, 0.0]], dtype=torch.float32)
        y, logdet = model(x)
        inverse, inverse_logdet = model.inverse(y)
        assert torch.isfinite(y).all() and torch.isfinite(inverse).all()
        assert torch.isfinite(logdet) and torch.isfinite(inverse_logdet)
        cases.append({
            "mode": factory.__name__, "limit": 1 - 1e-10, "logdet_dtype": str(logdet.dtype),
            "roundtrip": relative_error(inverse, x), "logdet_closure": float((logdet + inverse_logdet).abs()),
        })
    return cases


@torch.no_grad()
def main():
    torch.manual_seed(98518)
    torch.set_num_threads(2)
    values = {"low_precision_models": check_low_precision(), "near_sharp_limit": check_near_sharp_limit()}
    (ROOT / "precision_paths.json").write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")
    print(values)


if __name__ == "__main__":
    main()
