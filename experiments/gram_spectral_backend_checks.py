import json
from pathlib import Path

import torch

from src.candidates.singular_value import SingularValueTransport


OUTPUT = Path(__file__).parent / "results" / "gram_spectral_backend_checks.json"


def observe(model, independent, probe, inverse):
    x = independent.detach().clone().requires_grad_()
    operation = model.inverse if inverse else model
    y, logdet = operation(x)
    closed = model(y)[0] if inverse else model.inverse(y)[0]
    loss = (probe * y).sum() + logdet.mean() * 0.13
    dx, da = torch.autograd.grad(loss, (x, model.shape))
    return y.detach(), logdet.detach(), dx.detach(), da.detach(), closed.detach() - independent


def main():
    torch.manual_seed(754181)
    torch.set_num_threads(2)
    dtype = torch.float64
    repeated = torch.zeros(7, 5, dtype=dtype)
    repeated[:5] = torch.diag(torch.tensor([2., 2., 0.5, 0., 0.], dtype=dtype))
    samples = {
        "tall": torch.randn(4, 9, 5, dtype=dtype),
        "wide": torch.randn(3, 5, 9, dtype=dtype),
        "repeated_and_zero": repeated,
        "near_repeated": repeated + torch.randn_like(repeated) * 1e-10,
        "all_zero": torch.zeros_like(repeated),
        "large_full_rank": 1e40 * torch.randn(7, 5, dtype=dtype),
    }
    results = []
    for level in (0.54, 1.0, 1.62):
        source = SingularValueTransport(initial_a=level).double()
        gram = SingularValueTransport(initial_a=level, backend="gram").double()
        gram.load_state_dict(source.state_dict())
        for label, inputs in samples.items():
            probe = torch.randn_like(inputs)
            for inverse in (False, True):
                reference = observe(source, inputs, probe, inverse)
                result = observe(gram, inputs, probe, inverse)
                scaled_errors = [float((entry - target).norm() / (1 + target.norm()))
                                 for entry, target in zip(result[:4], reference[:4])]
                reconstruction = float(result[4].norm() / (1 + inputs.norm()))
                assert max(scaled_errors) < 3e-13 and reconstruction < 3e-13, (label, level, inverse, scaled_errors)
                results.append({"case": label, "a": level, "inverse": inverse,
                                "scaled_errors_y_ld_xgrad_agrad": scaled_errors, "roundtrip": reconstruction})
    OUTPUT.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print({"cases": len(results), "worst_scaled_error": max(max(row["scaled_errors_y_ld_xgrad_agrad"])
                                                           for row in results)}, flush=True)


if __name__ == "__main__":
    main()
