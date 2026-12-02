import json
from pathlib import Path

import torch

from src.candidates.lorentz import LorentzAttention
from src.candidates.torus import TorusAttention
from src.evaluators.mathematics import directional_check, examine, jacobian, parameter_search, relative_error


ROOT = Path(__file__).parent / "results"


def cancellation_challenge(model):
    results = []
    for magnitude in (1, 16, 256, 4096, 65536):
        x = torch.tensor([[magnitude, 0.6], [magnitude, -0.6]], dtype=torch.float64)
        y, logdet = model(x)
        result = jacobian(model, x)
        singular = torch.linalg.svdvals(result)
        repeated = x[:1].expand(11, -1).float().clone()
        reduced_model = LorentzAttention(2, heads=1, kernel=model.kernel).float()
        reduced_model.load_state_dict(model.state_dict())
        y_repeated, ld_repeated = reduced_model(repeated)
        rec, ild = reduced_model.inverse(y_repeated)
        results.append({
            "magnitude": magnitude, "sigma_max": float(singular[0]), "sigma_min": float(singular[-1]),
            "condition": float(singular[0] / singular[-1]),
            "ldj_abs_error": float((logdet.detach() - torch.linalg.slogdet(result)[1]).abs()),
            "roundtrip": relative_error(model.inverse(y)[0], x),
            "fp32_repeated_roundtrip": relative_error(rec, repeated),
            "fp32_repeated_logdet_closure": float((ld_repeated + ild).abs().detach()),
        })
    return results


def main():
    torch.manual_seed(20261216)
    torch.set_num_threads(2)
    x = torch.randn(5, 5, dtype=torch.float64)
    target = torch.randn_like(x) * 1.4
    inputs = {
        "generic": x, "zero": torch.zeros_like(x), "repeated_tokens": x[[0, 0, 2, 2, 4]],
        "rank_one": x[:, :1] @ x[:1, :], "wide_magnitude": x * 64,
    }
    results = {"seed": 20261216, "torch": torch.__version__, "candidates": {}}
    for name, model in {
        "lorentz_linear": LorentzAttention(5, 2, "linear"),
        "lorentz_softmax": LorentzAttention(5, 2, "softmax"),
        "torus_linear": TorusAttention(5, heads=2, kernel="linear"),
        "torus_softmax": TorusAttention(5, heads=2, kernel="softmax"),
    }.items():
        model = model.double()
        cases = {label: examine(model, point, target) for label, point in inputs.items()}
        gradients = {"forward": directional_check(model, x), "inverse": directional_check(model, target, -1)}
        errors = (
            "inverse_forward_relative", "forward_inverse_independent_relative",
            "forward_logdet_error", "inverse_logdet_error", "logdet_closure", "inverse_jacobian_product_error",
        )
        maximum = max(record[key] for record in cases.values() for key in errors)
        assert maximum < 1e-6 and all(max(check.values()) < 2e-6 for check in gradients.values()), (
            name, maximum, gradients
        )
        results["candidates"][name] = {"cases": cases, "gradients": gradients}
        print(name, maximum, flush=True)
    for kernel in ("linear", "softmax"):
        model = LorentzAttention(2, 1, kernel).double()
        with torch.no_grad():
            model.readout.weight.fill_(0)
            model.readout.weight[0, 0] = 0.7
            model.readout.bias.zero_()
        results.setdefault("lorentz_unbounded_conditioning", {})[kernel] = cancellation_challenge(model)
    results["adversarial_conditioning"] = {}
    for name, model in {
        "lorentz_linear": LorentzAttention(2, 1),
        "torus_linear": TorusAttention(2, heads=1, kernel="linear"),
    }.items():
        model = model.double()
        results["adversarial_conditioning"][name] = parameter_search(
            model, [torch.randn(3, 2, dtype=torch.float64) for _ in range(2)], 18, True
        )
    ROOT.mkdir(exist_ok=True)
    path = ROOT / "stage_a_extended.json"
    path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
