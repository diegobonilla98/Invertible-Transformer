import json
from pathlib import Path

import torch

from src.candidates.harmonic_feature_edges import HarmonicFeatureEdges
from src.candidates.harmonic_phase_edges import HarmonicPhaseEdges, matching_order
from src.candidates.radial_topology_switch import RadialTopologySwitch
from src.evaluators.mathematics import jacobian


OUTPUT = Path(__file__).parent / "results" / "harmonic_graph_checks.json"
DTYPE = torch.float64


def randomize(model):
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.ndim >= 2:
                parameter.add_(0.4 * torch.randn_like(parameter))
    return model


def evaluate(model, x, independent):
    y, ld = model(x)
    inverse, il = model.inverse(y)
    latent, first = model.inverse(independent)
    reconstructed, second = model(latent)
    jf, ji = jacobian(model, x), jacobian(model.inverse, y)
    j_independent = jacobian(model.inverse, independent)
    spectrum = torch.linalg.svdvals(jf)
    rows = {"forward_inverse_max": float((inverse - x).detach().abs().max()),
            "independent_inverse_forward_max": float((reconstructed - independent).detach().abs().max()),
            "logdet_closure_max": max(float((ld + il).detach().abs()), float((first + second).detach().abs())),
            "forward_logdet_error": float((torch.linalg.slogdet(jf).logabsdet - ld).detach().abs()),
            "independent_inverse_logdet_error": float((torch.linalg.slogdet(j_independent).logabsdet - first).detach().abs()),
            "inverse_jacobian_product": float((ji @ jf - torch.eye(x.numel(), dtype=DTYPE)).detach().abs().max()),
            "condition": float((spectrum[0] / spectrum[-1]).detach())}
    assert max(value for name, value in rows.items() if name != "condition") < 1e-10
    return rows


def check_seam():
    model = randomize(RadialTopologySwitch(levels=(0, 1), threshold=0.5).double())
    with torch.no_grad():
        model.output.bias.fill_(0.63)
    x = torch.zeros(8, 2, dtype=DTYPE)
    x[:, 0] = 1
    eye = torch.eye(x.numel(), dtype=DTYPE)
    rows = []
    for perturbation in (0., -1e-7, 1e-7, -1e-5, 1e-5):
        state = (1 + perturbation) * x
        out, ld = model(state)
        change = float((out - state).detach().abs().max())
        derivative = float((jacobian(model, state) - eye).detach().abs().max())
        assert change <= 100 * perturbation**2 and derivative <= 100 * abs(perturbation)
        rows.append({"perturbation": perturbation, "upper_route": bool(model.route(state)), "displacement": change,
                     "derivative_residual": derivative, "logdet_abs": float(ld.detach().abs())})
    assert not rows[1]["upper_route"] and rows[2]["upper_route"]
    return rows


def cross_context():
    model = randomize(HarmonicFeatureEdges(8, topology="adjacent", order=2).double())
    x = torch.randn(10, 8, dtype=DTYPE)
    same = x.clone()
    same[-1, :2] = torch.stack((-x[-1, 1], x[-1, 0]))
    different = x.clone()
    different[-1, :2] *= 2.7
    y = model(x)[0]
    neutral = float((model(same)[0][:2] - y[:2]).detach().abs().max())
    effect = float((model(different)[0][:2] - y[:2]).detach().abs().max())
    assert neutral < 1e-12 and effect > 1e-5
    return {"remote_phase_only_effect": neutral, "remote_radius_effect": effect}


def check_matching():
    rows = []
    for n in range(1, 35):
        for level in range(8):
            permutation, count = matching_order(torch.arange(n), "butterfly", level)
            assert sorted(permutation.tolist()) == list(range(n))
            pairs = permutation[:2 * count].reshape(-1, 2)
            assert (pairs[:, 1] - pairs[:, 0] == 2**level).all()
            rows.append(count)
    return {"fixtures": len(rows), "matched_edges": sum(rows)}


def main():
    torch.manual_seed(7553)
    torch.set_num_threads(2)
    rows = {}
    for order in (1, 2):
        for coupling in (False, True):
            model = randomize(HarmonicPhaseEdges(level=1, order=order, coupling=coupling).double())
            sample = torch.randn(7, 2, dtype=DTYPE)
            sample[4, :] = 0
            sample[0, :] *= 1e100
            rows[f"pair-{order}-{coupling}"] = evaluate(model, sample, torch.randn(7, 2, dtype=DTYPE))
        normal = randomize(HarmonicFeatureEdges(4, level=0, order=order).double())
        rows[f"feature-{order}"] = evaluate(normal, torch.randn(5, 4, dtype=DTYPE), torch.randn(5, 4, dtype=DTYPE))
    switch = randomize(RadialTopologySwitch(levels=(0, 2), threshold=0.5).double())
    for scale in (.35, 2.0):
        x = scale * torch.randn(13, 2, dtype=DTYPE)
        observations = scale * torch.randn(13, 2, dtype=DTYPE)
        rows[f"route-{scale}"] = evaluate(switch, x, observations)
    result = {"torch": torch.__version__, "seed": 7553, "jacobians": rows, "seam": check_seam(),
              "context": cross_context(), "matching": check_matching()}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
