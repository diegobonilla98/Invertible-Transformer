import json
import math
from pathlib import Path

import numpy as np
import torch

from src.candidates.adaptive_hyperedge_phase import AdaptiveHyperedgePhase
from src.evaluators.mathematics import directional_check


OUTPUT = Path(__file__).parent / "results" / "adaptive_hyperedge_phase_checks.json"
SEED = 64112
DAMPING = 0.15
WIDTHS = (2, 4, 16, 256)


def chart(group_size=None, *, contextual=False):
    model = AdaptiveHyperedgePhase(group_size=group_size, heads=2, width=5, damping=DAMPING,
                                   positional=True, readout_scale=2.0).double()
    with torch.no_grad():
        model.base.copy_(torch.tensor([0.63, -0.37], dtype=torch.float64))
        if contextual:
            model.project.weight.normal_()
            model.project.bias.normal_(std=0.25)
            model.readout.weight.normal_()
    return model


def reference(x, gain, damping, direction):
    state = x.numpy()[:, 0] + 1j * x.numpy()[:, 1]
    sign = np.where(np.arange(len(state)) % 2, -1, 1)
    radius = abs(state)
    unit = state / radius
    phase = np.prod(np.where(sign > 0, unit, np.conj(unit)))
    weight = radius**-2
    split = sign * weight / weight.sum()
    guard = 1 / (1 + damping * (np.mean(radius**-1) + np.mean(radius**2)))
    amplitude = direction * gain * guard
    factor = 1 + amplitude.conjugate() * phase
    output = state * np.exp(-2j * split * np.angle(factor))
    logdet = math.log1p(-abs(amplitude)**2) - 2 * math.log(abs(factor))
    return torch.from_numpy(np.stack((output.real, output.imag), axis=-1)), logdet


def jacobian(transform, x):
    return torch.autograd.functional.jacobian(lambda v: transform(v)[0], x, vectorize=True).reshape(x.numel(), x.numel())


def max_error(first, second):
    return float((first - second).detach().abs().max())


@torch.no_grad()
def audited_case(model, x, independent):
    y, logdet = model(x)
    restored, inverse_logdet = model.inverse(y)
    latent, other_inverse_ld = model.inverse(independent)
    replayed, other_forward_ld = model(latent)
    jf, ji = jacobian(model, x), jacobian(model.inverse, y)
    independent_ji = jacobian(model.inverse, independent)
    signs = [torch.linalg.slogdet(matrix).sign.item() for matrix in (jf, ji, independent_ji)]
    assert signs == [1, 1, 1]
    observations = {
        "forward_inverse_max": max_error(restored, x),
        "independent_inverse_forward_max": max_error(replayed, independent),
        "forward_logdet_error": max_error(logdet, torch.linalg.slogdet(jf).logabsdet),
        "inverse_logdet_error": max_error(inverse_logdet, torch.linalg.slogdet(ji).logabsdet),
        "independent_inverse_logdet_error": max_error(other_inverse_ld, torch.linalg.slogdet(independent_ji).logabsdet),
        "logdet_closure_max": max(float((logdet + inverse_logdet).abs()), float((other_inverse_ld + other_forward_ld).abs())),
        "inverse_jacobian_product_max": max_error(ji @ jf, torch.eye(x.numel(), dtype=x.dtype)),
    }
    assert max(observations.values()) < 4e-11
    singular = torch.linalg.svdvals(jf)
    observations.update({"sigma_min": float(singular[-1]), "sigma_max": float(singular[0])})
    return observations


def width_cases():
    cases = []
    for width in WIDTHS:
        model = chart()
        x, y = (torch.randn(width, 2, dtype=torch.float64) for _ in range(2))
        report = audited_case(model, x, y)
        with torch.no_grad():
            base = torch.complex(*model.base.unbind())
            amplitude = complex(model.limit * base / torch.sqrt(1 + base.abs().square()))
            for name, state, direction, transform in (("forward", x, 1, model), ("inverse", y, -1, model.inverse)):
                expected, expected_ld = reference(state, amplitude, model.damping, direction)
                state_hat, ld = transform(state)
                errors = [max_error(state_hat, expected), abs(float(ld) - expected_ld)]
                assert max(errors) < 4e-12
                report[name + "_scalar_reference_max"] = max(errors)
        checks = [directional_check(model, x), directional_check(model, y, -1)]
        assert max(error for check in checks for error in check.values()) < 3e-7
        cases.append({"planes": width, "audit": report, "directional_checks": checks})
    return cases


def grouped_and_stratified():
    model = chart(4, contextual=True)
    x, y = (torch.randn(9, 4, dtype=torch.float64) for _ in range(2))
    group_audit = audited_case(model, x, y)
    directional = [directional_check(model, state, direction) for direction, state in ((1, x), (-1, y))]
    assert max(error for check in directional for error in check.values()) < 2e-7
    assert max_error(model(x)[0], x) > 1e-4
    batch = torch.stack((x, y)).repeat(3, 1, 1, 1).transpose(0, 1)
    mapped, logdet = model(batch)
    rebuilt = model.inverse(mapped)[0]
    assert mapped.shape == batch.shape and logdet.shape == batch.shape[:-2]
    assert max_error(batch, rebuilt) < 1e-12
    zero = x.clone()
    zero[0, :2].zero_()
    resumed, _ = model(zero)
    assert torch.equal(resumed[:2], zero[:2])
    zero_audit = audited_case(model, zero, y)
    small = x.clone()
    small[0, :2] = torch.tensor([1e-200, -2e-200], dtype=torch.float64)
    large = small.clone()
    large[1, 2:] = torch.tensor([1e200, -2e200], dtype=torch.float64)
    extremes = []
    with torch.no_grad():
        for state in (small, large):
            output, ld = model(state)
            inversed, ild = model.inverse(output)
            difference = ((inversed - state) / state.abs().clamp_min(1)).abs().max()
            assert output.isfinite().all() and ld.isfinite() and ild.isfinite()
            assert difference < 2e-12
            extremes.append({"relative_roundtrip_max": float(difference), "logdet_closure": float(abs(ld + ild))})
    remote = x.clone()
    remote[-1] *= 3
    angular_only = x.clone()
    angular_only[-1] = torch.stack((-x[-1, 1], x[-1, 0], -x[-1, 3], x[-1, 2]))
    return {"noncontiguous_batch_roundtrip": max_error(batch, rebuilt), "grouped_audit": group_audit,
            "contextual_directional_checks": directional,
            "zero_group_audit": zero_audit, "extreme_trials": extremes,
            "remote_radius_effect": max_error(model(x)[0][:2], model(remote)[0][:2]),
            "remote_phase_effect": max_error(model(x)[0][:2], model(angular_only)[0][:2])}


@torch.no_grad()
def rayleigh_guards():
    cases = []
    model = chart()
    reference_limit = 1 / (1 + DAMPING * (math.sqrt(math.pi / 2) + 2))
    for order in WIDTHS:
        x = torch.randn(4096, order, 2, dtype=torch.float64)
        r = x.square().sum(-1).sqrt()
        t = r.square() / (1 + r.square())
        evaluated = model.radius_guard(x).squeeze(-1)
        independent = 1 / (1 + DAMPING * (r.reciprocal().mean(-1) + r.square().mean(-1)))
        assert max_error(evaluated, independent) < 1e-13
        normalized_uniform_split = (r.square().mean(-1) * r.reciprocal().square().mean(-1)).sqrt()
        cases.append({"planes": order, "guard_median": float(evaluated.median()),
                      "uniform_split_condition_factor_median": float(normalized_uniform_split.median()),
                      "product_guard_median_log10": float((4 * t * (1 - t)).log10().sum(-1).median())})
    assert abs(cases[-1]["guard_median"] - reference_limit) < 0.025
    return {"samples_per_width": 4096, "analytic_rayleigh_guard_limit": reference_limit, "cases": cases}


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    result = {"seed": SEED, "device": "cpu", "torch": torch.__version__, "numpy": np.__version__,
              "widths": width_cases(), "grouped": grouped_and_stratified(), "rayleigh": rayleigh_guards()}
    assert result["grouped"]["remote_radius_effect"] > 1e-5
    assert result["grouped"]["remote_phase_effect"] < 1e-12
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
