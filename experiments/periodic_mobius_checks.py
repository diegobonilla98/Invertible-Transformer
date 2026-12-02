import hashlib
import json
import math
from pathlib import Path

import torch

from src.candidates.periodic_mobius import PeriodicMobius, phase_plane
from src.evaluators.mathematics import directional_check, jacobian


OUTPUT = Path(__file__).parent / "results" / "periodic_mobius_checks.json"


def max_error(first, second):
    return float((first - second).detach().abs().max())


def random_model(features, orders, **settings):
    model = PeriodicMobius(features, orders=orders, **settings).double()
    with torch.no_grad():
        model.project.weight.normal_()
        model.project.bias.normal_(std=0.3)
        model.readout.weight.normal_()
        model.base.normal_(std=0.6)
    return model


@torch.no_grad()
def audited_case(model, x, independent_y):
    y, logdet = model(x)
    rx, inverse_logdet = model.inverse(y)
    independent_x, il = model.inverse(independent_y)
    ry, independent_logdet = model(independent_x)
    jf, ji, jy = jacobian(model, x), jacobian(model.inverse, y), jacobian(model.inverse, independent_y)
    assert torch.linalg.slogdet(jf).sign == torch.linalg.slogdet(ji).sign == torch.linalg.slogdet(jy).sign == 1
    spectrum = torch.linalg.svdvals(jf)
    report = {"forward_inverse_max": max_error(ry, independent_y), "inverse_forward_max": max_error(rx, x),
              "forward_logdet_error": float((logdet - torch.linalg.slogdet(jf).logabsdet).abs()),
              "inverse_logdet_error": float((inverse_logdet - torch.linalg.slogdet(ji).logabsdet).abs()),
              "independent_inverse_logdet_error": float((il - torch.linalg.slogdet(jy).logabsdet).abs()),
              "logdet_closure": max(float((logdet + inverse_logdet).abs()), float((il + independent_logdet).abs())),
              "inverse_jacobian_product_max": max_error(ji @ jf, torch.eye(x.numel(), dtype=x.dtype))}
    assert max(report.values()) < 4e-12
    report.update(sigma_min=float(spectrum[-1]), sigma_max=float(spectrum[0]))
    return report


def jacobian_cases():
    results = {}
    for orders in ((1,), (2,), (1, 2), (2, 1)):
        model = random_model(3, orders, positional=True, shift=1, readout_scale=2.0)
        x, y = (torch.randn(7, 3, dtype=torch.float64) for _ in range(2))
        tested = audited_case(model, x, y)
        forward, inverse = directional_check(model, x), directional_check(model, y, -1)
        assert max(*forward.values(), *inverse.values()) < 2e-6
        tested.update(forward_gradients=forward, inverse_gradients=inverse)
        result = model(x)[0]
        assert torch.equal(result[0], x[0])
        paired_input = x.roll(-1, dims=-2)[:6].reshape(3, 2, 3)
        paired_output = result.detach().roll(-1, dims=-2)[:6].reshape(3, 2, 3)
        radius_error = max_error(paired_input.norm(dim=1), paired_output.norm(dim=1))
        assert radius_error < 2e-14
        tested["radius_invariance"] = radius_error
        x[0].zero_()
        x[1, 0] = x[2, 0] = 0
        x[1, 1], x[2, 1] = 1e200, -1e200
        x[1, 2], x[2, 2] = 1e-230, -1e-230
        results[str(orders)] = {"normal": tested, "zero_and_extreme": audited_case(model, x, y)}
    return results


def population_gap():
    angles = 2 * math.pi * torch.arange(2048, dtype=torch.float64) / 2048
    uniform = torch.polar(torch.ones_like(angles), angles)
    A = torch.tensor([0.58, -0.21], dtype=torch.float64)
    a = torch.complex(*A.unbind())
    report = {}
    for order in (1, 2):
        left, right, ld = phase_plane(uniform.real, uniform.imag, A, order)
        observed = torch.complex(left, right)
        d = 1 + a.conj() * uniform.pow(order)
        reference = uniform * torch.exp((-2j / order) * torch.angle(d))
        errors = [max_error(observed, reference), abs(complex(observed.pow(order).mean() - a))]
        expected_gap = -math.log1p(-float(a.abs().square()))
        assert abs(float(ld.mean()) + expected_gap) < 3e-15
        if order == 2:
            errors.append(abs(complex(observed.mean())))
            for b in (0, 0.1, 0.35 + 0.2j, 0.55 - 0.11j, 0.7j, -0.88):
                ll = math.log1p(-abs(b)**2) - 2 * (1 - complex(b).conjugate() * observed).abs().log()
                predicted = math.log1p(-abs(b)**2) - math.log(abs(1 - complex(b).conjugate()**2 * complex(a)))
                assert abs(float(ll.mean()) - predicted) < 4e-15
                assert float(ll.mean()) <= 1e-15
        assert max(errors) < 3e-15
        report[str(order)] = {"amplitude_modulus": float(a.abs()), "max_scalar_reference_error": errors[0],
                              "mean_first_harmonic_magnitude": float(observed.mean().abs()),
                              "mean_lifted_harmonic_magnitude": float(observed.pow(order).mean().abs()),
                              "kl_target_uniform_nats": expected_gap}
    return report


def remote_radii_and_angular_blindness():
    model = random_model(2, (1, 2), positional=True, readout_scale=2.0)
    x = torch.tensor([[0.5, 0.8], [-0.8, 0.4], [0.7, -0.4], [0.8, 0.9], [0.4, 0.1], [1.1, -0.5]],
                     dtype=torch.float64)
    y = model(x)[0]
    changed = x.clone()
    changed[2:4, 0] *= 2
    radius_effect = max_error(y[:2], model(changed)[0][:2])
    changed[2, 0], changed[3, 0] = -x[3, 0], x[2, 0]
    angular_effect = max_error(y[:2], model(changed)[0][:2])
    assert radius_effect > 1e-4 and angular_effect < 1e-14
    ambient = jacobian(model, x)
    cross = ambient[:4, 4:8]
    tangent = torch.cat((-x[3].diag(), x[2].diag()), dim=0)
    tangent_error = float((cross @ tangent).abs().max())
    assert tangent_error < 1e-14
    initial = PeriodicMobius(2).double()
    default, logdet = initial(x)
    assert torch.equal(default, x) and logdet == 0
    return {"radial_foreign_intervention": radius_effect, "angular_foreign_intervention": angular_effect,
            "differential_remote_tangential_null_error": tangent_error}


def bracket_witness():
    theta = 2 * math.pi * torch.arange(2048, dtype=torch.float64) / 2048
    phase = torch.polar(torch.ones_like(theta), theta)
    target = 0.5 * (3 * theta).sin() - 1.5 * theta.sin()
    report = []
    for step in (0.1, 0.05, 0.025, 0.0125):
        x, y = phase.real, phase.imag
        for order, signed_step in ((1, step), (2, step), (1, -step), (2, -step)):
            amplitude = theta.new_tensor((-math.tanh(order * signed_step / 2), 0.0))
            x, y, _ = phase_plane(x, y, amplitude, order)
        change = (torch.complex(x, y) * phase.conj()).angle() / step**2
        report.append({"step": step, "normalized_bracket_max_error": max_error(change, target),
                       "third_sine_coefficient": float(2 * (change * (3 * theta).sin()).mean())})
    errors = [row["normalized_bracket_max_error"] for row in report]
    assert all(a > 1.6 * b for a, b in zip(errors, errors[1:]))
    assert abs(report[-1]["third_sine_coefficient"] - 0.5) < 0.01
    return report


def main():
    torch.manual_seed(20261202)
    torch.set_num_threads(2)
    source = Path(__file__).parents[1] / "src" / "candidates" / "periodic_mobius.py"
    audit = {"torch": torch.__version__, "device": "cpu", "threads": 2, "seed": 20261202,
             "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
             "evaluator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             "jacobians": jacobian_cases(), "population_gap": population_gap(), "bracket": bracket_witness(),
             "remote_interventions": remote_radii_and_angular_blindness()}
    OUTPUT.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
