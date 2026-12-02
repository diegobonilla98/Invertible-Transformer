import json
from pathlib import Path

import numpy as np


OUTPUT = Path(__file__).parent / "results" / "harmonic_phase_density_checks.json"
POINTS = 8192
TARGETS = (0j, 0.41 + 0.3j, -0.65 + 0.24j, 0.88j)
MODELS = (0j, 0.19j, 0.62 - 0.29j, -0.86 + 0.08j)


def density(u, center, order):
    return (1 - abs(center)**2) / abs(1 - center.conjugate() * u**order)**2


def lift(u, center):
    factor = 1 + center.conjugate() * u**2
    return u * factor.conjugate() / abs(factor)


def evaluate(u, center):
    weights = density(u, center, 2)
    images = lift(u, center)
    raw_square = (u**2 + center) / (1 + center.conjugate() * u**2)
    roundtrip = lift(images, -center)
    independent_roundtrip = lift(lift(u, -center), center)
    naive = np.sqrt(raw_square)
    half = len(u) // 2
    target_kl = -np.log1p(-abs(center)**2)
    values = []
    for model in MODELS:
        log_ratio = np.log(weights) - np.log(density(u, model, 1))
        numerical_kl = (weights * log_ratio).mean()
        analytic_kl = target_kl - np.log1p(-abs(model)**2) + np.log(abs(1 - model.conjugate()**2 * center))
        np.testing.assert_allclose(analytic_kl, numerical_kl, rtol=0, atol=1e-12)
        values.append({"model": [model.real, model.imag], "quadrature_kl": float(numerical_kl),
                       "analytic_kl": float(analytic_kl)})
    residuals = {"normalization": float(abs(weights.mean() - 1)),
                 "first_moment": float(abs((weights * u).mean())),
                 "second_moment": float(abs((weights * u**2).mean() - center)),
                 "lifted_second_moment": float(abs((images**2).mean() - center)),
                 "forward_inverse": float(abs(roundtrip - u).max()),
                 "independent_inverse_forward": float(abs(independent_roundtrip - u).max()),
                 "covering_error": float(abs(images**2 - raw_square).max()),
                 "antipodal_error": float(abs(images[:half] + images[half:]).max()),
                 "naive_principal_root_alias_fraction": float((abs(naive[:half] - naive[half:]) < 1e-12).mean())}
    assert max(value for name, value in residuals.items() if not name.startswith("naive")) < 1e-12
    assert residuals["naive_principal_root_alias_fraction"] > 0.999
    assert all(value["quadrature_kl"] > values[0]["quadrature_kl"] for value in values[1:])
    return {"target": [center.real, center.imag], "uniform_optimum_kl": float(target_kl),
            "checks": residuals, "first_harmonic_controls": values}


def main():
    unit = np.exp(2j * np.pi * (np.arange(POINTS) + 0.37) / POINTS)
    rows = [evaluate(unit, center) for center in TARGETS]
    result = {"numpy": np.__version__, "quadrature_points": POINTS, "rows": rows}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
