import json
import math
from pathlib import Path

import torch

from src.candidates.grouped_quadratic_fibre import quadratic_spline_displacement
from src.candidates.large_motion import large_motion_transport


OUTPUT = Path(__file__).parent / "results" / "large_motion_checks.json"
DTYPE = torch.float64


def displacement_bound(bins, cap):
    interior = bins - 1
    change = interior // 2
    slope = cap * (1 - change / interior)
    peak_x = -1 + 2 * (change + slope / cap) / bins
    peak_shift = (2 * cap / bins) * change * (interior - change) / interior * (1 - 1 / (2 * interior))
    return change, peak_x, peak_shift


def legacy_check():
    cases = {}
    for bins in (3, 4, 6, 8, 12, 24):
        half, location, value = displacement_bound(bins, 0.8)
        logits = torch.full((1, bins - 1), -22., dtype=DTYPE)
        logits[..., :half] = 22.
        found, _ = quadratic_spline_displacement(torch.tensor([location], dtype=DTYPE), logits, 1, 1, .8, 1)
        assert abs(float(found) - value) < 2e-15
        x = torch.linspace(-1, 1, 101, dtype=DTYPE)
        table_starts = [torch.full((1, bins - 1), 0.8, dtype=DTYPE) for _ in range(bins)]
        for split, table in enumerate(table_starts):
            table[..., :split] = 22.
            table[..., split:] = -22.
        table = torch.cat(table_starts).unsqueeze(1).expand(-1, len(x), -1).contiguous()
        observed, _ = quadratic_spline_displacement(x.expand(bins, -1), table, 1, 1, .8, 1)
        assert float(observed.abs().max()) <= value + 1e-14
        a = .8 * (1 - half / (bins - 1))
        b = .8 * half / (bins - 1)
        envelope = .8 * (1 - 1 / (bins - 1))
        cases[str(bins)] = {"old_peak_location": location, "old_peak_supremum": value,
                            "old_peak_map_slopes": [1 - b, 1 + a],
                            "old_family_realized_slope_envelope": [1 - envelope, 1 + envelope],
                            "new_same_family_envelope_peak": .9 * envelope,
                            "new_same_peak_map_slopes": .9 * 2 * a * b / (a + b)}
    return cases


def symmetric_b6_check():
    x = torch.linspace(-1.3, 1.3, 721, dtype=DTYPE).expand(13, -1)
    signed_logit = torch.linspace(-3, 3, 13, dtype=DTYPE)[:, None]
    sign_pattern = torch.tensor([1, 1, 0, -1, -1], dtype=DTYPE)
    logits = (signed_logit[..., None] * sign_pattern).expand(-1, x.shape[-1], -1).contiguous()
    gain = .4 * signed_logit.tanh()
    errors = []
    for direction in (1, -1):
        legacy = quadratic_spline_displacement(x, logits, 1, 1, .8, direction)
        compact = large_motion_transport(x, gain, direction, collar=1/3)
        errors.extend(float((old[..., 0] - new).abs().max()) for old, new in zip(legacy, compact, strict=True))
    assert max(errors) < 1e-13
    return {"same_literal_b6_map_max_error": max(errors),
            "same_gain_and_arithmetic_old_style_peak": .64 * (2/3),
            "same_gain_and_arithmetic_narrow_collar_peak": .64 * .9,
            "same_gain_and_arithmetic_ratio": 1.35}


def precision_checks(dtype, generator):
    base = torch.linspace(-1.2, 1.2, 4097, dtype=dtype).unsqueeze(0)
    gain = torch.linspace(-.8, .8, 41, dtype=dtype).unsqueeze(1)
    outcomes = []
    for bound in (.21, 1., 5.):
        points = base * bound
        independent = ((torch.rand(points.shape, dtype=dtype, generator=generator) - .5) * 2.4) * bound
        for collar in (.025, .1, 1/3):
            shift, logdet = large_motion_transport(points, gain, 1, bound=bound, collar=collar)
            reverse, ld_reverse = large_motion_transport(points + shift, gain, -1, bound=bound, collar=collar)
            source, ld_source = large_motion_transport(independent, gain, -1, bound=bound, collar=collar)
            moved, ld_moved = large_motion_transport(independent + source, gain, 1, bound=bound, collar=collar)
            outcomes.append({"bound": bound, "collar": collar,
                             "input_roundtrip_max_abs": float((shift + reverse).abs().max()),
                             "independent_output_roundtrip_max_abs": float((source + moved).abs().max()),
                             "logdet_closure_max_abs": float((logdet + ld_reverse).abs().max()),
                             "independent_logdet_closure_max_abs": float((ld_source + ld_moved).abs().max()),
                             "max_abs_shift": float(shift.abs().max())})
    errors = {name: max(row[name] for row in outcomes)
              for name in ("input_roundtrip_max_abs", "independent_output_roundtrip_max_abs",
                           "logdet_closure_max_abs", "independent_logdet_closure_max_abs")}
    assert max(errors.values()) < (2e-12 if dtype == torch.float64 else 2e-4)
    return errors | {"fixtures": outcomes}


def gradient_checks():
    x = torch.tensor([-1.01, -1., -.96, -.93, -.5, -.11, -.09, -.001, 0., .001, .09, .11, .5, .93, .96,
                      1., 1.01], dtype=DTYPE)
    gain = torch.full_like(x, 0.64)
    tangent = torch.ones_like(x)
    delta, analytic = large_motion_transport(x, gain, 1)
    mapping = lambda point, amplitude: point + large_motion_transport(point, amplitude, 1)[0]
    derivative = torch.func.jvp(lambda point: mapping(point, gain), (x,), (tangent,))[1]
    inverse = lambda point: point + large_motion_transport(point, gain, -1)[0]
    derivative_inv = torch.func.jvp(inverse, (x + delta,), (tangent,))[1]
    assert (derivative.log() - analytic).abs().max() < 3e-15
    assert (derivative_inv * derivative - 1).abs().max() < 5e-14
    derivative_gain = torch.func.jvp(lambda amplitude: mapping(x, amplitude), (gain,), (tangent,))[1]
    finite_gain = (mapping(x, gain + 1e-6) - mapping(x, gain - 1e-6)) / 2e-6
    ld_jvp = torch.func.jvp(lambda point: large_motion_transport(point, gain, 1)[1], (x,), (tangent,))[1]
    center = int((x == 0).nonzero()[0])
    assert abs(float(ld_jvp[center]) + 6.4) < 1e-13
    assert (finite_gain - derivative_gain).abs().max() < 2e-10
    return {"forward_autodiff_logdet_max_abs": float((derivative.log() - analytic).abs().max()),
            "inverse_autodiff_product_max_abs": float((derivative_inv * derivative - 1).abs().max()),
            "parameter_finite_difference_max_abs": float((finite_gain - derivative_gain).abs().max()),
            "central_logdet_input_gradient": float(ld_jvp[center])}


def asymmetric_check():
    lower, upper = .68, 1.48
    a, b = upper - 1, 1 - lower
    left, right = 2 * b / (a + b), 2 * a / (a + b)
    center = left - 1
    peak = .9 * a * left
    x = torch.linspace(-1.2, 1.2, 2001, dtype=DTYPE)

    def apply(state, direction):
        split = center if direction == 1 else center + peak
        width = torch.where(state <= split, torch.full_like(state, left), torch.full_like(state, right))
        gain = torch.where(state <= split, torch.full_like(state, a), torch.full_like(state, b))
        delta, logdet = large_motion_transport((state - center) / width, gain, direction)
        return state + width * delta, logdet

    moved, logdet = apply(x, 1)
    restored, opposite = apply(moved, -1)
    center_x = torch.tensor([center], dtype=DTYPE)
    max_shift = float((apply(center_x, 1)[0] - center_x).max())
    assert abs(max_shift - peak) < 1e-14
    assert (restored - x).abs().max() < 1e-14
    assert (logdet + opposite).abs().max() < 1e-13
    return {"individual_slope_window": [lower, upper],
            "measured_slopes": [float(logdet.exp().min()), float(logdet.exp().max())],
            "peak_displacement": max_shift, "upper_bound": 2 * a * b / (a + b)}


def contextual_shear():
    output = {}
    for collar in (.1, 1/3):
        bound, cap, readout_gain = 1.9, .64, 3.5

        def direct(point):
            z, x = point.unbind()
            delta, _ = large_motion_transport(x, cap * (readout_gain * z).tanh(), 1, bound=bound, collar=collar)
            return torch.stack((z, x + delta))

        jacobian = torch.func.jacrev(direct)(torch.zeros(2, dtype=DTYPE))
        expected = bound * cap * readout_gain * (1 - collar)
        assert abs(float(jacobian[1, 0]) - expected) < 2e-14
        assert torch.linalg.det(jacobian) == 1
        exact_condition = math.exp(2 * math.asinh(expected / 2))
        assert abs(float(torch.linalg.cond(jacobian)) - exact_condition) < 2e-14
        output[str(collar)] = {"scalar_local_determinant": 1.0, "ambient_condition": exact_condition,
                               "cross_context_shear": expected}
    return output


def main():
    torch.set_num_threads(1)
    generator = torch.Generator(device="cpu").manual_seed(44929)
    results = {"legacy": legacy_check(), "equal_cost_b6": symmetric_b6_check(),
               "precision": {str(dtype): precision_checks(dtype, generator)
                             for dtype in (torch.float64, torch.float32)},
               "derivatives": gradient_checks(), "matched_individual_asymmetric": asymmetric_check(),
               "contextual_condition": contextual_shear()}
    OUTPUT.write_text(json.dumps(results, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
