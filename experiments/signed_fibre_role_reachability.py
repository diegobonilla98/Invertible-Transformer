import json
import math
from pathlib import Path

import torch
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri

from src.candidates.signed_fibre_transport import SignedFibreTransport, hyperbolic_scaling
from src.evaluators.mathematics import jacobian


OUTPUT = Path(__file__).parent / "results" / "signed_fibre_role_reachability.json"
CONFIG = {
    "gauge": 0.65,
    "shift_cap": 1.0,
    "planning_iterations": 64,
    "test_seed": 96887,
    "probability_targets": [0.9, 0.8],
    "signed_shift_limit": 0.9,
    "signed_receiver_weight": 0.9,
    "hard_target_gaussian_correlation": 0.8,
}


def gauge_chart(receiver, active, gauge):
    return hyperbolic_scaling(receiver, -gauge * active.tanh())[0]


def shift_role(state, shift, gauge, swapped=False):
    ordered = state.flip(-1) if swapped else state
    receiver, active = ordered.unbind(-1)
    moved = active + shift
    first, log_slope = hyperbolic_scaling(receiver, gauge * (moved.tanh() - active.tanh()))
    result = torch.stack((first, moved), dim=-1)
    return (result.flip(-1) if swapped else result), log_slope.sum(dim=-1)


def log_abs_sinh(x):
    absolute = x.abs()
    return absolute + (-0.5 * (-2 * absolute).expm1()).log()


def signed_tanh_log_sinh(log_absolute, sign):
    return sign * (2 * log_absolute).sigmoid().sqrt()


def bridge_controls(source, target, gauge_a, gauge_b, iterations):
    a = gauge_chart(source[..., 0], source[..., 1], gauge_a)
    b = gauge_chart(target[..., 1], target[..., 0], gauge_b)
    alpha, beta = log_abs_sinh(a), log_abs_sinh(b)
    alpha_sign, beta_sign = a.sign(), b.sign()
    log_x = alpha
    for _ in range(iterations):
        log_z = beta + gauge_b * signed_tanh_log_sinh(log_x, alpha_sign)
        log_x = alpha + gauge_a * signed_tanh_log_sinh(log_z, beta_sign)
    x_tanh = signed_tanh_log_sinh(log_x, alpha_sign)
    log_z = beta + gauge_b * x_tanh
    z_tanh = signed_tanh_log_sinh(log_z, beta_sign)
    middle_x = hyperbolic_scaling(a, gauge_a * z_tanh)[0]
    middle_z = hyperbolic_scaling(b, gauge_b * x_tanh)[0]
    return middle_z - source[..., 1], target[..., 0] - middle_x


def scalar_h(x, time):
    absolute = abs(x)
    if absolute < 16:
        return math.asinh(math.exp(time) * math.sinh(x))
    scaled = -0.5 * math.exp(time) * math.expm1(-2 * absolute)
    displacement = math.log(math.hypot(math.exp(-absolute), scaled) + scaled)
    return math.copysign(absolute + displacement, x)


def displacement_gauge_bound(gauge, shift):
    return 2 * abs(gauge) * math.tanh(abs(shift) / 2)


def gaussian_integral(func, lower=-math.inf, upper=math.inf):
    return quad(lambda z: func(z) * math.exp(-0.5 * z**2) / math.sqrt(2 * math.pi), lower, upper,
                epsabs=1e-11, epsrel=1e-11)[0]


def build(shift, gauge, shift_limit=None, receiver_weight=0):
    limit = 1 + abs(shift) if shift_limit is None else shift_limit
    model = SignedFibreTransport(heads=1, width=1, gauge=gauge, shift_limit=limit).double()
    with torch.no_grad():
        model.project.weight.zero_()
        model.project.bias.zero_()
        model.output.weight[0, 0] = receiver_weight
        model.output.bias[0] = math.atanh(shift / limit)
    return model


@torch.no_grad()
def point_audit():
    generator = torch.Generator().manual_seed(CONFIG["test_seed"])
    configs = ((0.65, 0.65), (2, 2), (-2, 2), (0, 2))
    rows = {}
    for gauge_a, gauge_b in configs:
        cases = {}
        for tokens in (1, 17, 128):
            for magnitude in (1e-5, 1, 100):
                source = magnitude * torch.randn(4, tokens, 2, dtype=torch.float64, generator=generator)
                target = magnitude * torch.randn(4, tokens, 2, dtype=torch.float64, generator=generator)
                source[0, 0, 0] = 0
                target[1, 0, 1] = 0
                c, d = bridge_controls(source, target, gauge_a, gauge_b, CONFIG["planning_iterations"])
                middle, ld_a = shift_role(source, c, gauge_a)
                output, ld_b = shift_role(middle, d, gauge_b, swapped=True)
                second, ld_ib = shift_role(output, -d, gauge_b, swapped=True)
                closed, ld_ia = shift_role(second, -c, gauge_a)
                cases[f"{tokens}_{magnitude}"] = {
                    "endpoint_scaled_max": float(((output - target).abs() / (1 + target.abs())).max()),
                    "roundtrip_scaled_max": float(((closed - source).abs() / (1 + source.abs())).max()),
                    "ld_closure_max": float((ld_a + ld_b + ld_ia + ld_ib).abs().max()),
                }
        assert max(max(case.values()) for case in cases.values()) < 2e-11, cases
        rows[f"{gauge_a}_{gauge_b}"] = cases
    gauge = CONFIG["gauge"]
    cap = CONFIG["shift_cap"]
    p = torch.zeros(1, 2, dtype=torch.float64)
    middle, _ = shift_role(p, 0.9, gauge)
    before_last, _ = shift_role(middle, 0.7, gauge, swapped=True)
    q, ld_last = shift_role(before_last, 0.9, gauge)
    c, d = bridge_controls(p, q, gauge, gauge, CONFIG["planning_iterations"])
    two_role_max_z = scalar_h(cap, gauge * math.tanh(cap))
    sharp_sign_threshold = scalar_h(cap, displacement_gauge_bound(gauge, cap))
    assert float(q[0, 1]) > max(two_role_max_z, cap) and float(c.abs().max()) > cap
    adversarial_z = cap / 2
    threshold_points = torch.tensor([[sharp_sign_threshold - 1e-4, adversarial_z],
                                     [sharp_sign_threshold + 1e-4, adversarial_z]], dtype=torch.float64)
    small, _ = shift_role(threshold_points, -cap, gauge)
    threshold_test, _ = shift_role(small, -cap, gauge, swapped=True)
    assert float(threshold_test[0, 0]) < 0 < float(threshold_test[1, 0])
    sign_source = torch.tensor([[0.8, 1.8]], dtype=torch.float64)
    sign_middle, _ = shift_role(sign_source, -0.9, gauge)
    sign_before_last, _ = shift_role(sign_middle, -0.9, gauge, swapped=True)
    sign_target, _ = shift_role(sign_before_last, -0.9, gauge)
    assert float(sign_source[0, 1]) > sharp_sign_threshold and bool((sign_target < 0).all())
    return {"by_gauge_length_scale": rows, "three_layer_endpoint": q.flatten().tolist(),
            "two_layer_bridge_shifts": [float(c[0]), float(d[0])],
            "two_layer_bound_on_positive_z_from_origin": two_role_max_z,
            "three_layer_last_logdet": float(ld_last), "two_shift_sharp_raw_x_sign_threshold": sharp_sign_threshold,
            "two_shift_near_threshold_final_first_coordinates": threshold_test[:, 0].tolist(),
            "three_shift_double_sign_flip_source": sign_source.flatten().tolist(),
            "three_shift_double_sign_flip_target": sign_target.flatten().tolist()}


@torch.no_grad()
def probability_audit():
    gauge = CONFIG["gauge"]
    requested_x, requested_z = CONFIG["probability_targets"]
    c = float(ndtri(requested_z))
    delta = displacement_gauge_bound(gauge, c)

    def first_probability(d):
        return gaussian_integral(lambda z: ndtr(scalar_h(d, -gauge * (math.tanh(z + c) - math.tanh(z)))))

    q = float(ndtri(requested_x))
    d = brentq(lambda shift: first_probability(shift) - requested_x, q - delta - 0.01, q + delta + 0.01)
    u = torch.quasirandom.SobolEngine(2, scramble=True, seed=CONFIG["test_seed"]).draw_base2(16, dtype=torch.float64)
    source = torch.special.ndtri(u).unsqueeze(-2)
    a, b = build(c, gauge), build(d, gauge)
    middle, a_ld = a(source)
    ordered, b_ld = b(middle.flip(-1))
    actual = ordered.flip(-1)
    simple, ld_a = shift_role(source, c, gauge)
    simple, ld_b = shift_role(simple, d, gauge, swapped=True)
    map_parity = float((actual - simple).abs().max())
    ld_parity = float((a_ld + b_ld - ld_a - ld_b).abs().max())
    cap = CONFIG["shift_cap"]
    a_capped, b_half = build(c, gauge, cap), build(d / 2, gauge, cap)
    a_out, a_cap_ld = a_capped(source)
    b1_out, b1_cap_ld = b_half(a_out.flip(-1))
    b2_out, b2_cap_ld = b_half(b1_out)
    capped_parity = float((b2_out.flip(-1) - actual).abs().max())
    capped_ld_parity = float((a_cap_ld + b1_cap_ld + b2_cap_ld - a_ld - b_ld).abs().max())
    observed = (actual > 0).double().mean(dim=(0, 1))
    assert max(map_parity, ld_parity, capped_parity, capped_ld_parity) < 1e-12
    assert float((observed - torch.tensor([requested_x, requested_z])).abs().max()) < 0.001

    limit = CONFIG["signed_shift_limit"]
    weight = CONFIG["signed_receiver_weight"]
    assert gauge * limit * weight < 1

    def conditional_positive(z, bias):
        threshold = brentq(lambda x: x + limit * math.tanh(bias + weight * math.tanh(
            scalar_h(z, -gauge * math.tanh(x)))), -limit - 1e-8, limit + 1e-8)
        return float(ndtr(-threshold))

    bias = brentq(lambda offset: gaussian_integral(lambda z: conditional_positive(z, offset)) - 0.5, -4, 4)
    joint = gaussian_integral(lambda z: conditional_positive(z, bias), 0)
    model = build(limit * math.tanh(bias), gauge, shift_limit=limit, receiver_weight=weight)
    positive = model(source.flip(-1))[0].flip(-1) > 0
    empirical_signed = positive.double().mean(dim=(0, 1)).tolist()
    empirical_joint = float(positive.all(dim=-1).double().mean())
    assert abs(empirical_joint - joint) < 0.001
    rho = CONFIG["hard_target_gaussian_correlation"]
    sign_gap = math.asin(rho) / (2 * math.pi)
    return {
        "target_marginal_positivity": [requested_x, requested_z],
        "constant_shifts": [c, d],
        "quadrature_marginal_positivity": [first_probability(d), float(ndtr(c))],
        "qmc_marginal_positivity": observed.tolist(),
        "existing_layer_output_parity": map_parity,
        "existing_layer_ld_parity": ld_parity,
        "three_capped_layers_output_parity": capped_parity,
        "three_capped_layers_ld_parity": capped_ld_parity,
        "conditional_shift_calibrated_bias": bias,
        "conditional_shift_marginal_positivity_qmc": empirical_signed,
        "conditional_shift_joint_positive_quadrature": joint,
        "conditional_shift_joint_positive_qmc": empirical_joint,
        "two_constant_layer_tv_lower_bound_for_correlated_fair_gaussian": sign_gap / 3,
    }


def conditioning_audit():
    generator = torch.Generator().manual_seed(CONFIG["test_seed"])
    gauge = CONFIG["gauge"]
    point = torch.randn(13, 2, dtype=torch.float64, generator=generator)
    k = math.exp(2 * gauge) + gauge
    rows = {}
    for shift in (0.01, 1, 3, 10, 1e4):
        def direct(x):
            middle, a = shift_role(x, shift, gauge)
            moved, b = shift_role(middle, -0.8 * shift, gauge, swapped=True)
            return moved, a + b

        matrix = jacobian(direct, point)
        singular = torch.linalg.svdvals(matrix)
        rows[str(shift)] = {"min_singular": float(singular[-1]), "max_singular": float(singular[0]),
                            "ld_error": float((torch.linalg.slogdet(matrix).logabsdet - direct(point)[1]).abs())}
        assert float(singular[-1]) >= 1 / k**2 and float(singular[0]) <= k**2
    finite_point = torch.tensor([[0.7, 1]], dtype=torch.float32)
    forward, _ = shift_role(finite_point, 1e8, gauge)
    recovered, _ = shift_role(forward, -1e8, gauge)
    return {"two_layer_uniform_operator_norm_bound": k**2, "by_translation_size": rows,
            "float32_raw_active_error_for_1e8_shift": float((recovered - finite_point).abs()[0, 1])}


def run():
    torch.set_num_threads(2)
    output = {"config": CONFIG, "endpoints": point_audit(), "sign_probabilities": probability_audit(),
              "conditioning": conditioning_audit()}
    OUTPUT.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    run()
