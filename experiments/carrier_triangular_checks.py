import math
from pathlib import Path

import torch

from experiments.banded_pair_polar_checks import repeated_frames
from experiments.stage_d_signed_carrier_fit import CANDIDATES
from experiments.stage_e_noaa_wind import write
from src.candidates.attention_kernel import bounded_attention
from src.candidates.carrier_triangular_banded import (
    CarrierTriangularBandedTransport, carry_context, padded_walsh, walsh_matrix,
)
from src.evaluators.mathematics import directional_check, examine, jacobian


OUTPUT = Path(__file__).parent / "results" / "carrier_triangular_checks.json"


def check_walsh(generator):
    results = {}
    for length in (1, 2, 5, 16, 24, 33, 99, 513):
        state = torch.randn((2, 3, length, 8), generator=generator, dtype=torch.float64, requires_grad=True)
        weight = torch.randn(state.shape, generator=generator, dtype=state.dtype)
        matrix = walsh_matrix(length)
        expected = matrix @ state
        actual = padded_walsh(state)
        gradient, = torch.autograd.grad((actual * weight).sum(), state)
        error = float((actual - expected).abs().max().detach())
        grad_error = float((gradient - matrix.mT @ weight).abs().max())
        operator_norm = float(torch.linalg.matrix_norm(matrix, ord=2))
        assert max(error, grad_error) < 1e-13 and operator_norm < 1 + 1e-12
        results[length] = {"value_max_abs": error, "vjp_max_abs": grad_error, "operator_norm": operator_norm}
    return results


def check_centering(generator):
    parts = torch.rand((3, 2, 24, 7), generator=generator, dtype=torch.float64) * 2 - 1
    query, key, value = parts.unbind(0)
    results = {}
    for name in CANDIDATES:
        output = carry_context(query, key, value, name)
        baseline = bounded_attention(query, key, value, "linear") if name == "carrier_hybrid" else value
        error = float((output.mean(dim=-2) - baseline.mean(dim=-2)).abs().max())
        constant = value[..., :1, :].expand_as(value)
        constant_error = float((carry_context(query, key, constant, name) - constant).abs().max())
        assert max(error, constant_error) < 1e-13
        results[name] = {"mean_max_abs": error, "constant_value_max_abs": constant_error}
    return results


def check_fixed_payload_cuts(generator):
    rows = []
    for count in (16, 24, 32, 63, 128, 225):
        padded = 1 << (count - 1).bit_length()
        width = padded // 4
        donor = slice(0, width)
        receiver = slice(width, 2 * width)
        query = torch.rand((count, 1), generator=generator, dtype=torch.float64) * 2 - 1
        key = torch.rand((count, 1), generator=generator, dtype=torch.float64) * 2 - 1
        val = torch.rand((count, 1), generator=generator, dtype=torch.float64) * 0.02 - 0.01
        payload_jac = torch.func.jacrev(lambda p: carry_context(query, key, p, "carrier_adaptive"))(val)
        singular = torch.linalg.svdvals(payload_jac[receiver, 0, donor, 0])
        strongest_min = float(singular[:width - 2][-1])
        mapped = walsh_matrix(count)
        contrasted = val - val.mean()
        guard_mag = torch.maximum((mapped @ contrasted).abs().max(), (mapped @ (key * contrasted)).abs().max())
        bound = 0.5 * (1 / math.cosh(float(guard_mag) / 2) ** 2 - 0.5)
        assert strongest_min + 1e-13 >= bound
        rows.append({"pair_count": count, "probe_width": width, "guaranteed_count": width - 2,
                     "threshold": bound, "smallest_guaranteed_singular": strongest_min,
                     "smallest": float(singular[-1]), "largest": float(singular[0])})
    return rows


def check_transport(generator):
    out = {}
    for name in CANDIDATES:
        model = CarrierTriangularBandedTransport(8, name, bands=2, heads=2, width=5, bins=5,
                                                 positional=True, shift=1, dense_limit=0).double()
        with torch.no_grad():
            model.flow.projection.weight.normal_(0, 0.8, generator=generator)
            model.flow.readout.weight.normal_(0, 0.7, generator=generator)
            model.flow.base_table.normal_(0, 0.35, generator=generator)
        origin = repeated_frames(2, 4)
        origin = torch.cat((origin[:1], origin), dim=0)
        source = origin + 0.14 * torch.randn(origin.shape, dtype=torch.float64, generator=generator)
        target = origin + 0.19 * torch.randn(origin.shape, dtype=torch.float64, generator=generator)
        separate = {}
        for case, state in (("regular", source), ("singular", torch.cat((source[:1], source[2:3], source[2:])))):
            metrics = examine(model, state, target)
            checks = {item: metrics[item] for item in ("inverse_forward_relative", "forward_inverse_independent_relative",
                                                       "forward_logdet_error", "inverse_logdet_error",
                                                       "logdet_closure", "inverse_jacobian_product_error")}
            checks["independent_inverse_logdet_error"] = float(
                (jacobian(model.inverse, target).slogdet()[1] - model.inverse(target)[1]).abs().detach())
            assert max(checks.values()) < 2e-10, (name, case, checks)
            separate[case] = checks
        derivatives = {"forward_vjp": directional_check(model, source), "inverse_vjp": directional_check(model, target, -1)}
        assert max(gap for audit in derivatives.values() for gap in audit.values()) < 3e-6
        out[name] = {**separate, **derivatives}
    return out


def check_ambient_cuts():
    rows = []
    for count in (16, 24, 32, 63, 128, 225):
        scale = 1 << (count - 1).bit_length()
        width = scale // 4
        receiver = slice(width, 2 * width)
        model = CarrierTriangularBandedTransport(3, "carrier_adaptive", bands=1, heads=1, width=1, bins=5,
                                                 dense_limit=0).double()
        with torch.no_grad():
            model.flow.projection.weight.zero_()
            model.flow.projection.bias.copy_(torch.tensor((0.3, -0.5, 0), dtype=torch.float64))
            model.flow.projection.weight[2, 1] = 0.9
            model.flow.readout.weight[0, 0] = 0.8
        origin = torch.zeros(width, dtype=torch.float64)

        def observable(donor_angles):
            angles = torch.cat((donor_angles, donor_angles.new_zeros(count - width)))
            zeros, ones = torch.zeros_like(angles), torch.ones_like(angles)
            left = torch.stack((angles.cos(), angles.sin(), zeros), dim=-1)
            right = torch.stack((zeros, zeros, ones), dim=-1)
            state = torch.stack((left, right), dim=-2).flatten(0, 1)
            transformed, _ = model(state)
            return transformed.unflatten(0, (count, 2))[receiver, 0, 0]

        response = torch.func.jacrev(observable)(origin)
        beta = math.tanh(0.9) / math.sqrt(7)
        gain = float(model.flow.inner[0]) * model.flow.max_deviation / 10 * math.tanh(0.8)
        coefficient = 1 + 0.5 * math.tanh(math.tanh(0.3)) * math.tanh(math.tanh(-0.5))
        uniform = torch.ones((count, count), dtype=torch.float64) / count
        contrast = torch.eye(count, dtype=torch.float64) - uniform
        expected = gain * beta * (uniform + coefficient * (contrast @ walsh_matrix(count) @ contrast))
        error = float((response - expected[receiver, :width]).abs().max().detach())
        values = torch.linalg.svdvals(response)
        bound = 0.5 * gain * beta * (1 - 0.5)
        weakest = float(values[width - 3].detach())
        assert error < 1e-12 and weakest >= bound
        rows.append({"pair_count": count, "probe_width": width, "guaranteed_count": width - 2,
                     "threshold": bound, "smallest_guaranteed_singular": weakest, "analytic_matrix_error": error})
    return rows


def main():
    torch.set_num_threads(2)
    torch.manual_seed(85227)
    generator = torch.Generator(device="cpu").manual_seed(85231)
    results = {"walsh": check_walsh(generator), "mean": check_centering(generator),
               "payload_cuts": check_fixed_payload_cuts(generator), "transport": check_transport(generator),
               "ambient_cuts": check_ambient_cuts()}
    write(OUTPUT, results)
    print("Signed carriers passed matrix/VJP, mean, cut spectrum and two-sided flow checks", flush=True)


if __name__ == "__main__":
    main()
