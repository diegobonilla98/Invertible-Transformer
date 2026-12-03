from pathlib import Path

import torch

from experiments.banded_pair_polar_checks import repeated_frames
from experiments.stage_e_noaa_wind import write
from experiments.triangular_banded_pair_checks import build
from src.architectures.fused_quadratic_spline import fused_quadratic_spline
from src.candidates.banded_pair_polar_transport import BandedPairPolarTransport
from src.candidates.grouped_quadratic_fibre import quadratic_spline_displacement
from src.candidates.triangular_banded_pair import TriangularBandedPairTransport
from src.candidates.unclipped_quadratic_inverse import unclipped_quadratic_displacement
from src.evaluators.mathematics import jacobian


OUTPUT = Path(__file__).parent / "results" / "quadratic_inverse_knot_checks.json"
CORRELATIONS = (0, 0.1, 0.2, 0.4, 0.5, 0.5999, 0.6, 0.6001, 1.3, 1.48, 1.49, 1.4997, 1.5, 1.5001)
RUN_CUDA = True


def chart_audit():
    cases = []
    for kind in (BandedPairPolarTransport, TriangularBandedPairTransport):
        torch.manual_seed(0)
        model = build(kind, 6, 2).double()
        for value in CORRELATIONS:
            fixture = repeated_frames(2, 3)
            c = torch.tensor(value, dtype=torch.float64)
            fixture[1, 0], fixture[1, 1] = c.tanh(), c.cosh().reciprocal()
            maximum = {}
            inverse_values = []
            for name, spline in (("locked_native", quadratic_spline_displacement),
                                 ("unclipped_native", unclipped_quadratic_displacement)):
                model.flow.spline_builder = spline
                y, _ = model(fixture)
                state, ld = model.inverse(y)
                forward_jac = jacobian(model, fixture.detach())
                inverse_jac = jacobian(model.inverse, y.detach())
                identity = torch.eye(fixture.numel(), dtype=fixture.dtype)
                record = {"inverse_jacobian_logdet_error": float((inverse_jac.slogdet()[1] - ld).abs().detach()),
                          "jacobian_product_max_abs": float((inverse_jac @ forward_jac - identity).abs().max()),
                          "roundtrip_max_abs": float((state - fixture).abs().max().detach())}
                if name == "unclipped_native":
                    assert max(record.values()) < 2e-12
                maximum[name] = record
                inverse_values.append((state.detach(), ld.detach()))
            a, b = inverse_values
            cases.append({"chart": kind.__name__, "correlation_coordinate": value,
                          "primal_state_max_abs_difference": float((a[0] - b[0]).abs().max()),
                          "primal_logdet_max_abs_difference": float((a[1] - b[1]).abs().max()), **maximum})
    assert max(row["locked_native"]["inverse_jacobian_logdet_error"] for row in cases) > 0.01
    return cases


def scalar_audit(device, dtype):
    random = torch.Generator(device=device).manual_seed(85071)
    centers = torch.linspace(-1, 1, 7, device=device, dtype=dtype)[1:-1].repeat(30)
    tables = torch.randn((len(centers), 5), device=device, dtype=dtype, generator=random)
    gate = 0.1 + 0.9 * torch.rand((len(centers), 1), device=device, dtype=dtype, generator=random)
    primal, _ = quadratic_spline_displacement(centers, tables, gate, 1.0, 0.8, 1)
    exact = centers + primal[..., 0]
    points = torch.cat((torch.nextafter(exact, torch.full_like(exact, -torch.inf)), exact,
                        torch.nextafter(exact, torch.full_like(exact, torch.inf))))
    tiled, fraction = tables.repeat(3, 1), gate.repeat(3, 1)
    modes = {"locked_native": quadratic_spline_displacement, "unclipped_native": unclipped_quadratic_displacement}
    if device == "cuda":
        modes["fused"] = fused_quadratic_spline
    report = {}
    for name, spline in modes.items():
        tracked = points.detach().clone().requires_grad_()
        displacement, log_slope = spline(tracked, tiled, fraction, 1.0, 0.8, -1)
        state = tracked + displacement[..., 0]
        derivative = torch.autograd.grad(state.sum(), tracked)[0]
        difference = (derivative - log_slope[..., 0].exp()).abs()
        tol = 1e-12 if dtype == torch.float64 else 2e-6
        if name != "locked_native":
            assert float(difference.max().detach()) < tol, (name, device, dtype, difference.max())
        report[name] = {"maximum_inverse_slope_error": float(difference.max().detach()),
                        "points_above_tolerance": int((difference > tol).sum().detach()),
                        "max_abs_state_error_to_input_knot": float((state - centers.repeat(3)).abs().max().detach())}
    return report


def main():
    torch.set_num_threads(2)
    results = {"chart": chart_audit(), "scalar": {"cpu_float64": scalar_audit("cpu", torch.float64),
                                                "cpu_float32": scalar_audit("cpu", torch.float32)}}
    if RUN_CUDA:
        results["scalar"]["cuda_float32"] = scalar_audit("cuda", torch.float32)
    write(OUTPUT, results)
    print(OUTPUT)


if __name__ == "__main__":
    main()
