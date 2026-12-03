import json
from pathlib import Path

import torch
from torch.func import jacrev

from src.candidates.signed_polar_tail import signed_polar_tail_map


DTYPE = torch.float64
OUTPUT = Path(__file__).parent / "results" / "signed_polar_tail_checks.json"


def independent_reference(point, radial, baseline, denominator, direction, order):
    vector = torch.complex(*point.unbind())
    radius = vector.abs()
    if radius == 0:
        return point, point.new_zeros(())
    unit = vector / radius
    phase = unit.pow(order)
    coefficient = baseline + radial[0] * phase.real + radial[1] * phase.imag
    power = radius.pow(order)
    if direction == 1:
        equivalent = power
        mapped = power * (1 + coefficient * power) / (1 + denominator * power)
    else:
        linear = 1 - denominator * power
        root = (linear.square() + 4 * coefficient * power).sqrt()
        mapped = 2 * power / (root + linear) if linear >= 0 else (root - linear) / (2 * coefficient)
        equivalent = mapped
    ratio = (1 + coefficient * equivalent) / (1 + denominator * equivalent)
    derivative = (1 + 2 * coefficient * equivalent + coefficient * denominator * equivalent.square())
    derivative /= (1 + denominator * equivalent).square()
    ld = (2 / order - 1) * ratio.log() + derivative.log()
    mapped_vector = unit * mapped.pow(1 / order)
    return torch.stack((mapped_vector.real, mapped_vector.imag)), direction * ld


def audit():
    cases = torch.tensor([[0, 0], [1e-14, -2e-14], [1, 0], [.6, .8], [.4, -.52], [-.91, .21], [28., -22.]],
                         dtype=DTYPE)
    radial = torch.tensor([.37, .16], dtype=DTYPE)
    angular = torch.tensor([.73, -.18], dtype=DTYPE)
    maximums = {}
    for angular_order, radial_order in ((1, 2), (4, 4)):
        errors = []
        for use_angular in (False, True):
            variant = angular if use_angular else torch.zeros_like(angular)
            def mapping(point, direction):
                return signed_polar_tail_map(point, variant, radial, 1.18, .83, direction,
                                             angular_order=angular_order, radial_order=radial_order)

            for direction in (1, -1):
                for point in cases:
                    mapped, ld = mapping(point, direction)
                    reverse, reverse_ld = mapping(mapped, -direction)
                    jacobian = jacrev(lambda v: mapping(v, direction)[0])(point)
                    backward = jacrev(lambda v: mapping(v, -direction)[0])(mapped)
                    orientation, exact_ld = torch.linalg.slogdet(jacobian)
                    assert orientation == 1
                    metrics = [(reverse - point).abs().max(), (ld + reverse_ld).abs(), (ld - exact_ld).abs(),
                               (backward @ jacobian - torch.eye(2, dtype=DTYPE)).abs().max()]
                    discrepancy, discrepancy_ld = point.new_zeros(()), point.new_zeros(())
                    if not use_angular:
                        reference = independent_reference(point, radial, 1.18, .83, direction, radial_order)
                        discrepancy = (mapped - reference[0]).abs().max()
                        discrepancy_ld = (ld - reference[1]).abs()
                    errors.append(torch.stack((*metrics, discrepancy, discrepancy_ld)))
        highest = torch.stack(errors).amax(dim=0)
        assert highest.max() < 1e-12
        labels = ("both_reconstruction", "logdet_closure", "both_full_ad_logdet", "inverse_jacobian_product",
                  "independent_radial_reference_state", "independent_radial_reference_logdet")
        maximums[f"{angular_order}_{radial_order}"] = {name: float(error) for name, error in zip(labels, highest)}
    return maximums


def asymptotic_witness():
    angular = torch.zeros(2, dtype=DTYPE)
    radial = torch.tensor([.35, 0], dtype=DTYPE)
    points = 1e4 * torch.eye(2, dtype=DTYPE)
    latent, logdet = signed_polar_tail_map(points, angular, radial, 1., 1., -1)
    log_ratio = (.5 * (points.square().sum(dim=-1) - latent.square().sum(dim=-1)) + logdet)
    normalized = log_ratio / points.square().sum(dim=-1)
    expected = .5 * (1 - 1 / torch.tensor([1.35, .65], dtype=DTYPE))
    assert (normalized - expected).abs().max() < 1e-8
    receiver = torch.tensor([1., 0.], dtype=DTYPE)
    scales = [1., 100., 1e4]
    separations = []
    guarded_separations = []
    for radius in scales:
        value = radius * receiver
        first = signed_polar_tail_map(value, angular, radial, 1., 1., 1)[0]
        second = signed_polar_tail_map(value, angular, radial, 1.2, 1., 1)[0]
        guarded = signed_polar_tail_map(value, angular, 1.2 * radial, 1.2, 1.2, 1)[0]
        separations.append(float((second - first).norm()))
        guarded_separations.append(float((guarded - first).norm()))
    assert separations[-1] > 100 * separations[1] * .99
    assert guarded_separations[-1] < guarded_separations[1] < guarded_separations[0]
    return {"rays": [[1, 0], [0, 1]], "conditional_log_likelihood_ratio_divided_by_r_squared": normalized.tolist(),
            "asymptotic_prediction": expected.tolist(), "receiver_radii": scales,
            "donor_changing_tail_rate_output_separation": separations,
            "donor_changing_transition_only_output_separation": guarded_separations}


def main():
    torch.set_num_threads(1)
    report = {"fp64_audit": audit(), "asymptotic_witness": asymptotic_witness()}
    OUTPUT.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
