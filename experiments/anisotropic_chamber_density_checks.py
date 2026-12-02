import json
import math
from pathlib import Path

import torch

from src.evaluators.anisotropic_chamber_density_teacher import AnisotropicChamberDensityTeacher
from src.evaluators.mathematics import examine


OUTPUT = Path(__file__).parent / "results" / "anisotropic_chamber_density_checks.json"
SETTINGS = {"device": "cpu", "dtype": "float64", "threads": 2, "count": 24576, "lengths": [16, 32],
            "train_moment_seed": 104037, "held_out_seed": 201341, "boundary_seed": 95709}
SCALES = (0.42, 0.95, 1.80)


def reference_score(x, alpha):
    starts = list(range(0, len(x), 8))
    score = sum(float(x[i + 6].dot(x[i + 6]) - x[i + 7].dot(x[i + 7])) for i in starts)
    return math.tanh(alpha * score / math.sqrt(len(starts)))


def reference_chart(x, teacher, direction):
    key = x.new_tensor(teacher.key)
    axis = key / torch.linalg.vector_norm(key)
    result = x.clone()
    score = reference_score(x, teacher.source_sensitivity)
    log_prob = x.new_zeros(())
    routes = []
    for start in range(0, len(x), 8):
        for offset in (0, 3):
            ids = list(range(start + offset, start + offset + 3))
            rows = x[ids]
            frozen = rows.mv(axis)
            labels = list(frozen > 0)
            majority = sum(labels) >= 2
            left, right = [i for i in range(3) if labels[i] == majority][:2]
            routes.append((ids[left], ids[right]))
            other = 3 - left - right
            limits = [min(1.0, float((v / teacher.sign_collar).square())) for v in frozen]
            collar = math.prod(3 * c * c - 2 * c * c * c for c in limits)
            angle = direction * teacher.angle * score * collar * (1 if offset == 0 else -1)
            rot = rows.new_tensor([[math.cos(angle), math.sin(angle)], [-math.sin(angle), math.cos(angle)]])
            pair = [left, right]
            residual = rows - torch.outer(frozen, axis)
            result[[ids[left], ids[right]]] = torch.outer(frozen[pair], axis) + rot @ residual[pair]
            scales = rows.new_tensor(SCALES)
            single = torch.distributions.Normal(rows.new_zeros(3), scales)
            gaussian = torch.distributions.Normal(rows.new_zeros(()), scales[other])
            ellipse = rot.mT @ torch.diag(scales[pair].square()) @ rot
            fit = torch.linalg.solve(ellipse, residual[pair])
            residual_dims = rows.shape[-1] - 1
            other_kernel = -0.5 * (residual[other] / scales[other]).square().sum()
            other_log_prob = other_kernel + residual_dims * gaussian.log_prob(rows.new_zeros(()))
            covariance_logdet = torch.linalg.slogdet(ellipse)[1]
            ellipse_log_prob = -0.5 * ((fit * residual[pair]).sum() + residual_dims * (covariance_logdet + 2 * math.log(2 * math.pi)))
            log_prob += single.log_prob(frozen).sum() + other_log_prob + ellipse_log_prob
        log_prob += (-0.5 * x[start + 6:start + 8].square() - 0.5 * math.log(2 * math.pi)).sum()
    return result, log_prob, routes


def relative(reference, value):
    return float((reference - value).norm() / reference.norm())


def moments(x, teacher):
    blocks = x.unflatten(-2, (-1, 8))
    score = teacher.source_score(x)
    score_type = score[:, None, None] * x.new_tensor([1, -1])
    left = blocks[..., [0, 3], :]
    right = blocks[..., [2, 5], :]
    outer = torch.einsum("bgr,bgri,bgrj->ij", score_type.expand_as(left[..., 0]), left, right)
    total = outer / left[..., 0].numel()
    return 0.5 * (total + total.mT)


def conditional_geometry(x, teacher):
    blocks = x.unflatten(-2, (-1, 8))
    receivers = blocks[..., :6, :].unflatten(-2, (2, 3))
    projections = receivers @ teacher.axis(x)
    ct = (projections.square() / teacher.sign_collar**2).clamp(0, 1)
    collar = (ct.square() * (3 - 2 * ct)).prod(dim=-1)
    pairs, _ = teacher.routing(x)
    local_pair = pairs.remainder(8) - pairs.new_tensor([0, 3])[:, None]
    sigma = x.new_tensor(SCALES)[local_pair]
    vars = sigma.square()
    coefficient = (teacher.features - 1) / 2 * (vars[..., 1] - vars[..., 0]).square() / vars.prod(dim=-1)
    score = teacher.source_score(x)
    theta = teacher.angle * score[:, None, None] * collar
    return theta, collar, coefficient, local_pair


def expectation(values):
    return {"mean_nats_per_sample": float(values.mean()),
            "standard_error_nats_per_sample": float(values.std(unbiased=True) / math.sqrt(len(values)))}


@torch.no_grad()
def population_audit(tokens, teacher):
    count = SETTINGS["count"]
    x = teacher.sample_base(count, tokens, SETTINGS["train_moment_seed"] + tokens)
    y = teacher(x)[0]
    moment = moments(y, teacher)
    spectrum, frame = torch.linalg.eigh(moment)
    learned_axis = frame[:, 0]
    truth = teacher.axis(y)
    angle = float(torch.acos(learned_axis.dot(truth).abs().clamp_max(1)).rad2deg())
    estimated = AnisotropicChamberDensityTeacher(key=tuple(float(v) for v in learned_axis))
    coordinate = AnisotropicChamberDensityTeacher(key=(1, 0, 0, 0))
    heldout = teacher.sample(count, tokens, SETTINGS["held_out_seed"] + tokens)
    true_routes = teacher.routing(heldout)[0]
    recall = float((estimated.routing(heldout)[0] == true_routes).all(dim=-1).double().mean())
    theta, collar, coefficient, local = conditional_geometry(heldout, teacher)
    anisotropy = 0.5 * (SCALES[2]**2 - SCALES[0]**2)
    strong_pair = (local == local.new_tensor([0, 2])).all(dim=-1)
    expected_scale = anisotropy * float((strong_pair * teacher.source_score(heldout)[:, None, None] * (2 * theta).sin()).mean())
    exact = expected_scale * (torch.eye(teacher.features, dtype=y.dtype) - torch.outer(truth, truth))
    analytic_kl = (coefficient * theta.sin().square()).sum(dim=(-2, -1))
    label_difference = theta.abs().sum(dim=-1)
    bound_terms = coefficient.min(dim=-1).values * (1 - label_difference.cos())
    strong_floor = bound_terms.sum(dim=-1)
    plateau_floor = (bound_terms * (collar == 1).all(dim=-1)).sum(dim=-1)
    likelihood = teacher.log_prob(heldout)
    base_kl = likelihood - teacher.base_log_prob(heldout)
    assert abs(float((base_kl - analytic_kl).mean())) < 5 * float((base_kl - analytic_kl).std() / math.sqrt(count))
    assert recall > 0.94 and angle < 3.5
    assert float(plateau_floor.mean()) > 0.15 and float((base_kl).mean()) > 0.4
    return {"examples_fit_moments": count, "held_out_examples": count,
            "axis_angle_error_degrees": angle, "recoverable_pair_accuracy": recall,
            "moment_eigenvalues": spectrum.tolist(), "predicted_nonzero_moment_eigenvalue": expected_scale,
            "relative_moment_discrepancy": relative(exact, moment),
            "source_score_mean": float(teacher.source_score(heldout).mean()),
            "source_score_abs_mean": float(teacher.source_score(heldout).abs().mean()),
            "both_collars_one_fraction": float((collar == 1).all(dim=-1).double().mean()),
            "population_expectation_base_KL_analytic": expectation(analytic_kl),
            "observed_log_likelihood_difference_vs_base": expectation(base_kl),
            "valid_population_lower_bound_common_angular_offset": expectation(strong_floor),
            "valid_population_lower_bound_collar_scaled_offset": expectation(plateau_floor),
            "observed_log_likelihood_difference_vs_moment_axis": expectation(likelihood - estimated.log_prob(heldout)),
            "observed_log_likelihood_difference_vs_coordinate_axis": expectation(likelihood - coordinate.log_prob(heldout))}


def exact_audit(teacher):
    x = teacher.sample_base(1, 8, SETTINGS["boundary_seed"])[0]
    y = teacher.sample_base(1, 8, SETTINGS["boundary_seed"] + 50)[0]
    output = teacher(x)[0]
    reference, _, pairs = reference_chart(x, teacher, 1)
    independent_inverse, reference_log_prob, _ = reference_chart(y, teacher, -1)
    reverse_axis = AnisotropicChamberDensityTeacher(key=tuple(-v for v in teacher.key))
    assert torch.equal(teacher.routing(x)[0].flatten(0, -2), torch.tensor(pairs))
    distances = {"independent_forward_state": relative(reference, output),
                 "independent_inverse_state": relative(independent_inverse, teacher.inverse(y)[0]),
                 "independent_gaussian_ellipse_log_prob": abs(float(reference_log_prob - teacher.log_prob(y))),
                 "sign_symmetry_error": relative(output, reverse_axis(x)[0])}
    other = AnisotropicChamberDensityTeacher(key=(1, 0, 0, 0))
    assert torch.equal(teacher.sample_base(16, 8, 77), other.sample_base(16, 8, 77))
    assert torch.equal(teacher.base_log_prob(x), other.base_log_prob(x))
    result = examine(teacher, x, y)
    distances.update({key: value for key, value in result.items() if key.endswith("_error") and key != "permutation_error"})
    for key in ("inverse_forward_relative", "forward_inverse_independent_relative", "logdet_closure"):
        distances[key] = result[key]
    assert result["forward_jacobian_sign"] == result["inverse_jacobian_sign"] == 1
    assert max(distances.values()) < 4e-13, distances
    axes = teacher.axis(x)
    seam = x.clone()
    seam[0] -= seam[0].dot(axes) * axes
    step_sizes = (1e-2, 1e-3, 1e-4)
    seam_results = []
    for step in step_sizes:
        x_left, x_right = seam.clone(), seam.clone()
        x_left[0] -= step * axes
        x_right[0] += step * axes
        left_motion = float((teacher(x_left)[0][:3] - x_left[:3]).norm())
        right_motion = float((teacher(x_right)[0][:3] - x_right[:3]).norm())
        seam_results.append({"distance": step, "left_motion": left_motion, "right_motion": right_motion})
    assert max(seam_results[-1]["left_motion"], seam_results[-1]["right_motion"]) < 1e-11
    far = teacher.sample_base(1, 16, SETTINGS["boundary_seed"] + 100)[0]
    moved = teacher(far)[0]
    remote = far.clone()
    remote[[14, 15]] = remote[[15, 14]]
    remote_moved = teacher(remote)[0]
    far_receiver_shift = float((moved[:6] - remote_moved[:6]).norm())
    assert torch.equal(far[:6], remote[:6]) and far_receiver_shift > 0.05
    assert torch.equal(teacher.routing(far)[0], teacher.routing(remote)[0])
    return {"errors": distances, "fp64_condition_at_audited_input": result["condition"],
            "near_sign_seam": seam_results, "untouched_first_block_receiver_shift_under_second_block_source_swap": far_receiver_shift}


def main():
    torch.set_num_threads(SETTINGS["threads"])
    teacher = AnisotropicChamberDensityTeacher()
    results = {str(n): population_audit(n, teacher) for n in SETTINGS["lengths"]}
    payload = {"settings": SETTINGS, "feature_dimension": teacher.features, "angular_amplitude": teacher.angle,
               "sign_collar": teacher.sign_collar, "source_sensitivity": teacher.source_sensitivity,
               "reference_checks": exact_audit(teacher), "population_monte_carlo": results}
    print(json.dumps(results, indent=2, allow_nan=False), flush=True)
    OUTPUT.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
