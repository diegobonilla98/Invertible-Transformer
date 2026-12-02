import itertools
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from src.evaluators.grouped_chamber_teacher import IndependentChamberTeacher, _projection_frame, axis_from_paired_gram_intersection, donor_recall, gaussian_log_density, linear_score_error_floor, moment_axis_from_outputs, sample_base
from src.evaluators.mathematics import examine, jacobian


OUTPUT = Path(__file__).parent / "results" / "grouped_chamber_teacher_checks.json"
CONFIG = {"seed": 60637, "threads": 2, "features": 4, "tokens": [16, 32, 35], "n": 2048, "base_scale": 0.9}


def preflight(teacher):
    settings = {"nominal": (5, False), "near_sign_wall": (4, True), "ragged_length": (7, False)}
    results = {}
    for row, (label, (size, wall)) in enumerate(settings.items()):
        z = sample_base(1, size, CONFIG["features"], CONFIG["seed"] + row, scale=0.25)[0]
        signs = torch.arange(size) % 4 < 2
        x = teacher.from_chart(z, signs)
        if wall:
            key = F.normalize(x.new_tensor(teacher.key), dim=0)
            x[1] -= (x[1] @ key) * key
        y = sample_base(1, size, CONFIG["features"], CONFIG["seed"] + 101 + row)[0]
        score = examine(teacher, x, y)
        fields = ("inverse_forward_relative", "forward_inverse_independent_relative", "forward_logdet_error",
                  "inverse_logdet_error", "inverse_jacobian_product_error", "condition")
        assert max(abs(score[k]) for k in fields[:-1]) < 1e-10, (label, score)
        results[label] = {k: score[k] for k in fields}
        if wall:
            assert torch.equal(teacher(x)[0], x)
    return results


def density_and_baselines(teacher, static, same_route, continuous):
    evidence = []
    for count in CONFIG["tokens"]:
        x = sample_base(CONFIG["n"], count, CONFIG["features"], CONFIG["seed"] + count)
        independent = sample_base(CONFIG["n"], count, CONFIG["features"], CONFIG["seed"] + 300 + count)
        truth, logdet = teacher(x)
        exact_p = gaussian_log_density(x) - logdet
        recovered_p = teacher.log_density(truth)
        torch.testing.assert_close(exact_p, recovered_p, atol=1e-10, rtol=1e-12)
        route = teacher.routing(x)
        ranking = {}
        for name, model in (("static", static), ("same_route_preserved_key", same_route), ("continuous_sort", continuous)):
            y, determinant = model(x)
            inverse_target = teacher.inverse(independent)[0]
            inverse = model.inverse(independent)[0]
            density = model.log_density(truth)
            ranking[name] = {
                "active_directed_recall": donor_recall(model.routing(x), route),
                "active_fraction": float(model.routing(x).active.double().mean()),
                "relative_forward_displacement_mse": float((y - truth).square().sum() / (x - truth).square().sum()),
                "relative_independent_inverse_displacement_mse": float((inverse - inverse_target).square().sum() /
                                                                        (independent - inverse_target).square().sum()),
                "excess_nats_per_coordinate": float((exact_p - density).mean() / x[0].numel()),
            }
            if model.retain_score:
                assert determinant.abs().max().item() == 0
                torch.testing.assert_close(density, gaussian_log_density(truth), atol=1e-10, rtol=1e-12)
        floor = linear_score_error_floor(x, truth, teacher.key)
        assert ranking["same_route_preserved_key"]["relative_forward_displacement_mse"] >= floor - 1e-10
        evidence.append({"tokens": count, "active_fraction": float(route.active.double().mean()),
                         "teacher_density_max_disagreement": float((exact_p - recovered_p).abs().max()),
                         "mean_absolute_teacher_logdet_per_coordinate": float(logdet.abs().mean() / x[0].numel()),
                         "gaussian_excess_nats_per_coordinate": float((exact_p - gaussian_log_density(truth)).mean() / x[0].numel()),
                         "preserved_teacher_key_error_floor": floor,
                         "best_any_preserved_linear_key_error_floor": linear_score_error_floor(x, truth),
                         "baselines": ranking})
    z = sample_base(32, 35, CONFIG["features"], CONFIG["seed"] + 931)
    assert torch.equal(teacher(z)[0][:, :16], teacher(z[:, :16])[0])
    return evidence


def explicit_interventions(teacher):
    latent = torch.zeros(8, CONFIG["features"], dtype=torch.float64)
    latent[1, 1], latent[2, 1], latent[3, 2] = 0.15, -0.22, 0.13
    labels = torch.tensor([True, True, True, False, False, True, True, False])
    x = teacher.from_chart(latent, labels)
    key = F.normalize(x.new_tensor(teacher.key), dim=0)
    sign_intervened = x.clone()
    sign_intervened[1] -= 2 * (sign_intervened[1] @ key) * key
    original, _ = teacher(x)
    replacement, _ = teacher(sign_intervened)
    assert x[0].equal(sign_intervened[0])
    old_peer = int(teacher.routing(x).partner[0])
    new_peer = int(teacher.routing(sign_intervened).partner[0])
    assert old_peer == 1 and new_peer == 2
    vector = x[0].new_tensor([0.3, -0.4, 0.2, 0.5])
    vector = vector - (vector @ key) * key
    change_now, change_former = sign_intervened.clone(), sign_intervened.clone()
    change_now[new_peer] += vector
    change_former[old_peer] += vector
    new_response = float((teacher(change_now)[0][0] - replacement[0]).norm())
    obsolete_response = float((teacher(change_former)[0][0] - replacement[0]).norm())
    assert new_response > 0.2 and obsolete_response < 1e-12
    wall = sign_intervened.clone()
    wall[1] -= (wall[1] @ key) * key
    unchanged, _ = teacher(wall)
    assert torch.equal(unchanged[:4], wall[:4]) and torch.equal(unchanged[4:], replacement[4:])
    derivatives = jacobian(teacher, sign_intervened).reshape(8, CONFIG["features"], 8, CONFIG["features"])
    cross = torch.linalg.svdvals(derivatives[0, :, new_peer, :])
    stale = torch.linalg.matrix_norm(derivatives[0, :, old_peer, :])
    return {"initial_receiver_donor": old_peer, "sign_flipped_receiver_donor": new_peer,
            "receiver_shift_under_sign_flip": float((replacement[0] - original[0]).norm()),
            "new_donor_intervention_receiver_shift": new_response,
            "old_donor_intervention_receiver_shift": obsolete_response,
            "new_donor_min_cross_jacobian_singular_value": float(cross.min()),
            "old_donor_cross_jacobian_norm": float(stale), "wall_identity_in_first_group": True,
            "wall_other_group_output_unchanged": True}


def exact_static_ceiling(teacher):
    labels = torch.tensor(list(itertools.product((False, True), repeat=4)))
    z = torch.zeros(len(labels), 4, CONFIG["features"], dtype=torch.float64)
    detected = teacher.routing(teacher.from_chart(z, labels))
    pairs = ([1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0])
    recalls = []
    nodes = torch.arange(4)[None]
    for peers in pairs:
        peers = torch.tensor(peers)[None]
        agreed = (detected.partner == peers) & detected.active & (detected.earlier == (nodes < peers))
        recalls.append(float(agreed.sum() / detected.active.sum()))
    return {"pure_static_perfect_matchings_directed_ceiling": max(recalls), "values": recalls,
            "weighting": "uniform sign patterns, pooled over active routed receivers"}


def global_angle_evidence(local):
    global_model = IndependentChamberTeacher(global_deviation=1.0)
    latent = torch.zeros(8, CONFIG["features"], dtype=torch.float64)
    latent[0, 0], latent[1, 0] = 0.70, -0.55
    latent[2, 1], latent[3, 1] = -0.48, 0.83
    latent[4, 1], latent[5, 1] = 0.65, -0.37
    labels = torch.tensor([True, True, False, False, False, False, True, True])
    before = global_model.from_chart(latent, labels)
    modified = latent.clone()
    modified[4, 0], modified[5, 0] = 1.24, -1.08
    after = global_model.from_chart(modified, labels)
    old, _ = global_model(before)
    changed, _ = global_model(after)
    old_local, changed_local = local(before)[0], local(after)[0]
    assert torch.equal(before[:4], after[:4]) and torch.equal(old_local[:4], changed_local[:4])
    assert float((old[:4] - changed[:4]).norm()) > 1e-3
    frame = _projection_frame(global_model.key, before)
    old_chart = global_model._chart_group(old[:4], frame)[0]
    changed_chart = global_model._chart_group(changed[:4], frame)[0]
    angles = []
    for pair in (slice(0, 2), slice(2, 4)):
        z, w = old_chart[pair], changed_chart[pair]
        spin = torch.stack((z[1], -z[0]))
        angles.append(float(torch.atan2((w * spin).sum(), (w * z).sum())))
    assert abs(angles[0] - angles[1]) > 1e-4
    key = F.normalize(before.new_tensor(global_model.key), dim=0)
    dormant_plus = after.clone()
    dormant_plus[4] -= ((dormant_plus[4] @ key) - 1e-5) * key
    dormant_minus = after.clone()
    dormant_minus[4] -= ((dormant_minus[4] @ key) + 1e-5) * key
    first, second = global_model(dormant_plus)[0], global_model(dormant_minus)[0]
    assert torch.equal(first[:4], second[:4])
    x = before[:]
    y = sample_base(1, len(x), CONFIG["features"], CONFIG["seed"] + 1321)[0]
    check = examine(global_model, x, y)
    fields = ("inverse_forward_relative", "forward_inverse_independent_relative", "forward_logdet_error",
              "inverse_logdet_error", "inverse_jacobian_product_error", "condition")
    assert max(abs(check[k]) for k in fields[:-1]) < 1e-10
    transfer = []
    for n in CONFIG["tokens"]:
        test = sample_base(256, n, CONFIG["features"], CONFIG["seed"] + 1440 + n)
        data, logdet = global_model(test)
        local_target = local(test)[0]
        score = gaussian_log_density(test) - logdet
        recovered, _ = global_model.inverse(data)
        transfer.append({"tokens": n, "relative_local_global_difference": float((data - local_target).norm() / test.norm()),
                         "relative_roundtrip": float((recovered - test).norm() / test.norm()),
                         "gaussian_excess_nats_per_coordinate": float((score - gaussian_log_density(data)).mean() / test[0].numel())})
    return {"angle_scale": 1.0, "remote_receiver_shift_norm": float((old[:4] - changed[:4]).norm()),
            "remote_receiver_pair_angle_shifts_radians": angles, "local_control_remote_response": 0.0,
            "first_group_equal_across_foreign_collar_sign_crossing": True,
            "jacobian": {field: check[field] for field in fields}, "length_transfer": transfer}


def parameter_and_prior_obstructions(teacher):
    z = sample_base(1, 4, CONFIG["features"], CONFIG["seed"] + 939, scale=0.3)[0]
    x = teacher.from_chart(z, torch.tensor([True, False, True, False]))
    key = F.normalize(x.new_tensor(teacher.key), dim=0).requires_grad_(True)
    trial = IndependentChamberTeacher(key=key)
    direction = F.normalize(x.new_tensor([0.28, 0.53, -0.57, 0.43]), dim=0)
    step = 1e-5
    prior = float((x @ key).abs().min().detach())
    near_plus = IndependentChamberTeacher(key=(key + step * direction).detach())
    near_minus = IndependentChamberTeacher(key=(key - step * direction).detach())
    assert torch.equal(trial.routing(x).partner, near_plus.routing(x).partner)
    assert torch.equal(trial.routing(x).partner, near_minus.routing(x).partner)
    y = trial(x)[0]
    objective = (y * z).sum()
    analytic, = torch.autograd.grad(objective, key)
    numeric = ((near_plus(x)[0] - near_minus(x)[0]) * z).sum() / (2 * step)
    error = float(((analytic @ direction) - numeric).abs())
    assert analytic.norm() > 1e-4 and error < 1e-8
    reversed_key = IndependentChamberTeacher(key=-key.detach())
    equivalent, eqdet = reversed_key(x)
    torch.testing.assert_close(equivalent, y, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(eqdet, trial(x)[1], atol=1e-12, rtol=1e-12)
    chart_base = sample_base(64, 16, CONFIG["features"], CONFIG["seed"] + 2000, scale=1)
    signs = sample_base(64, 16, 1, CONFIG["seed"] + 3000)[..., 0] > 0
    base = teacher.from_chart(chart_base, signs)
    data, ld = teacher(base)

    def chart_normal_logprob(x):
        axis = F.normalize(x.new_tensor(teacher.key), dim=0)
        projection = x @ axis
        u = projection.abs()
        chart_first = u + (-torch.expm1(-u)).log()
        residual_sq = x.square().sum(dim=-1) - projection.square()
        return (-0.5 * (chart_first.square() + residual_sq) + F.softplus(-chart_first) - math.log(2)).sum(-1)

    equal_density = float((chart_normal_logprob(base) - ld - chart_normal_logprob(data)).abs().max())
    assert equal_density < 1e-10 and (base - data).norm() > 1e-4
    return {"key_perturbation": step, "routing_invariant_at_both_perturbed_keys": True, "minimum_projection_margin": prior,
            "nonzero_map_parameter_gradient_norm": float(analytic.norm()), "directional_derivative_error": error,
            "key_sign_ambiguity_map_max_difference": float((equivalent - y).abs().max().detach()),
            "key_aligned_chart_gaussian_density_max_difference": equal_density,
            "key_aligned_chart_gaussian_state_relative_displacement": float((base - data).norm() / base.norm())}


def moment_axis_witness():
    records = []
    for mode, coefficient in (("local", 0.0), ("global", 1.0)):
        teacher = IndependentChamberTeacher(global_deviation=coefficient)
        for offset in range(3):
            x = sample_base(1536, 16, CONFIG["features"], CONFIG["seed"] + 5200 + offset)
            y, _ = teacher(x)
            key = F.normalize(x.new_tensor(teacher.key), dim=0)
            projected = torch.eye(key.numel(), dtype=key.dtype) - key[:, None] @ key[None, :]
            unlabelled, spectral = moment_axis_from_outputs(y)
            supervised = axis_from_paired_gram_intersection(x[:16], y[:16])
            axis_model = IndependentChamberTeacher(key=unlabelled, global_deviation=coefficient)
            longer = sample_base(512, 35, CONFIG["features"], CONFIG["seed"] + 6200 + offset)
            axes = [math.degrees(float((direction @ key).abs().clamp(0, 1).acos())) for direction in (unlabelled, supervised)]
            discrepancy = float((projected @ (y.mT @ y - x.mT @ x) @ projected).abs().max())
            assert discrepancy < 1e-11 and axes[1] < 2e-6
            records.append({"mode": mode, "offset": offset, "covariance_eigenvalues": spectral.tolist(),
                            "projective_angle_from_unlabelled_covariance_deg": axes[0],
                            "projective_angle_from_paired_gram_intersection_deg": axes[1],
                            "paired_unchanged_orthogonal_gram_disagreement_max": discrepancy,
                            "empirical_projection_variance_change": float((y @ key).square().mean() - (x @ key).square().mean()),
                            "directed_recall_unlabelled_axis_at_35": donor_recall(axis_model.routing(longer), teacher.routing(longer))})
    return records


def main():
    torch.set_num_threads(CONFIG["threads"])
    teacher = IndependentChamberTeacher()
    static = IndependentChamberTeacher(matching="static")
    same_route = IndependentChamberTeacher(retain_score=True)
    continuous = IndependentChamberTeacher(matching="continuous")
    result = {"configuration": CONFIG, "key": teacher.key, "checks": preflight(teacher),
              "distribution": density_and_baselines(teacher, static, same_route, continuous),
              "interventions": explicit_interventions(teacher), "static_ceiling": exact_static_ceiling(teacher),
              "gradient_and_prior": parameter_and_prior_obstructions(teacher), "global_angle": global_angle_evidence(teacher),
              "moment_initialization": moment_axis_witness()}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
