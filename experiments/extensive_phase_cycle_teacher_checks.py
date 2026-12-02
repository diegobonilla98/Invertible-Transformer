import itertools
import json
import math
from pathlib import Path

import numpy as np
import torch

from src.evaluators.extensive_phase_cycle_teacher import ExtensivePhaseCycleTeacher


OUTPUT = Path(__file__).parent / "results" / "extensive_phase_cycle_teacher_checks.json"
SEED = 69437
TEACHER_ANGLES = (0.53, -1.31)
CASES = ((8, 16384), (16, 8192), (64, 4096), (256, 2048), (1024, 1024))


def numpy_matrix(tokens):
    heads = tokens // 2
    result = np.zeros((heads, tokens))
    for row in range(heads):
        previous = (row - 1) % heads
        result[row, row] = 1
        result[row, previous] = -1
        result[row, heads + row] = (-1)**row
        result[row, heads + previous] = -(-1)**row
    return result


def numpy_centers(teacher, radii, matrix):
    heads = matrix.shape[0]
    energy = radii**2 / (1 + radii**2)
    mean_u, mean_v = energy[..., :heads].mean(axis=-1), energy[..., heads:].mean(axis=-1)
    out = []
    for i, row in enumerate(matrix):
        j = (i - 1) % heads
        parity = i % 2
        first, second = (mean_v, mean_u) if parity else (mean_u, mean_v)
        diff_u = energy[..., i] - energy[..., j]
        diff_v = energy[..., heads + i] - energy[..., heads + j]
        response = np.tanh(teacher.score_gain * (first - teacher.score_center)
                           + (-1)**i * teacher.cross_gain * (second - teacher.score_center)
                           + teacher.local_gain * diff_u * diff_v)
        radii_in_scope = radii[..., np.flatnonzero(row)]
        local_guard = radii_in_scope / np.sqrt(teacher.floor**2 + radii_in_scope**2)
        envelope = 1 / np.sqrt(1 + teacher.damping * (radii_in_scope**2).sum(axis=-1))
        angle = teacher.axes[parity] + teacher.local_axis_scale * np.sin(math.pi * (diff_u + diff_v))
        out.append(teacher.strengths[parity] * response * envelope * local_guard.prod(axis=-1) * np.exp(1j * angle))
    return np.stack(out, axis=-1)


def numpy_transform(teacher, state, direction):
    tokens = state.shape[-2]
    matrix = numpy_matrix(tokens)
    radii = np.linalg.norm(state, axis=-1)
    angles = np.arctan2(state[..., 1], state[..., 0])
    center = numpy_centers(teacher, radii, matrix)
    phase = np.exp(1j * (angles @ matrix.T))
    denominator = 1 + direction * center.conj() * phase
    move = -2 * np.angle(denominator)
    angles = angles + move @ (matrix / 4)
    angles[..., :tokens // 2] += teacher.null_rotation * move.mean(axis=-1, keepdims=True)
    values = np.stack((radii * np.cos(angles), radii * np.sin(angles)), axis=-1)
    logabsdet = np.log1p(-abs(center)**2) - 2 * np.log(abs(denominator))
    return values, logabsdet.sum(axis=-1), center


def audit_reference(teacher):
    base = teacher.sample_base(128, 16, SEED + 3)
    y = teacher.sample_base(128, 16, SEED + 4)
    results = {}
    for direction, state, transform in ((1, base, teacher.forward), (-1, y, teacher.inverse)):
        reference, expected_ld, expected_centers = numpy_transform(teacher, state.numpy(), direction)
        actual, ld = transform(state)
        results[str(direction)] = {"ambient_max": float(np.max(np.abs(actual.numpy() - reference))),
                                   "logdet_max": float(np.max(np.abs(ld.numpy() - expected_ld))),
                                   "center_max": float(np.max(np.abs(teacher.amplitudes(state).numpy() - expected_centers)))}
        assert max(results[str(direction)].values()) < 2e-13
    latent, inverse_ld = teacher.inverse(y)
    results["conditional_density_error"] = float((teacher.phase_log_prob(y) - inverse_ld).abs().max())
    results["full_density_error"] = float((teacher.log_prob(y) - teacher.base_log_prob(latent) - inverse_ld).abs().max())
    ungauged = ExtensivePhaseCycleTeacher(axes=TEACHER_ANGLES, local_axis_scale=teacher.local_axis_scale, null_rotation=0)
    changed = ungauged.forward(base)[0]
    mapped = teacher.forward(base)[0]
    results["distinct_oracle_gauge_state_change"] = float((mapped - changed).abs().max())
    results["distinct_gauge_character_error"] = float((teacher.characters(mapped) - teacher.characters(changed)).abs().max())
    assert results["conditional_density_error"] < 2e-13 and results["full_density_error"] < 2e-13
    assert results["distinct_oracle_gauge_state_change"] > 0.1 and results["distinct_gauge_character_error"] < 2e-13
    return results


def jacobian(transform, state):
    return torch.autograd.functional.jacobian(lambda state: transform(state)[0], state, vectorize=True).reshape(state.numel(), state.numel())


def audit_jacobian(teacher):
    x = teacher.sample_base(1, 8, SEED + 7)[0]
    independent = teacher.sample_base(1, 8, SEED + 8)[0]
    y = x.clone()
    y[0] = 0
    y[4] = torch.tensor([1e-140, -1e-140], dtype=y.dtype)
    out = []
    for name, state in (("normal", x), ("zero_and_near_zero", y)):
        mapped, ld = teacher.forward(state)
        restored, inverse_ld = teacher.inverse(mapped)
        latent, external_inverse_ld = teacher.inverse(independent)
        external, external_forward_ld = teacher.forward(latent)
        fwd = jacobian(teacher.forward, state)
        inverse = jacobian(teacher.inverse, mapped)
        external_inverse = jacobian(teacher.inverse, independent)
        forward_det, inverse_det, ext_det = (torch.linalg.slogdet(matrix) for matrix in (fwd, inverse, external_inverse))
        assert forward_det.sign == inverse_det.sign == ext_det.sign == 1
        statistics = {"forward_inverse_max_absolute": float((restored - state).abs().max()),
                      "independent_inverse_forward_max_absolute": float((external - independent).abs().max()),
                      "forward_logdet_error": float((ld - forward_det.logabsdet).abs()),
                      "inverse_logdet_error": float((inverse_ld - inverse_det.logabsdet).abs()),
                      "independent_inverse_logdet_error": float((external_inverse_ld - ext_det.logabsdet).abs()),
                      "logdet_closure": float(max((ld + inverse_ld).abs(), (external_inverse_ld + external_forward_ld).abs())),
                      "ambient_jacobian_product_error": float((inverse @ fwd - torch.eye(state.numel(), dtype=state.dtype)).abs().max())}
        assert max(statistics.values()) < 2e-12
        out.append({"name": name, **statistics})
    extreme = x.clone()
    extreme[0] = torch.tensor([1e160, -1e160], dtype=extreme.dtype)
    extreme[7] = torch.tensor([-1e-160, 1e-160], dtype=extreme.dtype)
    mapped, ld = teacher.forward(extreme)
    recovered, inverse_ld = teacher.inverse(mapped)
    relative = float(((recovered - extreme).abs() / extreme.abs().amax(dim=-1, keepdim=True)).max())
    closure = float((ld + inverse_ld).abs())
    assert relative < 2e-12 and closure < 2e-12
    out.append({"name": "extreme_values_without_jacobian", "relative_error": relative, "logdet_closure": closure})
    return out


def audit_scopes(teacher):
    verified = 0
    for tokens in (8, 12):
        matrix = numpy_matrix(tokens)
        heads = tokens // 2
        modes = np.asarray(list(itertools.product((-1, 0, 1), repeat=heads)))
        physical = modes @ matrix
        for mask in range(1 << tokens):
            scope = [i for i in range(tokens) if mask & (1 << i)]
            rest = [i for i in range(tokens) if i not in scope]
            survivors = modes[(physical[:, rest] == 0).all(axis=-1)]
            formula = tuple(np.nonzero((survivors != 0).any(axis=0))[0].tolist())
            actual = teacher.eligible_characters(tokens, scope)
            assert formula == actual
            verified += 1
        for start in range(tokens):
            window = [(start + i) % tokens for i in range(heads - 1)]
            assert not teacher.eligible_characters(tokens, window)
    example = teacher.sample_base(1, 8, SEED + 58)[0]
    row_zero = teacher.character_matrix(8)[0]
    scope = torch.nonzero(row_zero, as_tuple=False).flatten().tolist()
    assert teacher.eligible_characters(8, scope) == (0,)
    short_floor = float(teacher.analytic_scope_kl(example, [[0, 1, 2]]))
    scoped = float(teacher.analytic_scope_kl(example, [scope]))
    full = float(teacher.analytic_product_kl(example))
    assert short_floor == full and 0 < scoped < full
    return {"checked_scopes": verified, "partial_scope": scope, "partial_scope_retained_heads": [0],
            "partial_scope_gap": scoped, "short_contiguous_scope_gap": short_floor}


def bank_marginal_logits(teacher, mapped):
    heads = mapped.shape[-2] // 2
    parity = torch.arange(heads) % 2
    signs = 1 - 2 * parity
    centers = teacher.amplitudes(mapped)
    target_first = torch.where(parity.bool(), centers.conj(), centers).prod(dim=-1)
    target_second = centers.prod(dim=-1)
    angles = torch.atan2(mapped[..., 1], mapped[..., 0])
    coord_first = (angles[..., :heads] * signs).sum(dim=-1)
    coord_second = (angles[..., heads:] * signs).sum(dim=-1)
    marginals = []
    for angle, center in ((coord_first, target_first), (coord_second, target_second)):
        phase = torch.exp(2j * angle)
        marginals.append(torch.log1p(-center.abs().square()) - 2 * (1 - center.conj() * phase).abs().log())
    return marginals[0] + marginals[1]


def audit_conditional_moments(teacher):
    radius = torch.tensor([0.71, 0.84, 0.61, 0.94, 1.10, 0.91, 1.08, 0.73], dtype=torch.float64)
    count = 262144
    unit = torch.quasirandom.SobolEngine(len(radius), scramble=True, seed=SEED + 41).draw(count, dtype=torch.float64)
    angles = (unit - 0.5) * (2 * math.pi)
    state = radius[..., None] * torch.stack((angles.cos(), angles.sin()), dim=-1)
    mapped = teacher.forward(state)[0]
    characters = teacher.characters(mapped)
    centers = teacher.amplitudes(mapped)[0]
    marginal = torch.complex(mapped[..., 0], mapped[..., 1]) / radius
    actual_first = characters.mean(dim=0)
    actual_second = (characters[:, 0] * characters[:, 1].conj()).mean()
    physical_moment = marginal.mean(dim=0)
    result = {"samples": count, "max_individual_phase_moment": float(physical_moment.abs().max()),
              "max_character_moment_error": float((actual_first - centers).abs().max()),
              "head_pair_joint_moment_error": float((actual_second - centers[0] * centers[1].conj()).abs())}
    assert max(value for label, value in result.items() if label != "samples") < 0.001
    return result


def audit_extensivity(teacher, tokens, count):
    outputs = teacher.sample(count, tokens, SEED + tokens)
    oracle = teacher.phase_log_prob(outputs)
    expected = teacher.analytic_product_kl(outputs)
    exact_banks = bank_marginal_logits(teacher, outputs)
    expected_gap = teacher.analytic_independent_banks_kl(outputs)
    centers = teacher.amplitudes(outputs)
    bank_log_power = 2 * centers.abs().log().sum(dim=-1)
    bank_gain = -2 * torch.log1p(-bank_log_power.exp())
    bank_gain_log10_lower = (math.log(2) + torch.logsumexp(bank_log_power, dim=0) - math.log(count)) / math.log(10)
    product_discrepancy = (oracle - expected) / tokens
    banks_discrepancy = (oracle - exact_banks - expected_gap) / tokens
    errors = [float(values.std() / math.sqrt(count)) for values in (product_discrepancy, banks_discrepancy)]
    assert all(abs(float(values.mean())) < 5 * error for values, error in zip((product_discrepancy, banks_discrepancy), errors))
    return {"tokens": tokens, "factors": tokens // 2, "sample_count": count,
            "analytic_gain_nats_per_sequence": float(expected.mean()), "analytic_gain_nats_per_plane": float(expected.mean() / tokens),
            "observed_gain_nats_per_plane": float(oracle.mean() / tokens),
            "analytic_independent_bank_floor_nats_per_plane": float(expected_gap.mean() / tokens),
            "analytic_bank_likelihood_gain_per_sequence": float(bank_gain.mean()),
            "analytic_bank_likelihood_gain_log10_lower": float(bank_gain_log10_lower),
            "product_discrepancy_se_per_plane": errors[0], "independent_banks_discrepancy_se_per_plane": errors[1]}


def main():
    torch.set_num_threads(2)
    teacher = ExtensivePhaseCycleTeacher(axes=TEACHER_ANGLES, local_axis_scale=0.25)
    structure = {}
    for tokens in (8, 16, 128):
        matrix = teacher.character_matrix(tokens)
        assert torch.equal(matrix, torch.from_numpy(numpy_matrix(tokens)).to(torch.int64))
        assert torch.equal(matrix @ matrix.T, 4 * torch.eye(tokens // 2, dtype=torch.int64))
        assert (matrix.abs().sum(dim=-1) == 4).all() and (matrix.sum(dim=-1) == 0).all()
        structure[str(tokens)] = {"heads": tokens // 2, "local_support_per_head": 4, "physical_bank_distance": tokens // 2}
    result = {"seed": SEED, "device": "cpu", "torch": str(torch.__version__), "axes": TEACHER_ANGLES,
              "structure": structure, "reference": audit_reference(teacher), "jacobians": audit_jacobian(teacher),
              "conditional_moments": audit_conditional_moments(teacher), "analytic_scopes": audit_scopes(teacher),
              "population": [audit_extensivity(teacher, n, count) for n, count in CASES]}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
