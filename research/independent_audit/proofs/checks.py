import json
import math
from pathlib import Path

import mpmath as mp
import numpy as np
import scipy.linalg
import torch

from experiments.routing_capacity_checks import transform as archived_walsh_rotation
from src.candidates.signed_fibre_transport import hyperbolic_scaling


OUTPUT = Path(__file__).with_name("checks.json")
SEED = 301204
DTYPE = torch.float64


def skew_core(x, m):
    return torch.matrix_exp(x @ m @ x.T) @ x


def seed_checks(generator):
    x = torch.randn((6, 4), dtype=DTYPE, generator=generator)
    y = torch.randn(x.shape, dtype=DTYPE, generator=generator)
    m0 = torch.randn((4, 4), dtype=DTYPE, generator=generator) / 17
    m = m0 - m0.T
    a = x.numpy() @ m.numpy() @ x.numpy().T
    exp_a = scipy.linalg.expm(a)
    jacobian = torch.func.jacrev(skew_core)(x, m).reshape(x.numel(), x.numel()).numpy()
    basis = np.eye(x.numel()).reshape(x.numel(), *x.shape)
    columns = []
    for h in basis:
        da = h @ m.numpy() @ x.numpy().T + x.numpy() @ m.numpy() @ h.T
        columns.append((exp_a @ h + scipy.linalg.expm_frechet(a, da, compute_expm=False) @ x.numpy()).ravel())
    gradient = torch.func.jacrev(skew_core, argnums=1)(x, m)
    delta = m0.flip((0,)) - m0.flip((0,)).T
    m_jvp = (gradient * delta).sum((-2, -1)).numpy()
    oracle_m_jvp = scipy.linalg.expm_frechet(a, x.numpy() @ delta.numpy() @ x.numpy().T,
                                              compute_expm=False) @ x.numpy()
    moved = skew_core(x, m)
    deficient = torch.outer(x[:, 0], m0[:, 0])
    split = 3
    donor_reversal = torch.cat((x[:split], -x[split:]))
    shear_samples = []
    j = torch.tensor([[0., -1.], [1., 0.]], dtype=DTYPE)
    for radius in (1., 2., 4., 8.):
        state = radius * torch.eye(2, dtype=DTYPE)
        spectrum = torch.linalg.svdvals(torch.func.jacrev(skew_core)(state, j).reshape(4, 4))
        shear_smax = math.hypot(1., radius ** 2) + radius ** 2
        assert abs(float(spectrum[0]) - shear_smax) < 1e-10
        shear_samples.append({"radius": radius, "largest_singular": float(spectrum[0]),
                              "smallest_singular": float(spectrum[-1]), "analytic_largest": shear_smax})
    errors = {
        "state_jacobian_vs_frechet": float(np.max(np.abs(jacobian - np.stack(columns, axis=1)))),
        "parameter_jvp_vs_frechet": float(np.abs(m_jvp - oracle_m_jvp).max()),
        "forward_then_inverse": float((skew_core(moved, -m) - x).abs().max()),
        "inverse_then_forward_independent": float((skew_core(skew_core(y, -m), m) - y).abs().max()),
        "ambient_logdet": float(abs(np.linalg.slogdet(jacobian)[1])),
        "feature_side_equivalence": float((moved - x @ torch.matrix_exp(m @ x.T @ x)).abs().max()),
        "rank_one_unchanged": float((skew_core(deficient, m) - deficient).abs().max()),
        "donor_sign_collision": float((moved[:split] - skew_core(donor_reversal, m)[:split]).abs().max()),
    }
    assert max(errors.values()) < 2e-12
    return {"errors": errors, "analytic_shear_check": shear_samples}


def retrieval_check(length, generator):
    count = length // 2
    angles = 2 * math.pi * torch.rand((length, 2), dtype=DTYPE, generator=generator)
    radii = .5 + 1.5 * torch.rand((length, 2), dtype=DTYPE, generator=generator)
    state = torch.stack((angles.cos(), angles.sin()), dim=-1) * radii.unsqueeze(-1)
    receivers, donors = state[:count], state[count:]

    def receive(donor):
        return archived_walsh_rotation(torch.cat((receivers, donor)))[:count]

    cut = torch.func.jacrev(receive)(donors).reshape(receivers.numel(), donors.numel())
    singulars = torch.linalg.svdvals(cut)
    addresses = donors.square().sum(-1)[:, 0]
    query = torch.linspace(.25, 4., count, dtype=DTYPE)
    weights = torch.softmax(-12 * (query[:, None] - addresses[None, :]).square(), dim=1)
    payload = (weights @ donors.flatten(1)).reshape_as(receivers)
    forward = receive(donors)
    negative = receive(-donors)
    student_error = ((forward - receivers - payload).square() + (negative - receivers + payload).square()).mean() / 2
    floor = payload.square().mean()
    excess = (forward - receivers).square().mean()
    assert float((forward - negative).abs().max()) < 1e-14
    assert abs(float(student_error - floor - excess)) < 1e-14
    return {"tokens": length, "cut_dimension": cut.shape[0], "cut_spectrum": singulars.tolist(),
            "cut_count_above_0.005": int((singulars >= .005).sum()), "payload_mse_floor": float(floor),
            "actual_antithetic_mse": float(student_error), "identity_mse": float(floor),
            "mse_above_floor": float(excess), "donor_sign_collision": float((forward - negative).abs().max())}


def mobius_increment(theta, amount):
    return 2 * torch.atan2(-amount * theta.sin(), 1 + amount * theta.cos())


def quotient_lift(state, inverse):
    k = state.new_tensor([[1, 1, 0], [0, 1, 1]])
    weight = torch.diag(1 / state.square().sum(-1))
    right_inverse = torch.linalg.solve(k @ weight @ k.T, k @ weight).T
    alpha, beta = k @ torch.atan2(state[:, 1], state[:, 0])
    if inverse:
        amount = .24 * alpha.cos()
        second = mobius_increment(beta, -amount)
        first = -.4 * (beta + second).sin()
    else:
        first = .4 * beta.sin()
        amount = .24 * (alpha + first).cos()
        second = mobius_increment(beta, amount)
    changes = right_inverse @ torch.stack((first, second))
    real, imag = state.unbind(-1)
    moved = torch.stack((real * changes.cos() - imag * changes.sin(),
                         real * changes.sin() + imag * changes.cos()), dim=-1)
    source_beta = beta + second if inverse else beta
    logdet = torch.log1p(-amount.square()) - torch.log1p(2 * amount * source_beta.cos() + amount.square())
    return moved, -logdet if inverse else logdet


def quotient_checks(generator):
    x = torch.randn((3, 2), dtype=DTYPE, generator=generator)
    y = torch.randn((3, 2), dtype=DTYPE, generator=generator)
    moved, forward_logdet = quotient_lift(x, False)
    preimage, inverse_logdet = quotient_lift(y, True)
    direct = torch.func.jacrev(lambda u: quotient_lift(u, False)[0])(x).reshape(6, 6)
    inverse = torch.func.jacrev(lambda u: quotient_lift(u, True)[0])(y).reshape(6, 6)
    errors = {"two_sided_x": float((quotient_lift(moved, True)[0] - x).abs().max()),
              "two_sided_y": float((quotient_lift(preimage, False)[0] - y).abs().max()),
              "forward_cartesian_logdet": float((torch.linalg.slogdet(direct).logabsdet - forward_logdet).abs()),
              "inverse_cartesian_logdet": float((torch.linalg.slogdet(inverse).logabsdet - inverse_logdet).abs())}
    assert max(errors.values()) < 2e-12
    k = np.array([[1., 1.]])
    b = np.array([[.25], [.75]])
    winding = np.eye(2) - 2 * b @ k
    representative_error = np.abs(np.exp(2j * np.pi * winding[:, 0]) - 1).max()
    assert abs(representative_error - 2) < 1e-14
    return {"coupled_lift_errors": errors, "invalid_reflection_winding": winding.tolist(),
            "same_input_phasor_distance_after_lift": float(representative_error)}


def tail_check():
    mp.mp.dps = 80
    a = mp.mpf("16.01")
    time = mp.mpf("-2")
    moved = mp.asinh(mp.exp(time) * mp.sinh(a))
    increment = moved - a
    expected = time + mp.log(mp.cosh(a)) - mp.log(mp.cosh(moved))
    archived_text = time - increment + mp.log1p(mp.exp(-2 * moved)) - mp.log1p(mp.exp(-2 * a))
    corrected = time - increment + mp.log1p(mp.exp(-2 * a)) - mp.log1p(mp.exp(-2 * moved))
    _, implementation = hyperbolic_scaling(torch.tensor(float(a), dtype=DTYPE), torch.tensor(float(time), dtype=DTYPE))
    assert abs(expected - corrected) < mp.mpf("1e-75")
    assert abs(float(implementation) - float(expected)) < 1e-15
    assert abs(archived_text - expected) > mp.mpf("1e-13")
    return {"input": float(a), "time": float(time), "reference": float(expected),
            "archived_equation_error": float(archived_text - expected),
            "corrected_equation_error": float(corrected - expected), "actual_code_error": float(implementation) - float(expected)}


def main():
    torch.set_num_threads(1)
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    result = {"seed": SEED, "torch": torch.__version__, "seed_operator": seed_checks(generator),
              "walsh_retrieval": [retrieval_check(n, generator) for n in (16, 32, 64)],
              "quotient_extension": quotient_checks(generator), "signed_tail_erratum": tail_check()}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
