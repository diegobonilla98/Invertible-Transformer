import json
from pathlib import Path

import torch

from experiments.banded_pair_polar_checks import repeated_frames
from experiments.triangular_banded_pair_checks import build
from src.candidates.triangular_banded_pair import TriangularBandedPairTransport


OUTPUT = Path(__file__).parent / "results" / "receiver_response_checks.json"
DTYPE = torch.float64
SEED = 86069


def mean_free(matrix):
    return matrix - matrix.mean(dim=0, keepdim=True)


def responses(query, donor_key, donor_value, fixed_key, fixed_value):
    key_moment = donor_key.sum(0) + fixed_key.sum(0)
    numerator_moment = donor_key.T @ donor_value + fixed_key.T @ fixed_value
    denominator = query @ key_moment
    context = (query @ numerator_moment) / denominator[:, None]
    return context, denominator


def squared_strength(samples):
    col0, col1 = samples.unbind(dim=-1)
    p = col0.square().sum()
    q = col1.square().sum()
    inner = (col0 * col1).sum()
    tiny = torch.finfo(samples.dtype).tiny
    left = p * (col1 - (inner / p.clamp_min(tiny)) * col0).square().sum()
    right = q * (col0 - (inner / q.clamp_min(tiny)) * col1).square().sum()
    determinant = torch.where(p >= q, left, right)
    biggest = 0.5 * (p + q + torch.linalg.vector_norm(torch.stack((p - q, 2 * inner))))
    return determinant / biggest.clamp_min(tiny), determinant / (p + q).clamp_min(tiny)


def quotient_case(query, donor_key, donor_value, fixed_key, fixed_value):
    context, d = responses(query, donor_key, donor_value, fixed_key, fixed_value)
    normalized_query = query / d[:, None]
    centered_query = mean_free(normalized_query)
    gram = centered_query.T @ centered_query
    common = normalized_query.sum(0) / len(query)**0.5
    tx = normalized_query @ donor_key.T
    donor_mode = donor_key @ common
    projected_key = donor_key - donor_mode[:, None] * ((donor_mode @ donor_key) / donor_mode.square().sum())
    centered = mean_free(tx)
    conditional = centered - (centered @ donor_mode)[:, None] * donor_mode[None, :] / donor_mode.square().sum()
    centered_norm = (gram * (donor_key.T @ donor_key)).sum()
    conditional_norm = (gram * (projected_key.T @ projected_key)).sum()
    donor_mean = donor_value.mean(dim=0)
    residual_factor = (donor_mean[None, :] - context)[:, :, None] * normalized_query[:, None, :]
    key_energy = (
        centered_query.square().sum() * (donor_value - donor_mean).square().sum()
        + len(donor_key) * mean_free(residual_factor).square().sum()
    )
    value_energy = donor_value.shape[-1] * centered_norm

    def projected_response(key, value):
        return mean_free(responses(query, key, value, fixed_key, fixed_value)[0])

    jkey, jvalue = torch.autograd.functional.jacobian(projected_response, (donor_key, donor_value), vectorize=True)
    ad_errors = torch.stack(((jkey.square().sum() - key_energy).abs(),
                             (jvalue.square().sum() - value_energy).abs(),
                             (centered.square().sum() - centered_norm).abs(),
                             (conditional.square().sum() - conditional_norm).abs()))
    assert float(ad_errors.max()) < 2e-15
    direction = torch.linspace(-1, 1, len(donor_key), dtype=DTYPE)
    direction = direction - (direction @ donor_mode) * donor_mode / donor_mode.square().sum()
    delta_v = direction[:, None].expand_as(donor_value) * 0.05
    counterfactual = responses(query, donor_key, donor_value + delta_v, fixed_key, fixed_value)[0]
    contrast = counterfactual - context
    common_drift = contrast.mean(dim=0).abs().max()
    assert float(common_drift) < 1e-15

    delta_k = 0.002 * normalized_query[:len(donor_key)].sin()
    plus, plus_d = responses(query, donor_key + delta_k, donor_value + delta_v, fixed_key, fixed_value)
    raw_moment_change = delta_k.T @ donor_value + donor_key.T @ delta_v + delta_k.T @ delta_v
    stable_secant = ((query @ raw_moment_change) - context * (query @ delta_k.sum(0))[:, None]) / plus_d[:, None]
    secant_error = ((plus - context) - stable_secant).abs().max()
    assert float(secant_error) < 1e-15
    return {
        "value_weights_rank": int(torch.linalg.matrix_rank(tx)),
        "mean_center_only_energy": float(centered_norm),
        "common_null_contrast_energy": float(conditional_norm),
        "common_energy": float(donor_mode.square().sum()),
        "unobserved_source_frobenius_error": float(ad_errors.max()),
        "finite_common_response_drift": float(common_drift),
        "finite_contrast_size": float(contrast.norm()),
        "exact_secant_parity_error": float(secant_error),
    }


def exact_quotient_checks():
    random = torch.Generator().manual_seed(SEED)
    q = torch.tensor([[1.38, 0.71, 0.84], [0.78, 1.24, 1.13], [0.96, 1.20, 0.85],
                      [1.32, 0.83, 1.26], [0.67, 1.36, 0.91]], dtype=DTYPE)
    fixed = 0.7 + 0.6 * torch.rand(3, 3, generator=random, dtype=DTYPE)
    diverse = 0.7 + 0.6 * torch.rand(4, 3, generator=random, dtype=DTYPE)
    rank_one = torch.tensor([0.89, 0.97, 1.06, 1.15], dtype=DTYPE)[:, None] * torch.tensor(
        [1.17, 0.92, 0.79], dtype=DTYPE
    )[None, :]
    v = 0.4 * torch.randn(4, 2, generator=random, dtype=DTYPE)
    fixed_v = 0.4 * torch.randn(3, 2, generator=random, dtype=DTYPE)
    collapsed = quotient_case(q, rank_one, v, fixed, fixed_v)
    full = quotient_case(q, diverse, v, fixed, fixed_v)
    assert collapsed["value_weights_rank"] == 1 and collapsed["mean_center_only_energy"] > 1e-6
    assert collapsed["common_null_contrast_energy"] < 1e-30
    assert full["value_weights_rank"] == 3 and full["common_null_contrast_energy"] > 1e-6
    return {"nonuniform_rank_one_counterexample": collapsed, "diverse": full}


def score_gradients():
    values = torch.tensor([6, 0.4], dtype=DTYPE, requires_grad=True)
    exact, harmonic = squared_strength(torch.diag(values))
    ratio = 1 + (values[1] / values[0]).square()
    gram_product = values.square().prod()
    terms = [exact, harmonic, ratio, gram_product]
    gradients = [torch.autograd.grad(term, values, retain_graph=True)[0].tolist() for term in terms]
    assert abs(gradients[0][0]) < 1e-15 and gradients[1][0] > 0 and gradients[2][0] < 0
    assert all(gradient[1] > 0 for gradient in gradients)
    assert 0.5 * exact <= harmonic <= exact
    return dict(zip(("absolute_squared_sigma2", "inverse_trace", "stable_rank", "determinant"),
                    ({"score": float(term.detach()), "scale_gradients": grad}
                     for term, grad in zip(terms, gradients, strict=True)), strict=True))


def chart_check():
    torch.manual_seed(SEED + 100)
    model = build(TriangularBandedPairTransport, 6, 2).double()
    state = repeated_frames(2, 3, pairs=7) + 0.15 * torch.randn(14, 6, dtype=DTYPE)
    donor = state[:8].reshape(4, 2, 6)
    receiver = state[8:]
    first, second = donor[..., :2].unbind(-1)
    scale = donor[..., :2].square().sum(dim=(-1, -2)).sqrt()

    def rotate(steps):
        angles = (steps / scale)[:, None]
        sine, cosine = angles.sin(), angles.cos()
        shifted = torch.stack((cosine * first - sine * second, sine * first + cosine * second), dim=-1)
        return torch.cat((shifted, donor[..., 2:]), dim=-1)

    def observed(steps):
        mapped, _ = model(torch.cat((rotate(steps).flatten(0, 1), receiver), dim=0))
        return mapped[8:].reshape(3, 12)

    zero = torch.zeros(4, dtype=DTYPE)
    j = torch.autograd.functional.jacobian(observed, zero, vectorize=True)
    h = 2e-4
    excites = h * torch.eye(4, dtype=DTYPE)
    numerical = torch.stack([(observed(delta) - observed(-delta)) / (2 * h) for delta in excites], dim=-1)
    jacobian_error = float((numerical - j).abs().max().detach())
    gram_error = max(float(((rotate(delta) @ rotate(delta).mT) - (donor @ donor.mT)).abs().max()) for delta in excites)
    assert jacobian_error < 1e-10 and gram_error < 1e-15
    absolute, soft = squared_strength(j.flatten(0, 1)[:, :2])
    target = torch.linalg.svdvals(j.flatten(0, 1))[1].square()
    assert 0 < 0.5 * absolute <= soft <= absolute <= target
    common, contrast = j.mean(dim=0, keepdim=True), mean_free(j)
    centered = [float(squared_strength((0.6 * value * common + contrast).flatten(0, 1)[:, :2])[1].detach())
                for value in (1, 2, 4)]
    assert centered[0] <= centered[1] <= centered[2]
    return {"normalization": "unit Frobenius tangent per donor", "donor_gram_perturbation_max": gram_error,
            "central_difference_ad_max": jacobian_error, "two_probe_squared_sigma2": float(absolute.detach()),
            "two_probe_inverse_trace": float(soft.detach()), "full_four_probe_squared_sigma2": float(target.detach()),
            "receiver_centered_response_energy": float(contrast.square().sum().detach()),
            "two_probe_inverse_trace_with_rising_common": centered}


def run():
    if OUTPUT.exists():
        raise FileExistsError(f"existing receiver evidence at {OUTPUT}")
    torch.set_num_threads(2)
    evidence = {"device": "cpu", "seed": SEED, "exact_moment_checks": exact_quotient_checks(),
                "metric_scale_gradients": score_gradients(), "physical_chart": chart_check()}
    OUTPUT.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    run()
