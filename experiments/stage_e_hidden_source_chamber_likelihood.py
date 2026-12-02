import json
import math
import time
from pathlib import Path

import torch

from experiments.stage_e_anisotropic_chamber_likelihood import fit_rates, line_error, observed_gap, public_base, response_log_prob
from src.evaluators.anisotropic_chamber_density_teacher import AnisotropicChamberDensityTeacher


OUTPUT = Path(__file__).parent / "results" / "stage_e_hidden_source_chamber_likelihood.json"
CONFIG = {"device": "cpu", "dtype": "float64", "threads": 2, "seeds": [251, 523, 919], "features": 4,
          "train_tokens": 16, "transfer_tokens": 64, "train_examples": 16384, "test_examples": 12288,
          "minimum_hidden_component": 0.17, "sign_collar": 0.22, "source_sensitivity": 0.48,
          "rate_limit": 0.65, "lbfgs_iteration_limit": 36, "lbfgs_evaluation_limit": 55,
          "gradient_steps": 520, "gradient_batch_size": 160, "gradient_learning_rate": 0.023}
SCALES = (0.42, 0.95, 1.80)


class HiddenSourceTeacher(AnisotropicChamberDensityTeacher):
    def __init__(self, axis, source, rates):
        super().__init__(key=axis.tolist(), receiver_rates=rates, sign_collar=CONFIG["sign_collar"],
                         source_sensitivity=CONFIG["source_sensitivity"])
        self.source_direction = source.tolist()

    def source_score(self, x):
        blocks = self._blocks(x)
        powers = blocks[..., 6:8, :].square()
        centered = (powers[..., 0, :] - powers[..., 1, :]).sum(dim=-2)
        difference = (centered * x.new_tensor(self.source_direction)).sum(dim=-1)
        return (self.source_sensitivity * difference / math.sqrt(blocks.shape[-3])).tanh()


def visible_source_contrasts(x):
    weights = x.new_tensor([1, -1])
    groups = x.unflatten(1, (-1, 8))
    paired_source_power = groups[..., 6:8, :].square()
    return torch.einsum("bgsd,s->bd", paired_source_power, weights) / math.sqrt(groups.shape[1])


def moment_directions(x, contrasts):
    blocks = x.unflatten(1, (-1, 8))
    left = blocks[..., [0, 3], :]
    right = blocks[..., [2, 5], :]
    cross = torch.einsum("bc,bgri,bgrj->rcij", contrasts, left, right) / (len(left) * blocks.shape[1])
    symmetric = 0.5 * (cross + cross.mT)
    route_spectrum, route_basis = torch.linalg.eigh((symmetric @ symmetric).sum(dim=(0, 1)))
    traces = symmetric.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    _, source_spectrum, source_basis = torch.linalg.svd(traces, full_matrices=False)
    return route_basis[:, 0], source_basis[0], route_spectrum, source_spectrum


def receiver_statistics(x, axis):
    blocks = x.unflatten(1, (-1, 8))[..., :6, :].unflatten(-2, (2, 3))
    projected = blocks @ axis
    labels = projected > 0
    pair_indices = torch.tensor([[0, 1], [0, 2], [1, 2]], device=x.device)
    paired = labels[..., pair_indices[:, 0]] == labels[..., pair_indices[:, 1]]
    pair = pair_indices[paired.to(torch.int64).argmax(dim=-1)]
    residuals = blocks - projected[..., None] * axis
    endpoints = pair[..., None].expand(*pair.shape, CONFIG["features"])
    a, b = torch.gather(residuals, -2, endpoints).unbind(dim=-2)
    left_precision, right_precision = x.new_tensor(SCALES)[pair].square().reciprocal().unbind(dim=-1)
    cut = (projected.square() / CONFIG["sign_collar"]**2).clamp(0, 1)
    gate = (cut.square() * (3 - 2 * cut)).prod(dim=-1)
    factor = -0.5 * (left_precision - right_precision)
    return (gate, factor * (b.square().sum(dim=-1) - a.square().sum(dim=-1)), -factor * (a * b).sum(dim=-1)), pair


def likelihood_stats(statistics, contrasts, source):
    gate, power, cross = statistics
    score = (CONFIG["source_sensitivity"] * (contrasts @ source)).tanh()
    return gate * score[:, None, None], power, cross


def fit_after_moments(statistics, contrasts, initial_source, separate):
    started = time.perf_counter()
    anchor, rate_calls = fit_rates(likelihood_stats(statistics, contrasts, initial_source), separate)
    source = torch.nn.Parameter(initial_source.clone())
    size = 2 if separate else 1
    rates = torch.nn.Parameter((contrasts.new_tensor(anchor[:size]) / CONFIG["rate_limit"]).atanh())
    optimizer = torch.optim.LBFGS([source, rates], max_iter=CONFIG["lbfgs_iteration_limit"],
                                  max_eval=CONFIG["lbfgs_evaluation_limit"], line_search_fn="strong_wolfe")
    calls = 0

    def closure():
        nonlocal calls
        calls += 1
        optimizer.zero_grad(set_to_none=True)
        stats = likelihood_stats(statistics, contrasts, source / source.norm())
        loss = -response_log_prob(stats, CONFIG["rate_limit"] * rates.tanh()).mean()
        loss.backward()
        return loss

    optimizer.step(closure)
    direction = source.detach() / source.detach().norm()
    rate = (CONFIG["rate_limit"] * rates.detach().tanh()).expand(2)
    return direction, rate, {"scalar_rate_evaluations": rate_calls, "lbfgs_evaluations": calls,
                             "fit_seconds": time.perf_counter() - started}


def gradient_only(x, contrasts, seed):
    started = time.perf_counter()
    random = torch.Generator(device="cpu").manual_seed(seed)
    initial = torch.randn(2, CONFIG["features"], dtype=x.dtype, generator=random)
    initial = initial / initial.norm(dim=-1, keepdim=True)
    axis = torch.nn.Parameter(initial[0].clone())
    source = torch.nn.Parameter(initial[1].clone())
    rates = torch.nn.Parameter(x.new_zeros(2))
    optimizer = torch.optim.Adam([axis, source, rates], lr=CONFIG["gradient_learning_rate"])
    for _ in range(CONFIG["gradient_steps"]):
        index = torch.randint(len(x), (CONFIG["gradient_batch_size"],), generator=random)
        base_stats, _ = receiver_statistics(x[index], axis / axis.norm())
        stats = likelihood_stats(base_stats, contrasts[index], source / source.norm())
        loss = -response_log_prob(stats, CONFIG["rate_limit"] * rates.tanh()).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return (axis.detach() / axis.detach().norm(), source.detach() / source.detach().norm(),
            CONFIG["rate_limit"] * rates.detach().tanh(), initial, time.perf_counter() - started)


def dense_direction(random):
    vector = torch.randn(CONFIG["features"], generator=random, dtype=torch.float64)
    vector /= vector.norm()
    while vector.abs().min() < CONFIG["minimum_hidden_component"]:
        vector = torch.randn(CONFIG["features"], generator=random, dtype=torch.float64)
        vector /= vector.norm()
    return vector


def fit_metadata(axis, source, rates, true_axis, true_source, true_rates):
    reversal = source.dot(true_source).sign()
    aligned_rates = reversal * rates
    return {"axis": axis.tolist(), "source_direction": source.tolist(), "rates": rates.tolist(),
            "axis_error_degrees": line_error(axis, true_axis), "source_direction_error_degrees": line_error(source, true_source),
            "aligned_rates": aligned_rates.tolist(), "aligned_rate_errors": (aligned_rates - true_rates).abs().tolist(),
            "both_rate_signs_correct_up_to_common_reversal": bool((aligned_rates.sign() == true_rates.sign()).all())}


def evaluate(axis, source, rates, x, contrasts, base, teacher_score, teacher_pairs, true_source):
    base_stats, pairs = receiver_statistics(x, axis)
    statistics = likelihood_stats(base_stats, contrasts, source)
    ll = base + response_log_prob(statistics, rates).sum(dim=(-2, -1))
    source_response = (CONFIG["source_sensitivity"] * (contrasts @ source)).tanh() * source.dot(true_source).sign()
    true_response = (CONFIG["source_sensitivity"] * (contrasts @ true_source)).tanh()
    return {"mean_log_likelihood_nats_per_sample": float(ll.mean()),
            "teacher_minus_model": observed_gap(teacher_score, ll),
            "model_gain_over_base": observed_gap(ll, base),
            "pair_recall": float((pairs == teacher_pairs).all(dim=-1).double().mean()),
            "source_response_rmse_up_to_common_reversal": float((source_response - true_response).square().mean().sqrt())}


def run(seed):
    generator = torch.Generator(device="cpu").manual_seed(seed + 81000)
    true_axis = dense_direction(generator)
    true_source = dense_direction(generator)
    u = torch.rand(2, generator=generator, dtype=torch.float64)
    true_rates = torch.stack((0.35 + 0.036 * u[0], -0.25 - 0.071 * u[1]))
    teacher = HiddenSourceTeacher(true_axis, true_source, true_rates.tolist())
    x = teacher.sample(CONFIG["train_examples"], CONFIG["train_tokens"], seed + 110000)
    contrasts = visible_source_contrasts(x)
    started = time.perf_counter()
    axis, initial_source, axis_spectrum, source_spectrum = moment_directions(x, contrasts)
    moment_seconds = time.perf_counter() - started
    statistics, _ = receiver_statistics(x, axis)
    methods = {}
    for name, split in (("moment_full", True), ("moment_pooled", False)):
        source, rates, fit_details = fit_after_moments(statistics, contrasts, initial_source, split)
        methods[name] = fit_metadata(axis, source, rates, true_axis, true_source, true_rates) | fit_details
    g_axis, g_source, g_rates, initial, elapsed = gradient_only(x, contrasts, seed + 81100)
    methods["joint_gradient_full"] = fit_metadata(g_axis, g_source, g_rates, true_axis, true_source, true_rates) | {
        "initial_axis_error_degrees": line_error(initial[0], true_axis),
        "initial_source_direction_error_degrees": line_error(initial[1], true_source), "fit_seconds": elapsed}
    teacher_checks = {}
    for n in (CONFIG["train_tokens"], CONFIG["transfer_tokens"]):
        observed = teacher.sample(CONFIG["test_examples"], n, seed + 311000 + n)
        public_contrasts = visible_source_contrasts(observed)
        base = public_base(observed)
        actual = teacher.log_prob(observed)
        teacher_stats, teacher_local = receiver_statistics(observed, true_axis)
        stats = likelihood_stats(teacher_stats, public_contrasts, true_source)
        direct = base + response_log_prob(stats, true_rates).sum(dim=(-2, -1))
        sign_reversed = base + response_log_prob(likelihood_stats(teacher_stats, public_contrasts, -true_source), -true_rates).sum(dim=(-2, -1))
        teacher_routes = teacher.routing(observed)[0].remainder(8) - torch.tensor([0, 3])[:, None]
        assert torch.equal(teacher_local, teacher_routes) and torch.equal(direct, sign_reversed)
        torch.testing.assert_close(actual, direct, atol=1e-10, rtol=0)
        teacher_checks[str(n)] = {"teacher_mean_log_likelihood_nats_per_sample": float(actual.mean()),
                                  "teacher_gain_over_base": observed_gap(actual, base),
                                  "closed_density_max_error": float((actual - direct).abs().max())}
        for fit in methods.values():
            a, d, r = (observed.new_tensor(fit[key]) for key in ("axis", "source_direction", "rates"))
            fit[str(n)] = evaluate(a, d, r, observed, public_contrasts, base, actual, teacher_routes, true_source)
    return {"seed": seed, "teacher_axis": true_axis.tolist(), "teacher_source_direction": true_source.tolist(),
            "teacher_rates": true_rates.tolist(), "moment_axis_error_degrees": line_error(axis, true_axis),
            "moment_initial_source_error_degrees": line_error(initial_source, true_source),
            "moment_axis_spectrum": axis_spectrum.tolist(), "moment_source_spectrum": source_spectrum.tolist(),
            "moment_seconds": moment_seconds, "teacher": teacher_checks, "methods": methods}


def main():
    torch.set_num_threads(CONFIG["threads"])
    rows = []
    for seed in CONFIG["seeds"]:
        row = run(seed)
        rows.append(row)
        for name, result in row["methods"].items():
            score = result[str(CONFIG["transfer_tokens"])]
            print(seed, name, result["axis_error_degrees"], result["source_direction_error_degrees"],
                  result["aligned_rates"], score["teacher_minus_model"]["mean_nats_per_sample"], score["pair_recall"], flush=True)
    OUTPUT.write_text(json.dumps({"config": CONFIG, "torch": torch.__version__, "rows": rows}, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
