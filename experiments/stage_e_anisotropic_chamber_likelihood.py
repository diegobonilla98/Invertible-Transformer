import json
import math
import time
from pathlib import Path

import torch
from scipy.optimize import minimize_scalar

from src.evaluators.anisotropic_chamber_density_teacher import AnisotropicChamberDensityTeacher


OUTPUT = Path(__file__).parent / "results" / "stage_e_anisotropic_chamber_likelihood.json"
CONFIG = {"device": "cpu", "dtype": "float64", "threads": 2, "seeds": [271, 811, 1069], "features": 4,
          "train_tokens": 16, "transfer_tokens": 64, "train_examples": 16384, "test_examples": 12288,
          "sign_collar": 0.22, "source_sensitivity": 0.48, "rate_search_limit": 0.65, "rate_grid_points": 41,
          "gradient_steps": 420, "gradient_batch_size": 160, "gradient_learning_rate": 0.027}
SCALES = (0.42, 0.95, 1.80)


def known_source_score(observation):
    blocks = observation.unflatten(-2, (-1, 8))
    source_difference = blocks[..., 6, :].square().sum(dim=-1) - blocks[..., 7, :].square().sum(dim=-1)
    return (CONFIG["source_sensitivity"] * source_difference.sum(dim=-1) / math.sqrt(blocks.shape[-3])).tanh()


def public_base(observation):
    scales = observation.new_tensor((*SCALES, *SCALES, 1, 1))[:, None]
    blocks = observation.unflatten(-2, (-1, 8))
    return (-0.5 * (blocks / scales).square() - scales.log() - 0.5 * math.log(2 * math.pi)).sum(dim=(-3, -2, -1))


def moment_axis(observation):
    blocks = observation.unflatten(-2, (-1, 8))
    score = known_source_score(observation)
    left = blocks[..., [0, 3], :]
    right = blocks[..., [2, 5], :]
    raw_cross = torch.einsum("b,bgri,bgrj->rij", score, left, right) / (len(left) * blocks.shape[-3])
    symmetric = 0.5 * (raw_cross + raw_cross.mT)
    eigvalues, eigvectors = torch.linalg.eigh((symmetric @ symmetric).sum(dim=0))
    return eigvectors[:, 0], eigvalues


def sufficient_statistics(observation, axis):
    g = observation.unflatten(-2, (-1, 8))[..., :6, :].unflatten(-2, (2, 3))
    projected = g @ axis
    labels = projected > 0
    pair_indices = torch.tensor([[0, 1], [0, 2], [1, 2]], device=observation.device)
    matching = labels[..., pair_indices[:, 0]] == labels[..., pair_indices[:, 1]]
    pair = pair_indices[matching.to(torch.int64).argmax(dim=-1)]
    residuals = g - projected[..., None] * axis
    pair_indices_expanded = pair[..., None].expand(*pair.shape, CONFIG["features"])
    a, b = torch.gather(residuals, -2, pair_indices_expanded).unbind(dim=-2)
    scale_left, scale_right = observation.new_tensor(SCALES)[pair].unbind(dim=-1)
    cut = (projected.square() / CONFIG["sign_collar"]**2).clamp(0, 1)
    gate = (cut.square() * (3 - 2 * cut)).prod(dim=-1)
    form = gate * known_source_score(observation)[:, None, None]
    factor = -0.5 * (scale_left.square().reciprocal() - scale_right.square().reciprocal())
    return (form, factor * (b.square().sum(dim=-1) - a.square().sum(dim=-1)), -factor * (a * b).sum(dim=-1)), pair


def response_log_prob(stats, rates):
    form, power, cross = stats
    half_angle = form * rates
    return half_angle.sin().square() * power + (2 * half_angle).sin() * cross


def fit_rates(stats, split):
    def scalar_mode(local):
        calls = 0

        def loss(rate):
            nonlocal calls
            calls += 1
            correction = response_log_prob(local, rate)
            return -float(correction.mean())

        limit = CONFIG["rate_search_limit"]
        grid = torch.linspace(-limit, limit, CONFIG["rate_grid_points"], dtype=local[0].dtype).tolist()
        scores = [loss(rate) for rate in grid]
        index = scores.index(min(scores))
        low, high = grid[max(0, index - 1)], grid[min(index + 1, len(grid) - 1)]
        result = minimize_scalar(loss, method="bounded", bounds=(low, high), options={"xatol": 1e-10})
        assert result.success
        return result.x, calls

    if split:
        fits = [scalar_mode(tuple(item[..., r] for item in stats)) for r in range(2)]
        return [slope for slope, _ in fits], sum(calls for _, calls in fits)
    slope, calls = scalar_mode(stats)
    return [slope, slope], calls


def gradient_fit(observation, seed):
    random = torch.Generator(device="cpu").manual_seed(seed)
    raw = torch.nn.Parameter(torch.randn(CONFIG["features"], dtype=observation.dtype, generator=random))
    raw_rates = torch.nn.Parameter(torch.zeros(2, dtype=observation.dtype))
    initial = raw.detach().clone()
    optimizer = torch.optim.Adam([raw, raw_rates], lr=CONFIG["gradient_learning_rate"])
    for _ in range(CONFIG["gradient_steps"]):
        idx = torch.randint(len(observation), (CONFIG["gradient_batch_size"],), generator=random)
        statistics, _ = sufficient_statistics(observation[idx], raw / raw.norm())
        response = response_log_prob(statistics, CONFIG["rate_search_limit"] * raw_rates.tanh())
        loss = -response.mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return (raw / raw.norm()).detach(), (CONFIG["rate_search_limit"] * raw_rates.tanh()).detach().tolist(), initial / initial.norm()


def line_error(axis, truth):
    return float(axis.dot(truth).abs().clamp_max(1).acos().rad2deg())


def observed_gap(reference, actual):
    gap = reference - actual
    return {"mean_nats_per_sample": float(gap.mean()), "standard_error_nats_per_sample": float(gap.std() / math.sqrt(len(gap)))}


@torch.no_grad()
def evaluate(axis, rates, observations, known_base, exact_likelihood, reference_route):
    stats, route = sufficient_statistics(observations, axis)
    fitted_score = known_base + response_log_prob(stats, observations.new_tensor(rates)).sum(dim=(-2, -1))
    return {"likelihood_nats_per_example": float(fitted_score.mean()),
            "teacher_minus_model": observed_gap(exact_likelihood, fitted_score),
            "gain_over_unchanged_base_nats_per_example": float((fitted_score - known_base).mean()),
            "pair_recall": float((route == reference_route).all(dim=-1).to(observations).mean())}


def run(seed):
    generator = torch.Generator(device="cpu").manual_seed(seed + 81000)
    key = torch.randn(CONFIG["features"], generator=generator, dtype=torch.float64)
    key = key / key.norm()
    uniform = torch.rand(2, dtype=torch.float64, generator=generator)
    truth = (float(0.35 + 0.036 * uniform[0]), float(-0.25 - 0.071 * uniform[1]))
    oracle = AnisotropicChamberDensityTeacher(key=key.tolist(), receiver_rates=truth,
                                             sign_collar=CONFIG["sign_collar"], source_sensitivity=CONFIG["source_sensitivity"])
    observed = oracle.sample(CONFIG["train_examples"], CONFIG["train_tokens"], seed + 110000)
    clock = time.perf_counter()
    moment, spectrum = moment_axis(observed)
    moment_seconds = time.perf_counter() - clock
    stats, _ = sufficient_statistics(observed, moment)
    known, _ = sufficient_statistics(observed, key)
    methods = {}
    for name, axis, used_stats, full in (("moment_full", moment, stats, True), ("moment_pooled", moment, stats, False),
                                         ("known_axis_full", key, known, True)):
        clock = time.perf_counter()
        rates, calls = fit_rates(used_stats, full)
        methods[name] = {"rates": rates, "axis": axis.tolist(), "axis_error_degrees": line_error(axis, key),
                         "scalar_objective_calls": calls, "rate_fit_seconds": time.perf_counter() - clock}
    clock = time.perf_counter()
    gradient_axis, gradient_rates, initial = gradient_fit(observed, seed + 81100)
    methods["joint_gradient_full"] = {"rates": gradient_rates, "axis": gradient_axis.tolist(),
                                     "axis_error_degrees": line_error(gradient_axis, key),
                                     "initial_axis_error_degrees": line_error(initial, key),
                                     "fit_seconds": time.perf_counter() - clock}
    checks = {}
    for n in (CONFIG["train_tokens"], CONFIG["transfer_tokens"]):
        data = oracle.sample(CONFIG["test_examples"], n, seed + 311000 + n)
        base = public_base(data)
        actual = oracle.log_prob(data)
        torch.testing.assert_close(base, oracle.base_log_prob(data), rtol=0, atol=1e-12)
        teacher_stats, teacher_local = sufficient_statistics(data, key)
        verify = base + response_log_prob(teacher_stats, data.new_tensor(truth)).sum(dim=(-2, -1))
        torch.testing.assert_close(actual, verify, rtol=0, atol=1e-10)
        pairs = oracle.routing(data)[0].remainder(8) - torch.tensor([0, 3])[:, None]
        assert torch.equal(teacher_local, pairs)
        checks[str(n)] = {"closed_density_max_error": float((actual - verify).abs().max()),
                          "teacher_likelihood_nats_per_example": float(actual.mean()),
                          "teacher_gain_over_base": observed_gap(actual, base)}
        for result in methods.values():
            result[str(n)] = evaluate(data.new_tensor(result["axis"]), result["rates"], data, base, actual, pairs)
    return {"seed": seed, "teacher_key": key.tolist(), "teacher_rates": truth, "moment_spectrum": spectrum.tolist(),
            "moment_fit_seconds": moment_seconds, "methods": methods, "teacher": checks}


def main():
    torch.set_num_threads(CONFIG["threads"])
    rows = []
    for seed in CONFIG["seeds"]:
        row = run(seed)
        rows.append(row)
        test = str(CONFIG["transfer_tokens"])
        for name, result in row["methods"].items():
            print(seed, name, result["axis_error_degrees"], result["rates"],
                  result[test]["teacher_minus_model"]["mean_nats_per_sample"], result[test]["pair_recall"], flush=True)
    payload = {"config": CONFIG, "torch": torch.__version__, "rows": rows}
    OUTPUT.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
