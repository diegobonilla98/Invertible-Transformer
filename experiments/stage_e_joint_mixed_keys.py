import itertools
import json
import statistics
import time
from pathlib import Path

import torch

from experiments.stage_e_mixed_routing import partner_hits, unit_key
from experiments.stage_e_phase_contrast_routing import projection_contrast
from experiments.stage_e_phase_moment_routing import key_angle, tangent_axes
from src.candidates.routing import sorted_routing
from src.evaluators.mixed_routing_teacher import mixed_teacher_routing


OUTPUT = Path(__file__).parent / "results" / "stage_e_joint_mixed_keys_v1"
CONFIG = {
    "seeds": [991, 1117, 1237], "methods": ["random_joint", "contrast_joint"],
    "regimes": {"aligned": [1.65, 1.60], "weak_antialigned": [1.65, -0.95]},
    "pairs_of_planes": [[0, 3, 5], [1, 2, 4]], "planes": 6,
    "teacher_keys": [[0.53, -0.42, 0.34, 0.19, -0.52, 0.32], [-0.38, 0.29, 0.45, 0.54, 0.27, 0.39]],
    "tokens": 16, "transfer_tokens": 32, "selection_samples": 1536, "test_samples": 768,
    "threads": 2, "cutoff": 0.20, "report_gate": 0.001, "probe_gain": 1.35,
    "base_directions": 72, "refinement_radii": [0.095, 0.042, 0.016, 0.006, 0.002, 0.00065],
    "probe_block": 6, "calibration_points": 25,
}


def permutations(x, projector):
    return torch.take_along_dim(x, projector[..., None], dim=-2)


def gaussian(x):
    return -0.5 * (x.square() + 1.8378770664093453).sum(dim=(-2, -1))


def make_heads(gains):
    return [(torch.tensor(key, dtype=torch.float64), tuple(planes), gain)
            for key, planes, gain in zip(CONFIG["teacher_keys"], CONFIG["pairs_of_planes"], gains)]


def transform(x, heads, direction, symmetric_shape=False):
    data = torch.view_as_complex(x.unflatten(-1, (-1, 2)).contiguous())
    output = data.clone()
    logdet = x.new_zeros(x.shape[:-2])
    end = 2 * (x.shape[-2] // 2)
    for key, planes, gain in heads:
        order, gate = mixed_teacher_routing(x, key, CONFIG["cutoff"])
        chosen = torch.tensor(planes, dtype=torch.long)
        ordered = permutations(data.index_select(-1, chosen), order)
        z, w = ordered[..., :end:2, :], ordered[..., 1:end:2, :]
        r, s = z.abs().square(), w.abs().square()
        divisor = 1 + s if symmetric_shape else (1 + s).sqrt()
        c = (direction * gain) * gate[..., None] * w / divisor
        offset = c.conj() * z / (1 + r)
        mapped = (z + c * r / (1 + r)) / (1 + offset)
        ld = torch.log1p(-offset.abs().square()) - 2 * (1 + offset).abs().log()
        logdet = logdet + ld.sum(dim=(-2, -1))
        updated = torch.stack((mapped, w), dim=-2).flatten(-3, -2)
        if end != order.shape[-1]:
            updated = torch.cat((updated, ordered[..., end:, :]), dim=-2)
        output.index_copy_(-1, chosen, permutations(updated, order.argsort(dim=-1)))
    return torch.view_as_real(output).flatten(-2), logdet


def sample(size, tokens, seed):
    random = torch.Generator().manual_seed(seed)
    return torch.randn(size, tokens, 2 * CONFIG["planes"], dtype=torch.float64, generator=random)


class RouteProbe:
    def __init__(self, x):
        z = torch.view_as_complex(x.unflatten(-1, (-1, 2)).contiguous())
        energy = z.abs().square()
        self.powers = energy / (1 + energy)
        self.phases = z / energy.sqrt().clamp_min(1e-14)
        self.left = z.conj() / (1 + energy)
        self.right = z / (1 + energy).sqrt()

    def offsets(self, candidates):
        scores = torch.einsum("bnp,kp->kbn", self.powers, candidates)
        route = sorted_routing(scores, CONFIG["cutoff"] / self.powers.shape[-2])
        return route.gate[..., None] * permutations(self.left[None], route.order[..., ::2]) * permutations(
            self.right[None], route.order[..., 1::2])

    @staticmethod
    def increments(offset, gain):
        value = -gain * offset
        magnitude = value.real.square() + value.imag.square()
        return torch.log1p(-magnitude) - torch.log1p(2 * value.real + magnitude)

    def score(self, candidates):
        pieces = []
        for batch in candidates.split(CONFIG["probe_block"]):
            offset = self.offsets(batch)[:, None]
            gain = offset.real.new_tensor([CONFIG["probe_gain"], -CONFIG["probe_gain"]]).reshape(1, 2, 1, 1, 1)
            pieces.append(self.increments(offset, gain).sum(dim=-2).mean(dim=-2))
        return torch.cat(pieces)

    def gain(self, key, planes, sign):
        offsets = self.offsets(key[None]).squeeze(0)[..., list(planes)]
        gains = sign * torch.linspace(0, 1.92, CONFIG["calibration_points"], dtype=offsets.real.dtype)
        scores = self.increments(offsets[None], gains[:, None, None, None]).sum(dim=(-2, -1)).mean(dim=-1)
        return float(gains[scores.argmax()])


def partitions(planes):
    masks = torch.zeros(10, planes, dtype=torch.float64)
    for index, choices in enumerate(itertools.combinations(range(1, planes), planes // 2 - 1)):
        masks[index, [0, *choices]] = 1
    return masks


def choose_pair(scores, masks):
    left = torch.einsum("ksp,ap->aks", scores, masks).flatten(-2)
    right = torch.einsum("ksp,ap->aks", scores, 1 - masks).flatten(-2)
    left_score, left_idx = left.max(dim=-1)
    right_score, right_idx = right.max(dim=-1)
    selected = (left_score + right_score).argmax()
    choices = (int(left_idx[selected]), int(right_idx[selected]))
    return [(index // 2, 1 if index % 2 == 0 else -1, tuple(torch.where(mask > 0)[0].tolist()))
            for index, mask in zip(choices, (masks[selected], 1 - masks[selected]))]


def phase_initializers(probe, masks):
    first, second = torch.triu_indices(probe.powers.shape[-2], probe.powers.shape[-2], offset=1)
    cosine = (probe.phases[:, first] * probe.phases[:, second].conj()).real
    components = cosine.pow(3).flatten(0, 1)
    difference = (probe.powers[:, first] - probe.powers[:, second]).flatten(0, 1)
    association = (components.mT @ components / len(components)).abs()
    score = ((masks @ association) * masks + ((1 - masks) @ association) * (1 - masks)).sum(dim=-1)
    winner = masks[score.argmax()]
    initial = []
    for mask in (winner, 1 - winner):
        weights = components @ (mask / mask.sum())
        moment = difference.mT @ (difference * weights[:, None])
        _, vectors = torch.linalg.eigh((moment + moment.mT) * 0.5)
        for index, polarity in ((0, 1), (-1, -1)):
            axis, _ = projection_contrast(difference, polarity * weights, vectors[:, index].contiguous())
            initial.extend((axis, -axis))
    proposed = [tuple(torch.where(mask > 0)[0].tolist()) for mask in (winner, 1 - winner)]
    return torch.stack(initial), proposed


def fit(method, observations, seed):
    started = time.perf_counter()
    probe = RouteProbe(observations)
    masks = partitions(observations.shape[-1] // 2)
    random = torch.Generator().manual_seed(seed + 50000)
    bank = unit_key(torch.randn(CONFIG["base_directions"] // 2, observations.shape[-1] // 2,
                                generator=random, dtype=observations.dtype))
    bank = torch.stack((bank, -bank), dim=-2).flatten(0, 1)
    cluster = None
    if method == "contrast_joint":
        axes, cluster = phase_initializers(probe, masks)
        bank = torch.cat((axes, bank[len(axes):]))
    scores = probe.score(bank)
    for radius in CONFIG["refinement_radii"]:
        proposals = []
        for index, _, _ in choose_pair(scores, masks):
            center = bank[index]
            axes = tangent_axes(center)
            spokes = torch.cat((axes, -axes))
            proposals.append(center * torch.cos(center.new_tensor(radius)) + spokes * torch.sin(center.new_tensor(radius)))
        local = torch.cat(proposals)
        bank = torch.cat((bank, local))
        scores = torch.cat((scores, probe.score(local)))
    heads = [(bank[index], planes, probe.gain(bank[index], planes, sign)) for index, sign, planes in choose_pair(scores, masks)]
    return heads, {"route_probes": len(bank), "gain_probes": 2 * CONFIG["calibration_points"],
                   "selection_seconds": time.perf_counter() - started, "unsupervised_initial_plane_clustering": cluster}


def align_heads(current, truth):
    if len(set(current[0][1]) & set(truth[0][1])) < len(set(current[1][1]) & set(truth[0][1])):
        return list(reversed(current))
    return current


def head_metrics(data, current, expected):
    key, planes, gain = current
    truth_key, truth_planes, strength = expected
    truth_order, truth_gate = mixed_teacher_routing(data, truth_key, CONFIG["cutoff"])
    probe = RouteProbe(data)
    found = sorted_routing(probe.powers @ key, CONFIG["cutoff"] / data.shape[-2])
    active = truth_gate > CONFIG["report_gate"]
    found_gate = found.gate > CONFIG["report_gate"]
    if gain == 0:
        found_gate = torch.zeros_like(found_gate)
    directed = partner_hits(truth_order, found.order, found_gate, directed=True) & active
    unordered = partner_hits(truth_order, found.order, found_gate, directed=False) & active
    return {"directed_recall": float(directed.sum() / active.sum().clamp_min(1)),
            "undirected_recall": float(unordered.sum() / active.sum().clamp_min(1)),
            "oriented_key_error_degrees": key_angle(key, truth_key),
            "projective_key_error_degrees": key_angle(key, truth_key, oriented=False),
            "active_teacher_fraction": float(active.double().mean()),
            "plane_accuracy": len(set(planes) & set(truth_planes)) / len(truth_planes),
            "gain_absolute_error": abs(gain - strength)}


def evaluate(x, oracle_ld, generated_y, model, truth):
    by_head = [head_metrics(x, found, head) for found, head in zip(align_heads(model, truth), truth)]
    preimage, inverse_ld = transform(x, model, -1)
    recomposed, round_ld = transform(preimage, model, 1)
    forward, forward_ld = transform(generated_y, model, 1)
    recovered, backward_ld = transform(forward, model, -1)
    return {"head_0": by_head[0], "head_1": by_head[1],
            "excess_nats_per_coordinate": float((oracle_ld - inverse_ld).mean() / x[0].numel()),
            "gaussian_excess_nats_per_coordinate": float(oracle_ld.mean() / x[0].numel()),
            "inverse_forward_relative": float((recovered - generated_y).norm() / generated_y.norm()),
            "forward_inverse_independent_relative": float((recomposed - x).norm() / x.norm()),
            "logdet_closure": max(float((inverse_ld + round_ld).abs().max()),
                                  float((forward_ld + backward_ld).abs().max())),
            "gaussian_radius_invariance_max": float((gaussian(preimage) - gaussian(x)).abs().max())}


def preflight():
    heads = make_heads(CONFIG["regimes"]["aligned"])
    x = sample(256, 16, 3314)
    z, ld = transform(x, heads, 1)
    back, ild = transform(z, heads, -1)
    other, _ = transform(z, [(-key, planes, gain) for key, planes, gain in heads], -1, symmetric_shape=True)
    symmetric, symmetric_ld = transform(z, heads, -1, symmetric_shape=True)
    _, reverse_ld = transform(z, [(-key, planes, gain) for key, planes, gain in heads], -1, symmetric_shape=True)
    _, asymmetric_ld = transform(z, [(-key, planes, gain) for key, planes, gain in heads], -1)
    probe = RouteProbe(z)
    trial_key, trial_planes, _ = heads[0]
    trial_gain = CONFIG["probe_gain"]
    _, reference = transform(z, [(trial_key, trial_planes, trial_gain)], -1)
    values = probe.score(unit_key(trial_key)[None])[0, 0, list(trial_planes)].sum()
    audit = {"inverse_forward_relative": float((back - x).norm() / x.norm()),
             "logdet_closure_max": float((ld + ild).abs().max()),
             "exact_likelihood_probe_agreement": abs(float(reference.mean() - values)),
             "symmetric_sign_reversal_logdet_max": float((symmetric_ld - reverse_ld).abs().max()),
             "symmetric_sign_reversal_preimage_relative": float((other - symmetric).norm() / symmetric.norm()),
             "asymmetric_sign_reversal_excess_mean": float((ild - asymmetric_ld).mean())}
    assert max(audit[key] for key in ("inverse_forward_relative", "logdet_closure_max", "exact_likelihood_probe_agreement",
                                     "symmetric_sign_reversal_logdet_max")) < 1e-11, audit
    assert audit["symmetric_sign_reversal_preimage_relative"] > 0.03 and audit["asymmetric_sign_reversal_excess_mean"] > 0
    return audit


def summarize(values):
    if isinstance(values[0], dict):
        return {key: summarize([item[key] for item in values]) for key in values[0]}
    return {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values)}


def main():
    torch.set_num_threads(CONFIG["threads"])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    metadata = {**CONFIG, "device": "cpu", "torch": torch.__version__}
    (OUTPUT / "config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    (OUTPUT / "checks.json").write_text(json.dumps(preflight(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    runs = OUTPUT / "runs.jsonl"
    rows = [json.loads(line) for line in runs.read_text(encoding="utf-8").splitlines()] if runs.exists() else []
    done = {(row["seed"], row["method"], row["regime"]) for row in rows}
    with runs.open("a", encoding="utf-8", buffering=1) as log:
        for regime, strengths in CONFIG["regimes"].items():
            teacher = make_heads(strengths)
            for seed in CONFIG["seeds"]:
                train, _ = transform(sample(CONFIG["selection_samples"], CONFIG["tokens"], seed + 10000), teacher, 1)
                tests = {}
                for split, tokens in (("test", CONFIG["tokens"]), ("double_length", CONFIG["transfer_tokens"])):
                    indep_base = sample(CONFIG["test_samples"], tokens, seed + 40000 + tokens)
                    observed, j = transform(sample(CONFIG["test_samples"], tokens, seed + 20000 + tokens), teacher, 1)
                    tests[split] = observed, -j, indep_base
                for method in CONFIG["methods"]:
                    if (seed, method, regime) in done:
                        continue
                    model, info = fit(method, train, seed)
                    row = {"regime": regime, "seed": seed, "method": method, **info,
                           "heads": [{"key": key.tolist(), "planes": planes, "gain": gain} for key, planes, gain in model]}
                    for split, test in tests.items():
                        row[split] = evaluate(*test, model, teacher)
                    log.write(json.dumps(row, allow_nan=False) + "\n")
                    rows.append(row)
                    print(regime, method, seed, row["test"]["head_0"]["directed_recall"],
                          row["test"]["head_1"]["directed_recall"], row["test"]["excess_nats_per_coordinate"], flush=True)
    expected = {(seed, method, regime) for seed in CONFIG["seeds"] for method in CONFIG["methods"] for regime in CONFIG["regimes"]}
    assert len(rows) == len(expected) and {(row["seed"], row["method"], row["regime"]) for row in rows} == expected
    summary = {}
    for regime in CONFIG["regimes"]:
        summary[regime] = {}
        for method in CONFIG["methods"]:
            group = [row for row in rows if row["regime"] == regime and row["method"] == method]
            summary[regime][method] = {key: summarize([row[key] for row in group]) for key in (
                "route_probes", "gain_probes", "selection_seconds", "test", "double_length")}
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
