import json
import math
import time
from pathlib import Path

import torch

from src.architectures.fit import FeatureTransport, SequenceFlow
from src.architectures.hybrid import Composition
from src.baselines.coupling import AttentionCoupling
from src.candidates.harmonic_phase_edges import HarmonicPhaseEdges, matching_order
from src.evaluators.phase_graph_teacher import PhaseGraphTeacher


ROOT = Path(__file__).parent / "results"
OUTPUT = ROOT / "stage_e_phase_graph_v1"
CONFIG = {"seeds": [941, 947, 953], "train_tokens": 32, "transfer_tokens": 64, "stride": 8,
          "train_examples": 10240, "held_examples": 4096, "batch": 96, "steps": 500, "lr": 0.012,
          "teacher_strength": 0.82, "heads": 2, "width": 5, "phase_limit": 0.9, "device": "cpu",
          "dense_width": 6, "dense_layers": 4}
MODELS = {
    "direct_second": {"levels": (3,), "topology": "butterfly", "order": 2},
    "direct_first": {"levels": (3,), "topology": "butterfly", "order": 1},
    "direct_local": {"levels": (3,), "topology": "butterfly", "order": 2, "conditioning": "local"},
    "angle_coupling": {"levels": (3,), "topology": "butterfly", "order": 2, "coupling": True},
    "disconnected": {"levels": (0, 1, 2, 0), "topology": "butterfly", "order": 2},
    "connected": {"levels": (0, 1, 2, 3), "topology": "butterfly", "order": 2},
    "adjacent_four": {"levels": (0, 1, 0, 1), "topology": "adjacent", "order": 2},
    "adjacent_five": {"levels": (0, 1, 0, 1, 0), "topology": "adjacent", "order": 2},
    "dense_coupling": None,
}


def build_model(name):
    settings = MODELS[name]
    if settings is None:
        return SequenceFlow(2, lambda: AttentionCoupling(2, CONFIG["dense_width"], positional=True),
                            CONFIG["dense_layers"], feature_factory=FeatureTransport)
    options = {key: value for key, value in settings.items() if key != "levels"}
    return Composition([HarmonicPhaseEdges(level=level, heads=CONFIG["heads"], width=CONFIG["width"],
                                          limit=CONFIG["phase_limit"], **options) for level in settings["levels"]])


def schedule_coverage(name, tokens, teacher):
    spec = MODELS[name]
    if spec is None:
        return None
    topology, levels = spec["topology"], spec["levels"]
    positions = torch.arange(tokens)
    pairs = []
    for level in levels:
        order, count = matching_order(positions, topology, level)
        pairs.append(order[:2 * count].reshape(-1, 2).tolist())
    descendants = [{i} for i in range(tokens)]
    factors = []
    for matching in reversed(pairs):
        updated = descendants.copy()
        for i, j in matching:
            scope = descendants[i] | descendants[j]
            updated[i] = updated[j] = scope
            factors.append(scope)
        descendants = updated
    targets = teacher.pair_indices(tokens).tolist()
    covered = [any(set(edge) <= scope for scope in factors) for edge in targets]
    return {"covered_teacher_edges": sum(covered), "teacher_edges": len(targets),
            "maximum_logdet_scope": max(map(len, factors)), "covered": covered}


def model_score(name, model, base, state):
    if name == "dense_coupling":
        latent, increment = model.inverse(state)
        return base.base_log_prob(latent) + increment
    return base.base_log_prob(state) + model.inverse(state)[1]


def wrap_moment(state, reference, teacher):
    angles = torch.atan2(state[..., 1], state[..., 0])
    index = teacher.pair_indices(state.shape[-2], device=state.device)
    delta = angles.index_select(-1, index[:, 0]) - angles.index_select(-1, index[:, 1])
    conditioning = teacher.regime_score(reference)
    signed = (2 * delta - teacher.angle).cos() * conditioning.sign()[:, None]
    return float(signed.mean())


@torch.no_grad()
def measure(name, model, teacher, observations, generated_base):
    tokens = observations.shape[-2]
    estimate = torch.cat([model_score(name, model, teacher, batch).double() for batch in observations.split(256)])
    base_score = teacher.base_log_prob(observations).double()
    exact = teacher.log_prob(observations).double()
    gap = (exact - estimate) / tokens
    score_gain = (estimate - base_score) / tokens
    example_y, example_x = observations[:32], generated_base[:32]
    z, inverse_ld = model.inverse(example_y)
    y, forward_ld = model(z)
    generated, ld = model(example_x)
    reconstructed, il = model.inverse(generated)
    model_samples = torch.cat([model(batch)[0] for batch in generated_base.split(256)])
    amplitude = teacher.amplitudes(observations)
    floor = -torch.log1p(-amplitude.abs().square())
    scope = schedule_coverage(name, tokens, teacher)
    scope_floor = None if scope is None else float(floor[..., [not coverage for coverage in scope["covered"]]].sum(dim=-1).mean() / tokens)
    return {"oracle_excess_nats_per_plane": float(gap.mean()),
            "excess_standard_error": float(gap.std() / math.sqrt(len(gap))),
            "gain_over_base_nats_per_plane": float(score_gain.mean()),
            "analytic_product_floor": float(floor.sum(dim=-1).mean() / tokens),
            "analytic_uncovered_scope_floor": scope_floor, "scope": scope,
            "teacher_gain_nats_per_plane": float((exact - base_score).mean() / tokens),
            "observed_signed_second_moment": wrap_moment(observations, observations, teacher),
            "sampled_signed_second_moment": wrap_moment(model_samples, generated_base, teacher),
            "analytic_signed_second_moment": float(teacher.amplitudes(generated_base).abs().mean()),
            "independent_inverse_forward_max": float((y - example_y).abs().max()),
            "forward_inverse_max": float((reconstructed - example_x).abs().max()),
            "logdet_closure_max": max(float((inverse_ld + forward_ld).abs().max()), float((ld + il).abs().max()))}


def train_model(name, seed, teacher, observations, indices, heldout):
    torch.manual_seed(seed)
    model = build_model(name).to(CONFIG["device"])
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["lr"])
    start = time.perf_counter()
    for step, index in enumerate(indices):
        if step == 3 * len(indices) // 4:
            optimizer.param_groups[0]["lr"] *= 0.3
        x = observations[index]
        if MODELS[name] is None:
            loss = -model_score(name, model, teacher, x).mean() / x.shape[-2]
        else:
            loss = -model.inverse(x)[1].mean() / x.shape[-2]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    if CONFIG["device"] == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return {"seed": seed, "model": name, "parameters": sum(p.numel() for p in model.parameters()),
            "seconds": elapsed, "heldout": {str(n): measure(name, model, teacher, *held) for n, held in heldout.items()}}


def main():
    torch.set_num_threads(2)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    settings = {"config": CONFIG, "models": {name: None if spec is None else {**spec, "levels": list(spec["levels"])}
                                               for name, spec in MODELS.items()}, "torch": torch.__version__}
    meta = OUTPUT / "config.json"
    if meta.exists():
        assert json.loads(meta.read_text(encoding="utf-8")) == settings
    else:
        meta.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    path = OUTPUT / "runs.jsonl"
    complete = {tuple(row[key] for key in ("seed", "model"))
                for row in map(json.loads, path.read_text(encoding="utf-8").splitlines())} if path.exists() else set()
    with path.open("a", encoding="utf-8", buffering=1) as log:
        for seed in CONFIG["seeds"]:
            random = torch.Generator().manual_seed(seed + 2741)
            angle = 2 * math.pi * float(torch.rand((), generator=random))
            teacher = PhaseGraphTeacher(stride=CONFIG["stride"], angle=angle, strength=CONFIG["teacher_strength"])
            options = {"dtype": torch.float32, "device": CONFIG["device"]}
            observed = teacher.sample(CONFIG["train_examples"], CONFIG["train_tokens"], seed + 3013, **options)
            batches = torch.randint(len(observed), (CONFIG["steps"], CONFIG["batch"]), generator=random)
            heldout = {}
            for n in (CONFIG["train_tokens"], CONFIG["transfer_tokens"]):
                heldout[n] = (teacher.sample(CONFIG["held_examples"], n, seed + 7103 + n, **options),
                              teacher.sample_base(CONFIG["held_examples"], n, seed + 8803 + n, **options))
            for name in MODELS:
                if (seed, name) in complete:
                    continue
                result = train_model(name, seed, teacher, observed, batches, heldout)
                result["teacher_axis"] = angle
                log.write(json.dumps(result, allow_nan=False) + "\n")
                metrics = result["heldout"][str(CONFIG["transfer_tokens"])]
                print(seed, name, f"gap {metrics['oracle_excess_nats_per_plane']:.6f}",
                      f"moment {metrics['sampled_signed_second_moment']:.5f}", f"{result['seconds']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
