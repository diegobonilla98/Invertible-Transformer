import hashlib
import json
import math
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from scipy.special import softmax

from research.independent_audit.speech.models import SpeechFlow


DIRECTORY = Path(__file__).resolve().parent
CACHE = DIRECTORY.parents[2] / ".cache" / "spoken_arabic_digits"
WEIGHTS = DIRECTORY / "weights"
SEEDS = (317, 719)
BUDGETS = ("updates", "wall")
ARMS = ("isolated", "bypass", "coupling")
OUTPUT = DIRECTORY / "independent_replay.json"
SCORE_ATOL = 2e-8


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_source(name, utterances_per_digit):
    path = CACHE / name
    body = path.read_bytes()
    data = []
    labels = []
    source_ids = []
    frame_counts = []
    pending = []
    for line in body.splitlines() + [b""]:
        if line.strip():
            pending.append(line)
        elif pending:
            length = len(pending)
            source_id = len(frame_counts)
            frame_counts.append(length)
            if length >= 8:
                first = (length - 8) // 2
                block = np.fromstring(b" ".join(pending[first:first + 8]), sep=" ", dtype=np.float32)
                data.append(block.reshape(8, 13)[:, 1:])
                labels.append(source_id // utterances_per_digit)
                source_ids.append(source_id)
            pending.clear()
    array = np.stack(data)
    labels = np.asarray(labels)
    assert len(frame_counts) == 10 * utterances_per_digit and np.isfinite(array).all()
    counts = np.bincount(labels, minlength=10)
    meta = {"source_sha256": hashlib.sha256(body).hexdigest(), "eligible_sha256": hashlib.sha256(array.tobytes()).hexdigest(),
            "source_utterances": len(frame_counts), "eligible_utterances": len(array),
            "excluded_utterances": len(frame_counts) - len(array), "eligible_per_digit": counts.tolist(),
            "excluded_per_digit": (utterances_per_digit - counts).tolist()}
    return array.astype(np.float64), labels, np.asarray(source_ids), meta


def linear(state, block, name, x):
    base = f"blocks.{block}.{name}."
    out = x @ state[base + "weight"].T
    if base + "bias" in state:
        out += state[base + "bias"]
    return out


def stretch(x, gain):
    transformed = np.arcsinh(np.exp(gain) * np.sinh(x))
    return transformed, gain + np.log(np.cosh(x)) - np.log(np.cosh(transformed))


def cutoff(value, low, high):
    u = np.clip((value - low) / (high - low), 0., 1.)
    return np.where(u <= .5, 1 - u**3 * (10 - 15*u + 6*u*u),
                    (1-u)**3 * (10 - 15*(1-u) + 6*(1-u)**2))


def isolation(a):
    delta = a[:, :, None] - a[:, None, :]
    crowd = np.exp(-np.sqrt(1 + np.sum(delta**2, axis=-1)))
    i = np.arange(a.shape[1])
    crowd[:, i, i] = 0
    return cutoff(crowd.sum(axis=-1), .04, .09)


def raw_scores(state, arm, x, correction, bypass=False):
    ls = state["log_scale"]
    n = x.shape[1]
    logdet = np.full(len(x), n * ls.sum())
    route_usage = np.zeros((3, 3))
    for index, rotation in enumerate(state["mixers"]):
        x = x @ rotation.T
        if arm == "coupling":
            fixed, active = np.split(x, 2, axis=-1)
            q = linear(state, index, "query", fixed)
            k = linear(state, index, "key", fixed)
            received = softmax(q @ np.swapaxes(k, 1, 2), axis=-1) @ fixed
            features = np.concatenate((fixed, received), axis=-1)
            controls = linear(state, index, "readout", np.tanh(linear(state, index, "combine", features)))
            shift, scale = np.split(controls, 2, axis=-1)
            scale = .75 * np.tanh(scale)
            x = np.concatenate((fixed, active * np.exp(scale) + shift), axis=-1)
            logdet += scale.sum(axis=(1, 2))
        else:
            raw, value = x[..., :4], x[..., 4:]
            address = raw + np.tanh(linear(state, index, "chart", value))
            target, address_ld = stretch(address, np.tanh(state[f"blocks.{index}.base_gain"]))
            if arm == "isolated" and not bypass:
                left, right = np.split(value, 2, axis=-1)
                qa, ka = np.split(address, 2, axis=-1)
                q = linear(state, index, "query", qa)
                k = linear(state, index, "key", ka)
                near = cutoff(np.sum((q[:, :, None] - k[:, None, :]) ** 2, axis=-1), .0625, 1.)
                energy = np.sum(left**2, axis=-1)[:, :, None] + np.sum(right**2, axis=-1)[:, None, :]
                guard = 1 / np.sqrt(1 + np.maximum(0, energy / 9 - 1)**4)
                fraction = near * isolation(q)[:, :, None] * isolation(k)[:, None, :] * guard
                angle = math.pi / 2 * fraction
                c, s = np.cos(angle) - 1, np.sin(angle)
                value = np.concatenate(((1 + c.sum(axis=2)[:, :, None]) * left + s @ right,
                                        (1 + c.sum(axis=1)[:, :, None]) * right - s.swapaxes(1, 2) @ left), axis=-1)
                route_usage[index] = (np.count_nonzero(fraction > 0), np.count_nonzero(fraction == 1), np.sum(fraction))
            value, volume_ld = stretch(value, .5 * np.tanh(linear(state, index, "volume", address)))
            raw = target - np.tanh(linear(state, index, "chart", value))
            x = np.concatenate((raw, value), axis=-1)
            logdet += (address_ld.sum(axis=(1, 2)) + volume_ld.sum(axis=(1, 2)))
    z = x * np.exp(ls) + state["shift"]
    nll = .5 * (np.sum(z*z, axis=(1, 2)) + n * x.shape[-1] * np.log(2*np.pi)) - logdet
    return nll / (n*x.shape[-1]) + correction, route_usage


def memory_totals(profiler):
    with tempfile.TemporaryDirectory() as work:
        timeline = Path(work) / "cpu.json"
        profiler.export_memory_timeline(str(timeline), device="cpu")
        _, buckets = json.loads(timeline.read_text(encoding="utf-8"))
    live = [sum(row) for row in buckets]
    return {"torch_peak_extra_bytes": max(live)-live[0], "torch_peak_live_bytes": max(live)}


def cpu_memory_and_time(model, x, inverse):
    with torch.inference_mode():
        for _ in range(4):
            model(x, inverse=inverse)
        durations = []
        for _ in range(21):
            start = time.perf_counter_ns()
            model(x, inverse=inverse)
            durations.append((time.perf_counter_ns()-start) / 1e6)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True,
                                    with_stack=True, record_shapes=True) as profiler:
            result = model(x, inverse=inverse)
        storage = memory_totals(profiler)
    assert result[0].isfinite().all()
    return {"median_ms": statistics.median(durations), "p10_ms": float(np.quantile(durations, .1)),
            "p90_ms": float(np.quantile(durations, .9)), "repetitions": len(durations), **storage,
            "rss_after_profiler_bytes": psutil.Process().memory_info().rss}


def differential_checks(model):
    generator = torch.Generator().manual_seed(410193)
    records = {}
    for length in (1, 3):
        x = torch.randn((1, length, 12), dtype=torch.float64, generator=generator)
        y = torch.randn(x.shape, dtype=torch.float64, generator=generator)
        direct, ld = model(x)
        restored, ildx = model(direct, inverse=True)
        inverse, ild = model(y, inverse=True)
        returned, ldy = model(inverse)
        jd = torch.func.jacrev(lambda z: model(z)[0])(x).reshape(x.numel(), x.numel())
        ji = torch.func.jacrev(lambda z: model(z, inverse=True)[0])(y).reshape(y.numel(), y.numel())
        rows = {"independent_x_roundtrip": (restored-x).abs().max(), "independent_y_roundtrip": (returned-y).abs().max(),
                "forward_logdet_full_jacobian": (torch.linalg.slogdet(jd).logabsdet-ld).abs().max(),
                "inverse_logdet_full_jacobian": (torch.linalg.slogdet(ji).logabsdet-ild).abs().max(),
                "x_logdet_cancellation": (ld+ildx).abs().max(), "y_logdet_cancellation": (ild+ldy).abs().max()}
        vals = {k:float(v.detach()) for k,v in rows.items()}
        assert max(vals.values()) < 2e-9
        records[str(length)] = vals
    return records


def training_accessibility():
    record = json.loads(OUTPUT.read_text(encoding="utf-8"))
    assert digest(DIRECTORY / "train_seal.json") == record["training_seal_sha256"]
    train, _, _, meta = load_source("Train_Arabic_Digit.txt", 660)
    assert record["train"]["eligible_sha256"] == meta["eligible_sha256"]
    train = (train - train.mean(axis=(0, 1))) / np.maximum(.01, train.std(axis=(0, 1)))
    diagnostics = {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        initial = SpeechFlow("isolated").state_dict()
        state = {k:v.double().numpy() for k,v in initial.items()}
        _, initial_usage = raw_scores(state, "isolated", train, 0)
        row = {"initial_training_route_usage": initial_usage.tolist()}
        for budget in BUDGETS:
            path = WEIGHTS / f"{budget}_isolated_{seed}.pt"
            assert digest(path) == record["sealed_artifacts_checked"][path.name]
            final = torch.load(path, map_location="cpu", weights_only=True)
            final_state = {k:v.double().numpy() for k,v in final.items()}
            _, final_usage = raw_scores(final_state, "isolated", train, 0)
            route_delta = max(float((v-initial[k]).abs().max()) for k,v in final.items() if ".query." in k or ".key." in k)
            row[budget] = {"training_route_usage": final_usage.tolist(), "query_key_abs_change_from_initialization": route_delta}
            if budget == "updates":
                control_path = WEIGHTS / f"{budget}_bypass_{seed}.pt"
                assert digest(control_path) == record["sealed_artifacts_checked"][control_path.name]
                control = torch.load(control_path, map_location="cpu", weights_only=True)
                row[budget]["all_state_max_difference_retrained_bypass"] = max(float((v-control[k]).abs().max()) for k,v in final.items())
        diagnostics[str(seed)] = row
    record["training_accessibility_sealed_endpoints"] = diagnostics
    OUTPUT.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def backward_memory():
    torch.set_num_threads(1)
    record = json.loads(OUTPUT.read_text(encoding="utf-8"))
    assert digest(DIRECTORY / "train_seal.json") == record["training_seal_sha256"]
    train, _, _, meta = load_source("Train_Arabic_Digit.txt", 660)
    assert meta["eligible_sha256"] == record["train"]["eligible_sha256"]
    sample = torch.from_numpy((train[:32] - train.mean(axis=(0, 1))) / np.maximum(.01, train.std(axis=(0, 1)))).float()
    result = {}
    for arm in ARMS:
        model = SpeechFlow(arm).float()
        source = WEIGHTS / f"updates_{arm}_317.pt"
        assert digest(source) == record["sealed_artifacts_checked"][source.name]
        model.load_state_dict(torch.load(source, map_location="cpu", weights_only=True))
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True,
                                    with_stack=True, record_shapes=True) as profiler:
            latent, determinant = model(sample)
            loss = .5 * latent.square().mean() - determinant.mean() / 96
            loss.backward()
        result[arm] = memory_totals(profiler)
    record["batch32_fp32_loss_and_backward_memory_seed317_fixed_updates"] = result
    OUTPUT.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    torch.set_num_threads(1)
    seal_path = DIRECTORY / "train_seal.json"
    seal = json.loads(seal_path.read_text(encoding="utf-8-sig"))
    weights = {f"{budget}__{arm}__{seed}": WEIGHTS / f"{budget}_{arm}_{seed}.pt"
               for budget in BUDGETS for arm in ARMS for seed in SEEDS}
    calibration = WEIGHTS / "calibration.pt"
    hashes = {path.name: digest(path) for path in [calibration, *weights.values()]}
    expected_hashes = {r["weights_file"]:r["weights_sha256"] for r in seal["fits"]}
    expected_hashes[seal["calibration_file"]] = seal["calibration_sha256"]
    if not seal["all_weights_before_test_parse"] or hashes != expected_hashes:
        raise ValueError("A local weight or calibration digest differs from its training seal")
    for path, sha in seal["config"]["code_sha256"].items():
        assert digest(DIRECTORY.parents[2] / path) == sha
    train, _, _, train_meta = load_source("Train_Arabic_Digit.txt", 660)
    test, digits, eligible_ids, test_meta = load_source("Test_Arabic_Digit.txt", 220)
    assert train_meta["source_sha256"] == seal["training_source"]["sha256"]
    assert train_meta["eligible_sha256"] == seal["training_tensor_sha256"]
    assert test_meta["source_sha256"] == "de40eac66ce18fca8924bad592002ee7ef646fc84d48b065ce21ac9f88946922"
    calibration_values = torch.load(calibration, map_location="cpu", weights_only=True)
    means = train.mean(axis=(0, 1))
    scales = np.maximum(.01, train.std(axis=(0, 1)))
    mean_error = float(np.abs(means - calibration_values["mean"].numpy()).max())
    scale_error = float(np.abs(scales - calibration_values["scale"].numpy()).max())
    assert max(mean_error, scale_error) < 2e-11
    held = (test - means) / scales
    correction = np.log(scales).mean()
    gaussian = (.5*(np.square(held) + np.log(2*np.pi))).mean(axis=(1, 2)) + correction
    scores_path = DIRECTORY / "scores.npz"
    native_scores = np.load(scores_path)
    assert np.array_equal(native_scores["digit"], digits)
    row_indexing = "source" if np.array_equal(native_scores["eligible_row"], eligible_ids) else "eligible"
    if row_indexing == "eligible":
        assert np.array_equal(native_scores["eligible_row"], np.arange(len(held)))
    diagonal_error = float(np.abs(gaussian-native_scores["diagonal"]).max())
    assert diagonal_error < SCORE_ATOL
    result = {"training_seal_sha256": digest(seal_path), "sealed_artifacts_checked": hashes,
              "score_file_sha256": digest(scores_path), "train": train_meta, "test": test_meta,
              "eligible_row_indexing": row_indexing, "train_center_abs_error": mean_error, "train_scale_abs_error": scale_error,
              "standardization_nats_per_coefficient": float(correction), "diagonal_nll": float(gaussian.mean()),
              "diagonal_vs_scores_max_error": diagonal_error, "torch": torch.__version__, "fits": {}}
    profiles = []
    for key, path in weights.items():
        _, arm, _ = key.split("__")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        state = {k:v.double().numpy() for k,v in checkpoint.items()}
        matrices = state["mixers"]
        assert np.max(np.abs(matrices @ matrices.transpose(0, 2, 1) - np.eye(12))) == 0
        model = SpeechFlow(arm).double().eval()
        model.load_state_dict(checkpoint)
        series, occupancy = raw_scores(state, arm, held, correction)
        difference = float(np.abs(series - native_scores[key]).max())
        assert difference < SCORE_ATOL, (key, difference)
        row = {"numpy_nll": float(series.mean()), "score_max_error": difference,
               "per_digit_nll": [float(series[digits == d].mean()) for d in range(10)],
               "parameters_allocated": sum(p.numel() for p in model.parameters()),
               "structurally_connected_parameters": sum(p.numel() for name,p in model.named_parameters()
                                                         if arm != "bypass" or not (".query." in name or ".key." in name)),
               "ambient_analytic_checks": differential_checks(model)}
        if arm == "isolated":
            bypass_scores, _ = raw_scores(state, arm, held, correction, bypass=True)
            bypass_error = float(np.abs(bypass_scores - native_scores[key + "__fixed_bypass"]).max())
            assert bypass_error < SCORE_ATOL
            row.update({"fixed_bypass_score_max_error": bypass_error, "fixed_bypass_nll_minus_full": float((bypass_scores-series).mean()),
                        "route_usage_by_block_active_full_sum": occupancy.tolist()})
        profiles.append((key, model.float()))
        result["fits"][key] = row
    sample = torch.from_numpy(held[:32]).float()
    latent = torch.randn(sample.shape, generator=torch.Generator().manual_seed(418))
    for key, model in profiles:
        result["fits"][key]["inference_cpu_batch32_fp32"] = {"forward": cpu_memory_and_time(model, sample, False),
                                                              "inverse": cpu_memory_and_time(model, latent, True)}
    for budget in BUDGETS:
        for seed in SEEDS:
            first = result["fits"][f"{budget}__isolated__{seed}"]
            control = result["fits"][f"{budget}__coupling__{seed}"]
            first["nll_minus_coupling"] = first["numpy_nll"] - control["numpy_nll"]
            first["per_digit_minus_coupling"] = (np.asarray(first["per_digit_nll"])-control["per_digit_nll"]).tolist()
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    training_accessibility()
    backward_memory()


if __name__ == "__main__":
    main()
