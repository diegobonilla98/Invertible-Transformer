import copy
import hashlib
import json
import math
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from experiments import stage_d_fused_companion_characters as source
from experiments import stage_d_sparse_banded_fit as study
from experiments.stage_d_gram_lift import load_split
from experiments.stage_d_mnist import preprocess
from src.candidates.calibrated_terminal_character import (
    CalibratedCompanionReadout, CalibratedTerminalCharacterTransport, companion_context, compact_relative_radius,
)
from src.evaluators.mixed_plane_recovery import moment_features, plane_error, recover_planes
from src.evaluators.synthetic import gaussian_log_density


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "experiments" / "results" / "natural_companion_plane_probe_v1"
PROTOCOL = ROOT / "research" / "natural_companion_plane_protocol.md"
SEEDS = study.SEEDS
ARMS = ("canonical", "random", "spectral", "donor_permuted_frame", "spectral_local", "learned")
CALIBRATION = 8192
OPTIMIZATION = 8192
STEPS = 320
BATCH_SIZE = 64
DATA_SEED = 41719
NOISE_SEED = 41729
DEVELOPMENT_NOISE = 41737
DEVICE = "cuda"
DIMENSION = study.DIMENSION


class Fixture(NamedTuple):
    values: torch.Tensor
    gate: torch.Tensor
    signature: torch.Tensor
    metric: torch.Tensor
    baseline: torch.Tensor

    def select(self, index):
        return Fixture(*(part[index] for part in self))


def load_anchor(seed):
    path = source.OUTPUT / f"wall_time_anchor_full_{seed}.pt"
    weight = torch.load(path, map_location="cpu", weights_only=True)
    model = source.build("anchor_full", "fused").to(DEVICE).eval()
    model.load_state_dict(weight["model"])
    return model, weight["logit_mean"].to(DEVICE), weight["logit_std"].to(DEVICE), hashlib.sha256(path.read_bytes()).hexdigest()


@torch.no_grad()
def extract(model, images, mean, scale, noise_seed):
    generator = torch.Generator(device=DEVICE).manual_seed(noise_seed)
    last = model.layers[-1]
    mixer = last.mixer
    anchor = mixer.fibre.fibre
    tail_precision = (0.7 * model.tail_scale.tanh()).exp().unflatten(-1, (anchor.bands, anchor.band_width))
    records = []
    for batch in images.split(192):
        state, preprocessing = preprocess(batch, generator, mean, scale)
        accumulated = state.new_zeros(len(batch))
        for layer in model.layers[:-1]:
            state, logdet = layer(state)
            accumulated = accumulated + logdet
        prepared, feature_logdet = last.features(state)
        _, pairs = anchor._layout(mixer._chart(prepared))
        _, frame, coordinates, gate, signature = anchor._chart(pairs)
        tables = anchor._tables(signature)
        change, _ = anchor.spline_builder(coordinates, tables, gate[..., None, None], 1, anchor.max_deviation, 1)
        state, mixer_logdet = mixer(prepared)
        final, tail_logdet = model._tail(state, 1)
        logdet = accumulated + feature_logdet + mixer_logdet + tail_logdet
        baseline = 8 - (gaussian_log_density(final) + logdet + preprocessing).double() / (DIMENSION * math.log(2))
        metric = frame.mT @ (tail_precision[None, :, None, :, None] * frame) * anchor.companion[0]**2
        records.append(Fixture(coordinates[..., 1:] + change[..., 1:, 0], gate, signature, metric, baseline))
    return Fixture(*(torch.cat(part) for part in zip(*records, strict=True)))


def center_per_position(values):
    return values - values.mean(axis=0, keepdims=True)


def one_cross_matrix(values, donor, weights):
    raw = moment_features(values.reshape(-1, 4), "spherical").reshape(*values.shape[:2], -1)
    moments = center_per_position(raw * weights[..., None])
    donors = center_per_position(donor)
    return np.einsum("ipd,ipm->dm", donors, moments, optimize=True) / math.prod(weights.shape)


def recover_cross(cross):
    left, strength, right = np.linalg.svd(cross, full_matrices=False)
    frame, eigenvalues, _ = recover_planes(right[0] * strength[0])
    return frame, left[0], right[0], strength, eigenvalues


@torch.no_grad()
def calibrate(training, development, seed):
    _, radial = compact_relative_radius(training.values)
    _, hold_radial = compact_relative_radius(development.values)
    training_donor = companion_context(training.signature, False)[..., 5:9]
    hold_donor = companion_context(development.signature, False)[..., 5:9]
    random = np.random.default_rng(seed + 9189)
    labels = random.permutation(len(training.values))
    frames, controls, audits = [], [], []
    ranges = (slice(0, CALIBRATION // 2), slice(CALIBRATION // 2, CALIBRATION), slice(None))
    for band in range(training.values.shape[1]):
        v = training.values[:, band].double().cpu().numpy()
        r = (training.gate * radial)[:, band].double().cpu().numpy()
        d = training_donor[:, band].double().cpu().numpy()
        first, second, entire = [one_cross_matrix(v[index], d[index], r[index]) for index in ranges]
        shuffled = one_cross_matrix(v, d[labels], r)
        fresh = one_cross_matrix(development.values[:, band].double().cpu().numpy(),
                                 hold_donor[:, band].double().cpu().numpy(),
                                 (development.gate * hold_radial)[:, band].double().cpu().numpy())
        q, direction, mode, strength, spectrum = recover_cross(entire)
        frames.append(q)
        controls.append(recover_cross(shuffled)[0])
        audits.append({"band": band, "split_to_split_degrees": plane_error(recover_cross(first)[0], recover_cross(second)[0]),
                       "selected_strength": float(strength[0]), "training_shuffled_strength": float(np.linalg.norm(shuffled, ord=2)),
                       "development_projected_strength": float(direction @ fresh @ mode),
                       "recovered_eigenvalues": spectrum.tolist()})
    return np.stack(frames), np.stack(controls), audits


def mean_gain(values, metric, displacement, logdet):
    energy = ((values + 0.5 * displacement).unsqueeze(-2) @ metric).squeeze(-2)
    return (logdet - (energy * displacement).sum(dim=-1)).sum(dim=(-1, -2))


def gains(readout, data, permutations=False):
    if permutations:
        descriptor = companion_context(data.signature, False)
        shuffled = descriptor.roll(17, dims=0)
        matched_shape = torch.cat((descriptor[..., :5], shuffled[..., 5:]), dim=-1)
        parameters = matched_shape @ readout.weights
        movement, logdet = readout.apply_parameters(data.values, data.gate, parameters, 1)
    else:
        movement, logdet = readout(data.values, data.gate, data.signature)
    return mean_gain(data.values, data.metric, movement, logdet)


def full_map_check(model, readout, images, mean, scale):
    altered = copy.deepcopy(model)
    terminal = altered.layers[-1].mixer.fibre
    terminal.fibre = CalibratedTerminalCharacterTransport(terminal.fibre, copy.deepcopy(readout)).to(DEVICE).eval()
    with torch.no_grad():
        generator = torch.Generator(device=DEVICE).manual_seed(DEVELOPMENT_NOISE)
        state, _ = preprocess(images, generator, mean, scale)
        previous, previous_logdet = model(state)
        outcome, outcome_logdet = altered(state)
        observed_gain = (gaussian_log_density(outcome) + outcome_logdet) - (gaussian_log_density(previous) + previous_logdet)
        restored, backward = altered.inverse(outcome)
        random = torch.randn(state.shape, device=DEVICE, generator=generator)
        preimage, inverse_logdet = altered.inverse(random)
        reconstructed, closure = altered(preimage)
        fixture = extract(model, images, mean, scale, DEVELOPMENT_NOISE)
        log_difference = ((observed_gain - gains(readout, fixture)).abs() / DIMENSION).max()
        record = {"max_per_dimension_gain_difference": float(log_difference),
                  "forward_inverse_relative": float((restored - state).norm() / state.norm()),
                  "inverse_forward_relative": float((reconstructed - random).norm() / random.norm()),
                  "forward_logdet_closure_max": float((outcome_logdet + backward).abs().max()),
                  "inverse_logdet_closure_max": float((inverse_logdet + closure).abs().max())}
        assert log_difference < 6e-6 and max(record["forward_inverse_relative"], record["inverse_forward_relative"]) < 1e-5
    return record


def choose_frame(arm, spectral, shuffled, seed):
    if arm in ("spectral", "spectral_local"):
        return spectral
    if arm == "donor_permuted_frame":
        return shuffled
    if arm == "random":
        random = np.random.default_rng(seed + 5323)
        return np.stack([np.linalg.qr(random.normal(size=(4, 4)))[0] for _ in spectral])
    return np.tile(np.eye(4), (len(spectral), 1, 1))


def fit_arm(arm, seed, training, development, frame):
    frame = torch.as_tensor(frame, dtype=training.values.dtype, device=DEVICE)
    reader = CalibratedCompanionReadout(frame, local_only=arm == "spectral_local", adaptive=arm == "learned")
    optimizer = torch.optim.AdamW(reader.parameters(), lr=0.012, weight_decay=0.0005)
    batches = torch.Generator(device=DEVICE).manual_seed(seed + 3317)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(STEPS):
        batch = torch.randint(len(training.values), (BATCH_SIZE,), device=DEVICE, generator=batches)
        optimizer.zero_grad(set_to_none=True)
        loss = -gains(reader, training.select(batch)).mean() / DIMENSION
        loss.backward()
        optimizer.step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    with torch.no_grad():
        development_gain = torch.cat([gains(reader, development.select(section)) for section in
                                      torch.arange(len(development.values), device=DEVICE).split(192)])
        redirected = None
        if arm != "spectral_local":
            redirected = torch.cat([gains(reader, development.select(section), True) for section in
                                    torch.arange(len(development.values), device=DEVICE).split(192)])
        train_gain = torch.cat([gains(reader, training.select(section)) for section in
                                torch.arange(len(training.values), device=DEVICE).split(192)])
        normalization = DIMENSION * math.log(2)
        bpd_gain = development_gain.double() / normalization
        result = {"seed": seed, "arm": arm, "optimizer_seconds": elapsed, "updates": STEPS,
                  "parameters": sum(p.numel() for p in reader.parameters()), "development_bpd_gain": float(bpd_gain.mean()),
                  "training_bpd_gain": float(train_gain.double().mean() / normalization),
                  "development_per_image_gain_bpd": bpd_gain.cpu().tolist(),
                  "development_per_image_bpd": (development.baseline - bpd_gain).cpu().tolist(),
                  "redirected_donor_bpd_gain": None if redirected is None else float(redirected.double().mean() / normalization),
                  "calibrated_frame": reader.frame(development.values).cpu().tolist()}
    return reader, result


def main():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    training, development, digest = load_split(DEVICE)
    order = torch.randperm(len(training), generator=torch.Generator().manual_seed(DATA_SEED))
    training = training[order[:CALIBRATION + OPTIMIZATION].to(DEVICE)]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    config = {"protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(), "split_sha256": digest,
              "seeds": SEEDS, "arms": ARMS, "calibration": CALIBRATION, "optimization": OPTIMIZATION,
              "data_seed": DATA_SEED, "training_noise_seed": NOISE_SEED, "development_noise_seed": DEVELOPMENT_NOISE,
              "steps": STEPS, "batch": BATCH_SIZE, "gpu": torch.cuda.get_device_name()}
    config = json.loads(json.dumps(config))
    config_path = OUTPUT / "config.json"
    if config_path.exists():
        if json.loads(config_path.read_bytes()) != config:
            raise ValueError("the existing terminal study uses a different registered design")
    else:
        study.write(config_path, config)
    for seed in SEEDS:
        destination = OUTPUT / f"seed_{seed}.json"
        if destination.exists():
            saved = json.loads(destination.read_bytes())
            checkpoint = source.OUTPUT / f"wall_time_anchor_full_{seed}.pt"
            if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != saved["scalar_checkpoint_sha256"]:
                raise ValueError(f"source checkpoint changed at {checkpoint}")
            continue
        model, mean, scale, checksum = load_anchor(seed)
        fit_data = extract(model, training, mean, scale, NOISE_SEED)
        held = extract(model, development, mean, scale, DEVELOPMENT_NOISE)
        spectral, shuffled, audit = calibrate(fit_data.select(slice(0, CALIBRATION)), held, seed)
        rows = []
        for arm in ARMS:
            frame = choose_frame(arm, spectral, shuffled, seed)
            reader, row = fit_arm(arm, seed, fit_data.select(slice(CALIBRATION, None)), held, frame)
            row["full_map"] = full_map_check(model, reader, development[:32], mean, scale)
            torch.save({"weights": reader.state_dict()}, OUTPUT / f"{seed}_{arm}.pt")
            rows.append(row)
            print(seed, arm, f"{row['development_bpd_gain']:.6f}", flush=True)
        study.write(destination, {"seed": seed, "scalar_checkpoint_sha256": checksum,
                                  "development_anchor_bpd": float(held.baseline.mean()), "calibration": audit, "rows": rows})
    chunks = [json.loads((OUTPUT / f"seed_{seed}.json").read_bytes()) for seed in SEEDS]
    scores = {arm: [next(row["development_bpd_gain"] for row in group["rows"] if row["arm"] == arm)
                    for group in chunks] for arm in ARMS}
    study.write(OUTPUT / "summary.json", {arm: {"seed_gains": score, "mean_gain": float(np.mean(score))}
                                        for arm, score in scores.items()})


if __name__ == "__main__":
    main()
