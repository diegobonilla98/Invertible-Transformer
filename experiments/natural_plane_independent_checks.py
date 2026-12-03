import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from experiments.stage_d_anchor_capacity_fit import OUTPUT as ANCHORS, build
from experiments.stage_d_gram_lift import load_split
from experiments.stage_d_mnist import preprocess
from src.evaluators.mixed_plane_recovery import QUARTIC_MULTIPLICITY, exact_quartic, moment_features, plane_error, recover_planes


OUTPUT = Path(__file__).parent / "results" / "natural_plane_independent_checks.json"
INDEX_SEED = 169421
NOISE_SEED = 169447
PANEL_COUNT = 1024
CHECKPOINT_SEEDS = (8123, 8147, 8161)
LEVELS = (0, 3)
BATCH = 96
PERMUTATIONS = 63
CONTEXTS = ("anchor_log_radius", "anchor_direction_first")
MODES = ("spherical", "spherical_lower_adjusted", "spherical_receiver_interior")
COEFFICIENT_SCALE = np.sqrt(QUARTIC_MULTIPLICITY)


def random_frame(rng):
    basis, upper = np.linalg.qr(rng.normal(size=(4, 4)))
    return basis * np.sign(np.diag(upper))


@torch.no_grad()
def checkpoint_panels(seed, images):
    checkpoint = ANCHORS / f"wall_time_anchor_full_{seed}.pt"
    sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = build("anchor_full", "native").double().eval()
    model.load_state_dict(payload["model"])
    generator = torch.Generator(device="cpu").manual_seed(NOISE_SEED)
    data = preprocess(images, generator, payload["logit_mean"], payload["logit_std"])[0].double()
    gathered = {level: [] for level in LEVELS}
    with sdpa_kernel(SDPBackend.MATH):
        for batch in data.split(BATCH):
            state = batch
            for level, block in enumerate(model.layers):
                conditioned, _ = block.features(state)
                if level in LEVELS:
                    mixer = block.mixer
                    lattice = mixer._chart(conditioned) * mixer.fibre.factor
                    chart = mixer.fibre.fibre
                    _, packed = chart._layout(lattice)
                    _, _, coordinates, gate, signature = chart._chart(packed)
                    descriptor = torch.stack((coordinates[..., 0].tanh(), signature[..., 0]), dim=-1)
                    state_with_context = torch.cat((coordinates[..., 1:], descriptor, gate[..., None]), dim=-1)
                    gathered[level].append(state_with_context.numpy())
                if level != LEVELS[-1]:
                    state, _ = block.mixer(conditioned)
    return sha, {level: np.concatenate(rows) for level, rows in gathered.items()}


def whitening(coordinates):
    rows = coordinates.reshape(-1, 4)
    center = rows.mean(axis=0)
    covariance = np.cov(rows, rowvar=False)
    eig, basis = np.linalg.eigh(covariance)
    inverse = (basis * eig**-0.5) @ basis.T
    return center, inverse, float(eig[-1] / eig[0])


def center_within_groups(values, mask):
    denominator = mask.sum(axis=0, keepdims=True)[..., None].clip(min=1)
    weighted = values * mask[..., None]
    return (values - weighted.sum(axis=0, keepdims=True) / denominator) * mask[..., None]


def features(values):
    flattened = values.reshape(-1, 4)
    fourth = moment_features(flattened, "spherical").reshape(values.shape[:-1] + (35,)) / COEFFICIENT_SCALE
    lengths = np.linalg.norm(values, axis=-1, keepdims=True)
    unit = np.divide(values, lengths, out=np.zeros_like(values), where=lengths != 0)
    first, second = np.triu_indices(4)
    lower = np.concatenate((unit, unit[..., first] * unit[..., second]), axis=-1)
    return fourth, lower


def panel_moments(context, fourth, lower, mask, adjusted):
    centered = [center_within_groups(part, eligible) for part, eligible in zip(fourth, mask, strict=True)]
    if adjusted:
        low = [center_within_groups(part, eligible) for part, eligible in zip(lower, mask, strict=True)]
        fit = low[0].reshape(-1, low[0].shape[-1])
        coeff = np.linalg.lstsq(fit, centered[0].reshape(-1, 35), rcond=1e-10)[0]
        centered = [h4 - lo @ coeff for h4, lo in zip(centered, low, strict=True)]
    estimates = [np.einsum("ipd,ipf->df", ctx, moment) / eligible.sum()
                 for ctx, moment, eligible in zip(context, centered, mask, strict=True)]
    return np.stack(estimates), centered


def cosine(first, second):
    return float((first @ second) / (np.linalg.norm(first) * np.linalg.norm(second)))


def best_harmonic(frame, target):
    selected, energy, family = None, -1, None
    for parity in (1, -1):
        signed = frame.copy()
        signed[:, -1] *= parity
        components = np.column_stack((exact_quartic(signed, 1), exact_quartic(signed, 1j))) / COEFFICIENT_SCALE[:, None]
        span = np.linalg.qr(components)[0]
        represented = np.linalg.norm(span.T @ target)**2
        if represented > energy:
            selected, energy, family = span, represented, parity
    return selected, family, float(energy / (target @ target))


def permutation_score(context, centered, direction, mask, permuted):
    values = np.einsum("ipf,f->ip", centered, direction)
    products = context * values
    observed = products.sum() / mask.sum()
    alternative = np.array([(context[order] * values).sum() / mask.sum() for order in permuted])
    probability = (1 + np.count_nonzero(np.abs(alternative) >= abs(observed))) / (len(alternative) + 1)
    return {"observed": float(observed), "permutation_max_abs": float(np.abs(alternative).max()),
            "permutation_se": float(alternative.std(ddof=1)), "two_sided_rank_p": float(probability)}


def summarize_moment(moments, centered, context, masks, random, permutations):
    fit, held_a, held_b = moments
    frames, spectra = zip(*(recover_planes(row * COEFFICIENT_SCALE)[:2] for row in moments), strict=True)
    frame = frames[0]
    adaptive, parity, fitted_fraction = best_harmonic(frame, fit)
    reference, reference_parity, _ = best_harmonic(np.eye(4), fit)
    shuffled, shuffled_parity, _ = best_harmonic(random, fit)
    total = held_a @ held_b
    measures = {}
    for label, wall, sign in (("spectral", adaptive, parity), ("fixed_coordinate", reference, reference_parity),
                              ("random_fixed", shuffled, shuffled_parity)):
        energy = (wall.T @ held_a) @ (wall.T @ held_b)
        measures[label] = {"training_parity": sign, "held_cross_energy": float(energy),
                           "fraction_of_held_cross_energy": float(energy / total) if total > 0 else None}
    ideal_spectrum = np.array([-1., 0, 0, 0, 0, 1., 1., 1., 1., 1.])
    spectrum_scale = (spectra[0] @ ideal_spectrum) / (ideal_spectrum @ ideal_spectrum)
    direction = fit / np.linalg.norm(fit)
    projection = adaptive @ (adaptive.T @ fit)
    shape = projection / np.linalg.norm(projection)
    checks = {}
    for name, requested in (("full_quartic", direction), ("spectral_character", shape)):
        checks[name] = [permutation_score(context[k], centered[k], requested, masks[k], permutations[k - 1])
                        for k in (1, 2)]
    return {"plane_fit_to_held_a_degrees": plane_error(frame, frames[1]),
            "plane_fit_to_held_b_degrees": plane_error(frame, frames[2]),
            "plane_held_to_held_degrees": plane_error(frames[1], frames[2]),
            "full_quartic_fit_held_cosines": [cosine(fit, held_a), cosine(fit, held_b)],
            "full_quartic_held_cross_energy": float(total), "full_quartic_held_cosine": cosine(held_a, held_b),
            "train_spectral_fit_fraction": fitted_fraction,
            "eigenvalue_pattern_relative_error": float(np.linalg.norm(spectra[0] - spectrum_scale * ideal_spectrum) /
                                                       np.linalg.norm(spectra[0])),
            "held_character_projection": measures, "held_permutation": checks}


def audit_band(values, band, rng, blind):
    raw = values[:, band, :, :4]
    context = np.split(values[:, band, :, 4:6], 3)
    gate = values[:, band, :, 6]
    mean, inv, condition = whitening(raw[:PANEL_COUNT])
    whitened = (raw - mean) @ inv
    fourth, lower = tuple(np.split(part, 3) for part in features(whitened))
    mask_full = np.linalg.norm(raw, axis=-1) != 0
    masks = {"spherical": np.split(mask_full, 3), "spherical_lower_adjusted": np.split(mask_full, 3),
             "spherical_receiver_interior": np.split(mask_full & (np.linalg.norm(raw, axis=-1) < 1), 3)}
    random = random_frame(rng)
    perms = [[rng.permutation(PANEL_COUNT) for _ in range(PERMUTATIONS)] for _ in range(2)]
    rows = []
    for mode in MODES:
        mask = masks[mode]
        estimates, centered = panel_moments(context, fourth, lower, mask, mode == "spherical_lower_adjusted")
        for context_index, name in enumerate(CONTEXTS):
            report = summarize_moment(estimates[:, context_index], centered, [part[..., context_index] for part in context],
                                      mask, random, perms)
            rows.append({"mode": mode, "context": name, "retained_observations_per_panel": [int(m.sum()) for m in mask],
                         **report})
    result = {"band": band, "covariance_condition": condition, "gate_positive_fraction": float(np.mean(gate > 0)),
              "receiver_interior_fraction": float(np.mean(masks["spherical_receiver_interior"])), "rows": rows}
    if blind:
        rotation = random_frame(rng)
        rotated_fourth, rotated_lower = tuple(np.split(part, 3) for part in features(whitened @ rotation))
        rotated, _ = panel_moments(context, rotated_fourth, rotated_lower, masks["spherical"], False)
        base, _ = panel_moments(context, fourth, lower, masks["spherical"], False)
        expected = recover_planes(base[0, 0] * COEFFICIENT_SCALE)[0]
        recovered = rotation @ recover_planes(rotated[0, 0] * COEFFICIENT_SCALE)[0]
        error = plane_error(recovered, expected)
        assert error < 1e-8
        result["blind_rotation_recovered_subspace_error_degrees"] = error
    return result


def run():
    torch.set_num_threads(2)
    training, _, split_sha = load_split("cpu")
    settings = json.loads((ANCHORS / "config.json").read_text(encoding="utf-8"))
    assert split_sha == settings["split_sha256"]
    generator = torch.Generator(device="cpu").manual_seed(INDEX_SEED)
    selected = torch.randperm(len(training), generator=generator)[:3 * PANEL_COUNT]
    images = training[selected]
    records = []
    for seed in CHECKPOINT_SEEDS:
        sha, data = checkpoint_panels(seed, images)
        for level, values in data.items():
            rng = np.random.default_rng(seed + level)
            bands = [audit_band(values, band, rng, level == LEVELS[0] and band == 0) for band in range(values.shape[1])]
            records.append({"checkpoint_seed": seed, "checkpoint_sha256": sha, "layer": level, "bands": bands})
            print(f"Finished natural plane audit for checkpoint {seed}, layer {level}", flush=True)
    result = {"device": "cpu", "split_sha256": split_sha, "panel_count": PANEL_COUNT, "index_seed": INDEX_SEED,
              "dequant_noise_seed": NOISE_SEED, "selected_indices": selected.tolist(), "permutations": PERMUTATIONS,
              "scope": "three disjoint calibration blocks within backbone training split", "records": records}
    if OUTPUT.exists():
        if json.loads(OUTPUT.read_text(encoding="utf-8")) != result:
            raise AssertionError(f"natural plane replay disagrees with {OUTPUT}")
    else:
        OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    run()
