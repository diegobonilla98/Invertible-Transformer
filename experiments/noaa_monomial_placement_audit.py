import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from experiments import noaa_ndbc_data as data
from experiments import noaa_monomial_placement as placement
from experiments import stage_e_monomial_noaa as historical
from experiments import stage_e_noaa_wind as wind
from experiments.stage_e_jena_odds_transformer import FrozenOddsFlow
from experiments.stage_e_jena_temporal import ScoreDirection
from src.candidates.monomial_fibre import MonomialFibreTransport


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = placement.OUTPUT / "independent_placement_audit.json"
BATCH = 41
CLOSURE_WINDOWS = 24
INTERVENTION_WINDOWS = 24
SAMPLE_SEED = 994437
LOSS_ATOL_FP32 = 8e-6
LOSS_ATOL_FP64 = 3e-12


def _imax(value):
    return float(value.abs().amax()) if value.numel() else 0.0


def _file_sha256(path, canonical_lf=False):
    raw = Path(path).read_bytes()
    return hashlib.sha256(raw.replace(b"\r\n", b"\n") if canonical_lf else raw).hexdigest()


def _window_sha256(values):
    return hashlib.sha256(np.ascontiguousarray(values.cpu().numpy(), dtype="<f4").tobytes()).hexdigest()


def _tensor_state_sha256(module):
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        array = np.ascontiguousarray(value.detach().cpu().double().numpy(), dtype="<f8")
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(json.dumps(tuple(value.shape)).encode("ascii") + b"\0")
        digest.update(array.tobytes())
    return digest.hexdigest()


def _jitter(raw, seed, half_width):
    rng = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.rand(raw.shape, dtype=torch.float64, generator=rng)
    return (raw.double() + (noise * (2 * half_width) - half_width)).float().double()


def _mixture_logdensity(latent, mixture):
    weights = mixture["log_weights"].double()
    variances = mixture["variances"].double()
    dimension = latent.shape[-2] * latent.shape[-1]
    energy = latent.square().sum(dim=(-2, -1))
    center_terms = dimension * (math.log(2 * math.pi) + variances.log())
    return torch.logsumexp(weights - 0.5 * (center_terms + energy[..., None] / variances), dim=-1)


def _mixture_sample(shape, mixture):
    rng = torch.Generator(device="cpu").manual_seed(SAMPLE_SEED)
    component = torch.multinomial(mixture["log_weights"].double().exp(), shape[0], replacement=True, generator=rng)
    base = torch.randn(shape, dtype=torch.float64, generator=rng)
    return base * mixture["variances"].double()[component].sqrt()[:, None, None]


def _placement(module, state, inverse, scale):
    operator = module.inverse if inverse else module
    transformed, determinant = operator(state / scale)
    return transformed * scale, determinant


class PhysicalReplay(nn.Module):
    def __init__(self, chart, prefix, downstream, attachment, location, scale=1.0, score_attachment_inverse=True):
        super().__init__()
        if location not in ("raw", "residual", "none") or not math.isfinite(scale) or scale <= 0:
            raise ValueError("the audited placement must be raw, residual, or none, with a positive finite scale")
        if (location == "none") != (attachment is None):
            raise ValueError("the none placement must have no attachment")
        self.chart = chart
        self.prefix = prefix
        self.downstream = downstream
        self.attachment = attachment
        self.location = location
        self.scale = scale
        self.score_attachment_inverse = score_attachment_inverse

    def inverse(self, observed):
        determinant = observed.new_zeros(observed.shape[:-2])
        if self.location == "raw":
            observed, determinant = _placement(self.attachment, observed, self.score_attachment_inverse, self.scale)
        whitened, chart_ld = self.chart.forward(observed)
        if self.location != "residual":
            latent, fixed_ld = FrozenOddsFlow(self.prefix, self.downstream).inverse(whitened)
            return latent, fixed_ld + chart_ld + determinant
        calibrated, prefix_ld = self.prefix(whitened)
        moved, placement_ld = _placement(self.attachment, calibrated, self.score_attachment_inverse, self.scale)
        latent, downstream_ld = self.downstream.inverse(moved)
        return latent, chart_ld + prefix_ld + placement_ld + downstream_ld

    def forward(self, latent):
        if self.location == "residual":
            moved, first = self.downstream(latent)
            calibrated, second = _placement(self.attachment, moved, not self.score_attachment_inverse, self.scale)
            whitened, third = self.prefix.inverse(calibrated)
            determinant = first + second + third
        else:
            whitened, determinant = FrozenOddsFlow(self.prefix, self.downstream)(latent)
        observed, chart_ld = self.chart.inverse(whitened)
        determinant = determinant + chart_ld
        if self.location == "raw":
            observed, placement_ld = _placement(self.attachment, observed, not self.score_attachment_inverse, self.scale)
            determinant = determinant + placement_ld
        return observed, determinant

    def intervention_input(self, observed):
        if self.location == "residual":
            observed = self.prefix(self.chart.forward(observed)[0])[0]
        return observed / self.scale


def _model_losses(model, raw, mixture):
    scoring = ScoreDirection(model)
    dimension = raw.shape[-2] * raw.shape[-1]
    losses = []
    for batch in raw.split(BATCH):
        latent, logdet = scoring(batch)
        losses.append(-(_mixture_logdensity(latent, mixture) + logdet) / dimension)
    return torch.cat(losses).numpy()


def _both_directions(replay, production, sample, mixture):
    latent_draw = _mixture_sample(sample.shape, mixture)
    candidates = {}
    for name, scoring, generation in (("reference", ScoreDirection(replay), replay),
                                       ("production", production, production.inverse)):
        state, likelihood_ld = scoring(sample)
        restored, restored_ld = generation(state)
        decoded, decode_ld = generation(latent_draw)
        restored_draw, restored_draw_ld = scoring(decoded)
        candidates[name] = (
            (state, likelihood_ld, decoded, decode_ld),
            {"physical_roundtrip_m_s": _imax(restored - sample),
             "physical_logdet_roundtrip": _imax(likelihood_ld + restored_ld),
             "latent_roundtrip": _imax(restored_draw - latent_draw),
             "latent_logdet_roundtrip": _imax(decode_ld + restored_draw_ld)},
        )
    expected, reference_closure = candidates["reference"]
    actual, production_closure = candidates["production"]
    parity = dict(zip(("score_state", "score_logdet", "sample_state_m_s", "sample_logdet"),
                      [_imax(first - second) for first, second in zip(expected, actual, strict=True)], strict=True))
    if max(*parity.values(), *reference_closure.values(), *production_closure.values()) >= 5e-8:
        raise FloatingPointError((parity, reference_closure, production_closure))
    return {"parity": parity, "reference_closure": reference_closure, "production_closure": production_closure}


def _maximums(delta, selected):
    values = delta[selected]
    if not values.numel():
        return {"count": 0, "mean": None, "max": None}
    return {"count": values.numel(), "mean": float(values.mean()), "max": float(values.max())}


def _first_monomial(attachment, scoring_inverse):
    if isinstance(attachment, MonomialFibreTransport):
        return attachment, []
    layers = getattr(attachment, "layers", None)
    if layers is None:
        return None, []
    traversal = list(reversed(layers)) if scoring_inverse else list(layers)
    if not traversal:
        return None, []
    initial = traversal[0]
    if isinstance(initial, MonomialFibreTransport):
        return initial, []
    preceding = [initial.features] if not scoring_inverse and hasattr(initial, "features") else []
    return getattr(initial, "mixer", None), preceding


def _affine_intervention(layer, state):
    if layer.shift != 0:
        raise ValueError("the independently audited affine intervention uses the first, unshifted layer")
    pairs = state.unflatten(-2, (state.shape[-2] // 2, 2))
    signature = MonomialFibreTransport()._guard(*pairs.unbind(-2))[-1]
    donor = signature.square().sum(dim=-1).argmax(dim=-1)
    row = torch.arange(len(donor))
    changed = pairs.clone()
    changed[row, donor] *= -1
    axis = torch.arange(pairs.shape[-3])
    distance = (axis[None, :] - donor[:, None]).abs()

    def apply(inputs):
        state = inputs.flatten(-3, -2)
        produced, total_ld = layer(state)
        fixed = state[..., :layer.coupling.split]
        parameters = layer.coupling.output(layer.coupling._conditioning(fixed))
        ld = 0.75 * parameters[..., 1].tanh()
        ld = ld + layer.logscale.tanh().sum(dim=-1).repeat(pairs.shape[-3])
        pair_ld = ld.unflatten(-1, (pairs.shape[-3], 2)).sum(-1)
        if _imax(total_ld - pair_ld.sum(-1)) > 1e-12:
            raise FloatingPointError("the affine control's per-pair log determinant disagrees with its total")
        return produced.unflatten(-2, (pairs.shape[-3], 2)), pair_ld

    original, original_ld = apply(pairs)
    modified, modified_ld = apply(changed)
    state_delta = (original - modified).abs().amax(dim=(-2, -1))
    ld_delta = (original_ld - modified_ld).abs()
    metrics = {}
    for label, selection in (("all_remote", distance > 0), ("adjacent", distance == 1),
                             ("far", distance >= pairs.shape[-3] // 4)):
        metrics[label] = {"endpoint_change": _maximums(state_delta, selection), "pair_logdet_change": _maximums(ld_delta, selection)}
    return {"architecture": "physical affine control", "selected_pair_ids": donor.tolist(), "remote": metrics,
            "own_state_change_after_undoing_sign": _imax(original[row, donor] + modified[row, donor]),
            "own_logdet_change": _imax(ld_delta[row, donor])}


def _intervention(replay, observed):
    if replay.attachment is None:
        return None
    layer, preceding = _first_monomial(replay.attachment, replay.score_attachment_inverse)
    if not isinstance(layer, MonomialFibreTransport):
        initial = replay.attachment.layers[0]
        return _affine_intervention(initial, replay.intervention_input(observed))
    directions = -1 if replay.score_attachment_inverse else 1
    state = replay.intervention_input(observed)
    for transform in preceding:
        state, _ = transform(state)
    state = state.roll(-layer.shift, dims=-2) if layer.shift else state
    count = state.shape[-2] // 2
    paired = state[..., :2 * count, :].unflatten(-2, (count, 2))
    left, right = paired.unbind(-2)
    z, w = (right, left) if layer.reverse_roles else (left, right)
    _, energy, product_gate, gate, signature = layer._guard(z, w)
    _, radial_lower, radial_upper, _ = layer.energy_bounds
    radial_active = (energy > radial_lower) & (energy < radial_upper) & (product_gate > 0) & (layer.mode != "angle")
    angular_active = (gate > 0) & (layer.mode != "radial")
    activity = radial_active | angular_active
    rows = torch.arange(len(z))
    pair_ids = torch.arange(count)
    donor = signature.square().sum(dim=-1).argmax(dim=-1)
    source = rows, donor
    flipped_z, flipped_w = z.clone(), w.clone()
    flipped_z[source] *= -1
    flipped_w[source] *= -1
    _, flip_energy, flip_product, flip_gate, flip_signature = layer._guard(flipped_z, flipped_w)
    guard_parity = max(_imax(energy - flip_energy), _imax(product_gate - flip_product), _imax(gate - flip_gate))
    routing_parity = _imax(signature.square().sum(dim=-1) - flip_signature.square().sum(dim=-1))
    donor_signature_parity = _imax(signature[source] + flip_signature[source])
    if max(guard_parity, routing_parity, donor_signature_parity) > 1e-14:
        raise FloatingPointError((guard_parity, routing_parity, donor_signature_parity))
    output_z, output_w, logdet = layer._apply_pair(z, w, directions)
    flipped_yz, flipped_yw, flipped_ld = layer._apply_pair(flipped_z, flipped_w, directions)
    original_parameters = layer._parameters_at(signature)
    flipped_parameters = layer._parameters_at(flip_signature)
    parameter_delta = (original_parameters - flipped_parameters).abs().amax(dim=-1)
    state_delta = torch.maximum((output_z - flipped_yz).abs().amax(dim=-1), (output_w - flipped_yw).abs().amax(dim=-1))
    ld_delta = (logdet - flipped_ld).abs()
    own_state = torch.maximum((output_z[source] + flipped_yz[source]).abs().amax(dim=-1),
                              (output_w[source] + flipped_yw[source]).abs().amax(dim=-1))
    distance = (pair_ids[None, :] - donor[:, None]).abs()
    selection = {
        "all_remote": distance > 0,
        "active_remote": (distance > 0) & activity,
        "active_adjacent": (distance == 1) & activity,
        "active_far": (distance >= max(2, count // 4)) & activity,
    }
    if layer.value_kind in ("axis", "local"):
        remote = selection["all_remote"]
        if max(_imax(parameter_delta[remote]), _imax(state_delta[remote]), _imax(ld_delta[remote])) > 2e-12:
            raise FloatingPointError("an even or local-only control responded to a remote reversal")
    report = {
        "mode": layer.mode, "remote_value": layer.value_kind, "selected_pair_ids": donor.tolist(),
        "donors_with_nonzero_signature": int(torch.count_nonzero(signature[source].square().sum(dim=-1))),
        "donor_signature_negation_error": donor_signature_parity,
        "routing_energy_invariance": routing_parity,
        "guard_invariance": guard_parity,
        "own_signed_parameter_change": _maximums(parameter_delta[source], activity[source]),
        "own_state_change_after_undoing_sign": _maximums(own_state, activity[source]),
        "own_logdet_change": _maximums(ld_delta[source], activity[source]),
    }
    if layer.mode != "angle":
        width = 4 if layer.mode == "joint" else 6
        radial = layer._radial(energy, product_gate, original_parameters[..., :width], directions)[-1]
        flipped_radial = layer._radial(flip_energy, flip_product, flipped_parameters[..., :width], directions)[-1]
    else:
        radial, flipped_radial = torch.zeros_like(logdet), torch.zeros_like(flipped_ld)
    radial_delta = (radial - flipped_radial).abs()
    angular_delta = ((logdet - radial) - (flipped_ld - flipped_radial)).abs()
    for name, keep in selection.items():
        report[name] = {"parameter_change": _maximums(parameter_delta, keep),
                        "endpoint_change": _maximums(state_delta, keep),
                        "pair_logdet_change": _maximums(ld_delta, keep),
                        "radial_logdet_change": _maximums(radial_delta, keep),
                        "angular_logdet_change": _maximums(angular_delta, keep)}
    return report


def _read_json(path):
    return json.loads(path.read_bytes())


def _calibration_and_downstreams(config, seeds):
    recorded = {Path(path).name: checksum for path, checksum in config["downstream_sha256"].items()}
    locked = _read_json(historical.OUTPUT / "lock.json")
    calibration_file = historical.OUTPUT / "calibration.pt"
    expected = {"calibration.pt": locked["calibration"]}
    names = {seed: f"updates_signed_fused_{seed}.pt" for seed in seeds}
    expected.update({name: locked["checkpoints"][name] for name in names.values()})
    for filename, checksum in expected.items():
        if recorded[filename] != checksum or _file_sha256(historical.OUTPUT / filename) != checksum:
            raise ValueError(f"unmatched locked downstream calibration or model: {filename}")
    calibration = torch.load(calibration_file, map_location="cpu", weights_only=True)
    chart, _, prefix = wind.restore_calibration(calibration)
    downstreams = {}
    for seed, filename in names.items():
        candidate = historical.build("signed_fused").double().eval().requires_grad_(False)
        candidate.load_state_dict(torch.load(historical.OUTPUT / filename, weights_only=True, map_location="cpu"))
        downstreams[seed] = candidate
    return calibration, chart, prefix.double().eval(), downstreams, expected


def _development(config):
    cohorts, receipt = data.load_development()
    expected = _read_json(data.AUDIT)
    if json.loads(json.dumps(receipt)) != expected:
        raise ValueError("the independently read NOAA development archives failed their original eligibility lock")
    development = cohorts["development"]
    if config["train_jitter"] != list(wind.TRAIN_JITTER) or config["dev_jitter"] != wind.DEVELOPMENT_JITTER:
        raise ValueError("the new study's registered jitter disagrees with historical preparation")
    train = _jitter(cohorts["train"]["windows"], config["train_jitter"][0], wind.JITTER_HALF_WIDTH)
    rms = float(train.square().sum(-1).mean().sqrt())
    if abs(rms - config["scale_m_s"]) > 3e-7:
        raise ValueError(("train-only physical RMS mismatch", rms, config["scale_m_s"]))
    dev = _jitter(development["windows"], config["dev_jitter"], wind.JITTER_HALF_WIDTH)
    stations, utc = development["stations"], development["starts_utc"].astype(str)
    if len(set(zip(stations, utc, strict=True))) != len(dev):
        raise ValueError("the development scorer has nonunique station and UTC keys")
    audit = {
        "station_windows": {station: int(np.count_nonzero(stations == station)) for station in np.unique(stations)},
        "physical_window_order_sha256": hashlib.sha256(json.dumps(list(zip(stations, utc, strict=True))).encode()).hexdigest(),
        "raw_window_hash_le_f32": _window_sha256(development["windows"]),
        "jittered_window_hash_le_f32": _window_sha256(dev),
        "independent_training_scale_m_s": rms,
        "source_archives_checked": len(receipt["files"]),
    }
    return dev, audit


def _production_model(row, config, weights, chart, prefix, downstream, mixture):
    actual, prior = placement.build(row["name"], row["seed"], config["scale_m_s"], exact=True)
    actual = actual.double().eval().requires_grad_(False)
    actual.correction.load_state_dict(weights)
    if actual.before != row["name"].startswith("pre_") or actual.scale != config["scale_m_s"]:
        raise ValueError("production placement metadata differs from the prefit registration")
    for name, calculated in (("prefix", prefix), ("downstream", downstream)):
        if _tensor_state_sha256(getattr(actual, name)) != _tensor_state_sha256(calculated):
            raise ValueError(f"production {name} differs from the independent historical replay")
    for key, value in mixture.items():
        if not torch.equal(prior.state_dict()[key], value.double()):
            raise ValueError(f"production prior tensor changed: {key}")
    base_chart = chart.state()
    chart_expected = {"spectral_center": base_chart["center"], "spectral_scale": base_chart["scale"],
                      "spectral_logdet": base_chart["logdet"]}
    for layer in ("position", "lag"):
        chart_expected.update({f"{layer}.{key}": value for key, value in base_chart[layer].items()})
    actual_state = actual.chart.state_dict()
    if set(chart_expected) != set(actual_state) or any(
        not torch.equal(value.double(), actual_state[key]) for key, value in chart_expected.items()
    ):
        raise ValueError("production chart tensors differ from the historical calibration")
    return actual


def _placement_row(row, config, chart, prefix, downstream, development, mixture):
    filename = row["local_checkpoint"]
    checkpoint = placement.OUTPUT / filename
    if checkpoint.resolve().parent != placement.OUTPUT.resolve() or _file_sha256(checkpoint) != row["checkpoint_sha256"]:
        raise ValueError(f"unmatched correction checkpoint: {filename}")
    attachment = placement.make_correction(row["name"]).double().eval().requires_grad_(False)
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    attachment.load_state_dict(weights)
    location = "raw" if row["name"].startswith("pre_") else "residual"
    scale = config["scale_m_s"] if location == "raw" else 1.0
    replay = PhysicalReplay(chart, prefix, downstream, attachment, location, scale, score_attachment_inverse=False)
    production = _production_model(row, config, weights, chart, prefix, downstream, mixture)
    score = _model_losses(replay, development, mixture)
    packed = np.asarray(row["validation"]["window_losses"], dtype=np.float64)
    if packed.shape != score.shape or not np.isfinite(packed).all() or not np.isfinite(score).all():
        raise ValueError(f"malformed archived per-window scores: {filename}")
    archive_error = float(np.max(np.abs(score - packed)))
    mean_replay_gap = float(abs(score.mean() - row["validation"]["mean_nll_nats_per_coord"]))
    if max(archive_error, mean_replay_gap) >= LOSS_ATOL_FP64:
        raise FloatingPointError((filename, archive_error, mean_replay_gap))
    return {
        "checkpoint_sha256": row["checkpoint_sha256"],
        "tensors_sha256_le_f64": _tensor_state_sha256(attachment),
        "placement": location,
        "maximum_window_nll_error": archive_error,
        "mean_nll_error": mean_replay_gap,
        "directions": _both_directions(replay, production, development[:CLOSURE_WINDOWS], mixture),
        "single_pair_reversal": _intervention(replay, development[:INTERVENTION_WINDOWS]),
    }


def _validate_lock(config, rows):
    lock_path = placement.OUTPUT / "lock.json"
    lock = _read_json(lock_path)
    if lock["settings"] != config:
        raise ValueError("fit registration differs from the postfit lock")
    expected_keys = {(budget, name, seed) for budget in config["budgets"] for name in config["models"] for seed in config["seeds"]}
    snapshot = {(row["budget"], row["name"], row["seed"]): row for row in rows}
    if len(snapshot) != len(rows) or set(snapshot) != expected_keys or expected_keys != placement.expected_keys():
        raise ValueError("missing, duplicate or unregistered placement checkpoints")
    expected_map = {f"{budget}/{name}/{seed}": row["local_checkpoint"] for (budget, name, seed), row in snapshot.items()}
    expected_digests = {row["local_checkpoint"]: row["checkpoint_sha256"] for row in rows}
    if expected_map != lock["updates_name_seed"] or expected_digests != lock["checkpoints"] or len(expected_digests) != len(rows):
        raise ValueError("placement lock does not bind every registered correction")
    source = hashlib.sha256()
    for filename in config["fit_python_paths"]:
        source.update(filename.encode() + b"\0" + bytes.fromhex(_file_sha256(ROOT / filename, canonical_lf=True)))
    if source.hexdigest() != config["fit_python_sha256"]:
        raise ValueError("placement fitted source digest changed")
    if _file_sha256(placement.PROTOCOL) != config["protocol_sha256"]:
        raise ValueError("placement protocol digest changed")
    if _file_sha256(historical.OUTPUT / "lock.json", canonical_lf=True) != config["locked_parent"]:
        raise ValueError("downstream lock differs from the placement registration")
    return _file_sha256(lock_path, canonical_lf=True)


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    config = _read_json(placement.OUTPUT / "config.json")
    rows = placement.rows()
    locked_hash = _validate_lock(config, rows)
    calibration, chart, prefix, downstreams, upstream_hashes = _calibration_and_downstreams(config, config["seeds"])
    mixture = calibration["mixture"]
    development, eligibility = _development(config)
    historical_rows = {(row["budget"], row["name"], row["seed"]): row for row in historical.rows()}
    identity = _read_json(placement.OUTPUT / "identity_audit.json")
    inherited = {}
    for seed, downstream in downstreams.items():
        replay = PhysicalReplay(chart, prefix, downstream, None, "none")
        expected = _model_losses(replay, development, mixture)
        old = historical_rows["updates", "signed_fused", seed]["validation"]["window_losses"]
        fp32_error = float(np.max(np.abs(expected - old)))
        fp64_error = float(np.max(np.abs(expected - identity["baseline_window_losses"][str(seed)])))
        if fp32_error >= LOSS_ATOL_FP32 or fp64_error >= LOSS_ATOL_FP64:
            raise FloatingPointError((seed, fp32_error, fp64_error))
        inherited[str(seed)] = {"archived_parent_fp32_error": fp32_error, "registered_identity_reference_fp64_error": fp64_error,
                                "state_sha256_le_f64": _tensor_state_sha256(downstream)}
    results = {}
    for row in rows:
        filename = row["local_checkpoint"]
        downstream = downstreams[row["seed"]]
        results[filename] = _placement_row(row, config, chart, prefix, downstream, development, mixture)
        print(filename, results[filename]["maximum_window_nll_error"], flush=True)
    output = {"device": "cpu", "audit_batch_size": BATCH, "checkpoints": len(results), "protocol_lock_sha256": locked_hash,
              "locked_downstream_files": upstream_hashes, "development": eligibility, "inherited_stack_replays": inherited,
              "maximum_per_window_error": max(item["maximum_window_nll_error"] for item in results.values()),
              "scoring": "attachment.forward, physical chart and odds in registered order, historical learned inverse",
              "sampling": "historical learned forward, inverse odds/chart/attachment in reversed placement order",
              "intervention_scope": "first attachment layer only, own effects and all, active adjacent and active far recipients",
              "per_checkpoint": results}
    with OUTPUT.open("x", encoding="utf-8") as file:
        file.write(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
