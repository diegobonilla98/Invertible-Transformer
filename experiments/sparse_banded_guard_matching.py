import gzip
import hashlib
import json
import math
import struct
from pathlib import Path

import numpy as np
import torch

from experiments.stage_d_banded_pair_polar import OUTPUT as REFERENCE_FOLDER
from experiments.stage_d_banded_pair_polar import build_model as build_reference
from experiments.stage_d_fashion import CACHE, FILES
from experiments.stage_d_mnist import preprocess
from experiments.stage_d_sparse_banded_pair_polar import CONFIG as ARCHITECTURE, activate
from experiments.stage_d_sparse_banded_pair_polar import build_model as build_sparse
from src.candidates.banded_pair_polar_transport import BandedPairPolarTransport, _JointBandPolar
from src.evaluators.mathematics import jacobian


OUTPUT = Path(__file__).parent / "results" / "sparse_banded_guard_matching.json"
CONFIG = {
    "split_seed": 109743,
    "development_count_excluded": 6000,
    "split_sha256": "a4196de09cc90a674455896808933e4fd859a7c9b75b0991f79f578cc91f35eb",
    "calibration_training_range": [2048, 2560],
    "audit_training_range": [2560, 3072],
    "calibration_dequantization_seed": 91241,
    "audit_dequantization_seed": 91243,
    "reference_architecture": "position_band2",
    "reference_seed": 227,
    "bands": [1, 2, 4],
    "width": 10,
    "guard_gap_min": 0.15,
    "inner_floor": 0.05,
    "rank_relative_tolerance": 1e-3,
    "rank_examples": [[0, 3, 17], [7, 9, 21], [11, 6, 14]],
}


class FrozenGainJointPolar(_JointBandPolar):
    def _coordinates(self, pairs):
        coordinates, guard, regular, inner = super()._coordinates(pairs)
        return coordinates, guard * self.gain.to(guard), regular, inner


def replace_guard(primitive, parameters):
    source = primitive.flow
    gain = parameters["gain"]
    if not 0 < gain <= 1:
        raise ValueError("the frozen guard gain must be in (0, 1]")
    with torch.random.fork_rng(devices=[]):
        fixed = FrozenGainJointPolar(
            source.features, primitive.bands, source.heads, source.width, source.bins,
            parameters["inner"], tuple(source.outer.tolist()), source.max_deviation, source.positional,
            source.mean_query, source.shift, initial_amount=0,
        )
    fixed = fixed.to(source.base_table)
    fixed.load_state_dict(source.state_dict())
    fixed.spline_builder = source.spline_builder
    fixed.register_buffer("gain", source.base_table.new_tensor(gain), persistent=False)
    fixed.train(source.training)
    for before, after in zip(source.parameters(), fixed.parameters(), strict=True):
        after.requires_grad_(before.requires_grad)
    primitive.flow = fixed
    return primitive


def apply_schedule_guard(model, evidence):
    for level, block in enumerate(model.layers):
        primitive = block.mixer.fibre.fibre
        profile = evidence["layers"][str(level)]["design"]["choices"][str(primitive.bands)]
        replace_guard(primitive, profile)
    return model


def load_training_slice(bounds):
    filename = "train-images-idx3-ubyte.gz"
    archive = (CACHE / filename).read_bytes()
    if hashlib.md5(archive).hexdigest() != FILES[filename]:
        raise ValueError("the cached Fashion-MNIST training archive disagrees with the historical checksum")
    raw = gzip.decompress(archive)
    if struct.unpack(">4I", raw[:16]) != (2051, 60000, 28, 28):
        raise ValueError("unexpected Fashion-MNIST training archive shape")
    order = torch.randperm(60_000, generator=torch.Generator().manual_seed(CONFIG["split_seed"]))
    if hashlib.sha256(order.numpy().tobytes()).hexdigest() != CONFIG["split_sha256"]:
        raise ValueError("historical Fashion-MNIST partition was not reproduced")
    a, b = bounds
    chosen = order[CONFIG["development_count_excluded"] + a:CONFIG["development_count_excluded"] + b]
    images = np.frombuffer(raw, dtype=np.uint8, offset=16).reshape(60_000, 28, 28)
    return torch.from_numpy(images[chosen.numpy()].copy())


@torch.no_grad()
def trace_inputs():
    name, seed = CONFIG["reference_architecture"], CONFIG["reference_seed"]
    checkpoint = REFERENCE_FOLDER / f"{name}_{seed}.pt"
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert (saved["name"], saved["seed"]) == (name, seed)
    reference = build_reference(name).double().eval()
    reference.load_state_dict(saved["model"])
    outputs = {}
    for role in ("calibration", "audit"):
        pixels = load_training_slice(CONFIG[f"{role}_training_range"])
        generator = torch.Generator(device="cpu").manual_seed(CONFIG[f"{role}_dequantization_seed"])
        state = preprocess(pixels, generator, saved["logit_mean"], saved["logit_std"])[0].double()
        outputs[f"{role}_initial"] = state
        centered = []
        for layer in reference.layers:
            state = layer.features(state)[0]
            centered.append(state)
            state = layer.mixer(state)[0]
        outputs[role] = centered
    return outputs, hashlib.sha256(checkpoint.read_bytes()).hexdigest()


def lattice_input(state, level):
    lattice_size = ARCHITECTURE["pair_lattice_size"]
    if level % 2:
        state = state.unflatten(-2, (lattice_size, lattice_size)).transpose(-3, -2).flatten(-3, -2)
    return state.roll(-(level // 2), dims=-2)


def pair_data(state, level, bands):
    ordered = lattice_input(state, level)
    width = ordered.shape[-1] // bands
    pairs = (math.sqrt(bands) * ordered[..., :ordered.shape[-2] // 2 * 2, :]).reshape(len(ordered), -1, 2, bands, width)
    pairs = pairs.transpose(-3, -2)
    outer = pairs.new_tensor(ARCHITECTURE["pair_outer"])
    norm = pairs.norm(dim=-1)
    peak = pairs.abs().amax(dim=-1)
    unit = pairs / norm.clamp_min(torch.finfo(pairs.dtype).tiny)[..., None]
    correlation = (unit[..., 0, :] * unit[..., 1, :]).sum(dim=-1).clamp(-1, 1)
    absolute = torch.cat((norm.log().abs(), correlation.abs().atanh()[..., None]), dim=-1)
    regular = ((peak > (-outer[:2]).exp() / math.sqrt(width)) & (peak < outer[:2].exp())).all(dim=-1)
    regular = regular & (absolute < outer).all(dim=-1)
    svs = torch.linalg.svdvals(pairs)
    ratio = svs[..., 1] / svs[..., 0].clamp_min(torch.finfo(pairs.dtype).tiny)
    return absolute, regular, ratio


def guard_activity(values, regular, inner, gain=1):
    outer = values.new_tensor(ARCHITECTURE["pair_outer"])
    inner = values.new_tensor(inner)
    ramp = ((outer - values) / (outer - inner)).clamp(0, 1)
    guard = gain * (ramp.square() * (3 - 2 * ramp)).prod(dim=-1) * regular
    active = (values < inner) & regular[..., None]
    taper = ((ramp > 0) & (ramp < 1)).any(dim=-1) & regular & (gain > 0)
    return guard, active, taper


def occupancy(active):
    counts = active.double().mean(dim=(0, 1, 2))
    return torch.stack((counts[:2].mean(), counts[2]))


def calibrate(data_by_band):
    outer = torch.tensor(ARCHITECTURE["pair_outer"], dtype=torch.float64)
    base = ARCHITECTURE["pair_inner"]
    baseline = torch.stack([occupancy(guard_activity(values, regular, base)[1])
                            for values, regular, _ in data_by_band.values()])
    upper = outer - CONFIG["guard_gap_min"]
    feasible = torch.stack([occupancy(guard_activity(values, regular, upper.tolist())[1])
                            for values, regular, _ in data_by_band.values()])
    target = torch.minimum(baseline.amin(dim=0), feasible.amin(dim=0))
    widths = {}
    means = {}
    for bands, (values, regular, _) in data_by_band.items():
        present = float(regular.double().mean())
        if not present > 0:
            raise ValueError("guard calibration cannot move a band family with no regular observed pairs")
        observed = values[regular]
        radial = torch.quantile(observed[..., :2].flatten(), float(target[0]) / present)
        angular = torch.quantile(observed[..., 2], float(target[1]) / present)
        widths[bands] = torch.stack((radial, radial, angular)).clamp_min(CONFIG["inner_floor"]).minimum(upper).tolist()
        means[bands] = float(guard_activity(values, regular, widths[bands])[0].mean())
    target_guard = min(means.values())
    if not target_guard > 0:
        raise ValueError("common guard target must have positive mass")
    calibrated = {bands: {"inner": widths[bands], "gain": target_guard / means[bands]} for bands in widths}
    return {"target_radial_and_correlation_occupancy": target.tolist(), "target_mean_guard": target_guard,
            "fixed_outer": outer.tolist(), "feasible_occupancy_by_band_count": dict(zip(data_by_band, feasible.tolist())),
            "choices": calibrated}


def scalar_quantile(values, q):
    return float(torch.quantile(values.flatten(), q)) if values.numel() else None


def spectral_and_activity(data, bands, parameters):
    values, regular, ratio = data
    guard, active, taper = guard_activity(values, regular, parameters["inner"], parameters["gain"])
    band_width = ARCHITECTURE["patch_size"] ** 2 // bands
    receiver = active.sum(dim=(-1, -2))
    donor = ((guard > 0) * (2 * band_width - 3) + taper).sum(dim=-1)
    remote = torch.minimum(receiver[..., :, None], donor[..., None, :]).clamp_max(2 * CONFIG["width"])
    off_diagonal = ~torch.eye(remote.shape[-1], dtype=torch.bool)
    return {
        "radial_and_correlation_occupancy": occupancy(active).tolist(),
        "axis_occupancy": active.double().mean(dim=(0, 1, 2)).tolist(),
        "guard_mean": float(guard.mean()),
        "guard_positive_fraction": float((guard > 0).double().mean()),
        "guard_p10_p50_p90": [scalar_quantile(guard, q) for q in (0.1, 0.5, 0.9)],
        "spectral_ratio_p05": scalar_quantile(ratio, 0.05),
        "positive_guard_log_spectral_ratio_mean": float(ratio[guard > 0].log().mean()),
        "fully_active_spectral_ratio_p05": scalar_quantile(ratio[active.all(dim=-1)], 0.05),
        "near_singular_fraction_ratio_below_0p05": float((ratio < 0.05).double().mean()),
        "receiver_active_coordinate_mean": float(receiver.double().mean()),
        "donor_signature_rank_bound_mean": float(donor.double().mean()),
        "remote_rank_bound_mean": float(remote[..., off_diagonal].double().mean()),
    }


def build_probe(bands, parameters, contextual=False):
    options = dict(bands=bands, heads=2, width=CONFIG["width"], bins=ARCHITECTURE["pair_bins"],
                   inner=parameters["inner"], outer=ARCHITECTURE["pair_outer"],
                   max_deviation=ARCHITECTURE["pair_max_deviation"], positional=ARCHITECTURE["pair_positional"],
                   shift=0, initial_amount=(0.03, -0.028, 0.024))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(72073)
        model = BandedPairPolarTransport(16, **options)
    model = model.double().eval()
    replace_guard(model, parameters)
    if contextual:
        generator = torch.Generator(device="cpu").manual_seed(72893)
        with torch.no_grad():
            model.flow.readout.weight.normal_(0, 0.18, generator=generator)
    return model


@torch.no_grad()
def measure_movement(model, ordered, bands):
    scale = math.sqrt(bands)
    moved, ld = model(scale * ordered)
    recovered, opposite = model.inverse(moved)
    reverse, ld_reverse = model.inverse(scale * ordered.flip(0).roll(3, dims=-2))
    reconstructed, ld_reconstructed = model(reverse)
    reconstruction = max(float((recovered / scale - ordered).abs().max()),
                         float((reconstructed / scale - ordered.flip(0).roll(3, dims=-2)).abs().max()))
    closure = max(float((ld + opposite).abs().max()), float((ld_reverse + ld_reconstructed).abs().max()))
    assert reconstruction < 1e-10 and closure < 1e-10
    return {"relative_cartesian_displacement": float((moved / scale - ordered).norm() / ordered.norm()),
            "mean_absolute_logdet_per_pixel": float(ld.abs().mean() / ordered[0].numel()),
            "state_closure_max": reconstruction, "logdet_closure_max": closure}


def measure_remote_rank(model, ordered, bands):
    scale = math.sqrt(bands)
    rows = []
    for index, receiver, donor in CONFIG["rank_examples"]:
        original = ordered[index]
        first, stop = 2 * donor, 2 * donor + 2

        def emit(replacement):
            state = torch.cat((original[:first], replacement, original[stop:]))
            mapped = model(scale * state)[0] / scale
            return mapped[2 * receiver:2 * receiver + 2]

        block = torch.autograd.functional.jacobian(emit, original[first:stop], vectorize=True).reshape(32, 32)
        singular = torch.linalg.svdvals(block)
        maximum = float(singular[0])
        selected = (singular > max(1e-11, CONFIG["rank_relative_tolerance"] * maximum)).sum()
        rows.append({"sample": index, "donor": donor, "receiver": receiver, "max_singular": maximum,
                     "relative_numerical_rank": int(selected),
                     "stable_rank": float(singular.square().sum() / singular[0].square()) if maximum else 0.0})
    return rows


@torch.no_grad()
def audit_schedule(evidence, source):
    results = {}
    for name in ARCHITECTURE["models"]:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(74291)
            model = build_sparse(name).double().eval()
        activate(model)
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        apply_schedule_guard(model, evidence)
        assert sum(parameter.numel() for parameter in model.parameters()) == parameter_count
        changed, f_ld = model(source)
        recovered, i_ld = model.inverse(changed)
        error = float((recovered - source).abs().max())
        closure = float((f_ld + i_ld).abs().max())
        assert error < 1e-10 and closure < 1e-10
        results[name] = {"parameters": parameter_count, "state_closure_max": error, "logdet_closure_max": closure}
    return results


def run():
    torch.set_num_threads(2)
    inputs, checkpoint_sha = trace_inputs()
    baseline = {"inner": ARCHITECTURE["pair_inner"], "gain": 1}
    rows = {}
    stabilities = []
    for level, (fit_input, audit_input) in enumerate(zip(inputs["calibration"], inputs["audit"])):
        bands = CONFIG["bands"]
        fit = {b: pair_data(fit_input, level, b) for b in bands}
        audit = {b: pair_data(audit_input, level, b) for b in bands}
        initial = {b: pair_data(inputs["audit_initial"], level, b) for b in bands}
        design = calibrate(fit)
        rows[level] = {"design": design, "band_counts": {}}
        ordered = lattice_input(audit_input, level)
        for b in bands:
            calibrated = design["choices"][b]
            variants = {"original": baseline, "occupancy_only": calibrated | {"gain": 1}, "joint_matched": calibrated}
            values = {}
            for name, parameters in variants.items():
                model = build_probe(b, parameters)
                activity = spectral_and_activity(audit[b], b, parameters)
                with torch.no_grad():
                    native_guard, native_active = model.pair_guards(math.sqrt(b) * ordered)
                    independent_guard, independent_active, _ = guard_activity(audit[b][0], audit[b][1], **parameters)
                    assert 0 < float(native_guard.mean()) and float((native_guard - independent_guard).abs().max()) < 2e-10
                    assert torch.equal(native_active, independent_active)
                values[name] = {"calibration_measure": spectral_and_activity(fit[b], b, parameters),
                                "audit_activity": activity, "identity_initialization_activity": spectral_and_activity(initial[b], b, parameters),
                                "audit_movement": measure_movement(model, ordered[:128], b)}
                if level in (1, 3) and name in ("original", "joint_matched"):
                    contextual_probe = build_probe(b, parameters, contextual=True)
                    values[name]["fixed_random_readout_remote_rank"] = measure_remote_rank(contextual_probe, ordered, b)
                    if level == 1 and b == 4:
                        stabilities.append((name, contextual_probe))
            rows[level]["band_counts"][b] = values
        print("guard profile", level, design["target_mean_guard"], flush=True)
    checks = {}
    fixture = torch.randn(4, 16, dtype=torch.float64, generator=torch.Generator().manual_seed(72877))
    for name, model in stabilities:
        matrix = jacobian(model, fixture)
        error = float((torch.linalg.slogdet(matrix).logabsdet - model(fixture)[1]).abs().detach())
        assert error < 1e-10
        checks[name] = error
    out = {"config": CONFIG, "reference_checkpoint_sha256": checkpoint_sha, "layers": rows,
           "fp64_64_coordinate_full_jacobian_logdet_error": checks}
    out["complete_schedule_audit"] = audit_schedule(json.loads(json.dumps(out, allow_nan=False)), inputs["audit"][0][:8])
    OUTPUT.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    run()
