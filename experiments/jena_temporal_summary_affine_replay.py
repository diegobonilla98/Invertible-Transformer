import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.functional import linear, silu

from experiments import jena_post_haar_coupling_audit as audit
from experiments import stage_e_jena_haar_residual as residual
from experiments.jena_wind_dependency_decomposition import load_development, monthly_bootstrap
from src.architectures.fit import FlowBlock, SequenceFlow
from src.candidates.attention_kernel import two_harmonics
from src.candidates.temporal_summary_affine import TemporalSummaryAffine
from src.evaluators.mathematics import directional_check, jacobian


OUTPUT = Path(__file__).parent / "results" / "jena_temporal_summary_affine_replay.json"
CONFIG = {
    **audit.CONFIG,
    "angle_limit": 0.25,
    "receiver_ridge": 1e-4,
    "audit_seed": 5309,
    "score_dtype": "float32",
    "development_period": 2014,
}


class CheckpointReadout(nn.Module):
    def __init__(self, original, regression, mean_query=False):
        super().__init__()
        self.heads = original.heads
        self.positional = original.positional
        self.mean_query = mean_query
        self.key_shape = regression.key_shape
        self.key_size = regression.key_size
        self.moment_shape = regression.moment_shape
        query_weight = original.project.weight.detach().chunk(3, dim=0)[0].clone()
        query_bias = original.project.bias.detach().chunk(3, dim=0)[0].clone()
        self.register_buffer("query_weight", query_weight)
        self.register_buffer("query_bias", query_bias)
        self.register_buffer("output_weight", original.output.weight.detach().clone())
        self.register_buffer("output_bias", original.output.bias.detach().clone())
        self.register_buffer("center", regression.center.clone())
        self.register_buffer("spread", regression.spread.clone())
        self.register_buffer("regression", regression.weights.clone())
        self.register_buffer("receiver_center", None)
        self.register_buffer("receiver_spread", None)
        self.register_buffer("receiver_weights", None)

    def condition(self, low, moments, bounded_energy, query_tokens=None):
        projection = moments.tanh()
        projected = torch.cat((projection, projection.square(), projection[..., :1] * projection[..., 1:],
                               bounded_energy, bounded_energy.square(), bounded_energy.pow(3)), dim=-1)
        normalized = (projected.to(self.center) - self.center) / self.spread
        summary = (self.regression[0] + normalized @ self.regression[1:]).to(low)
        key = 0.5 + summary[..., :self.key_size].unflatten(-1, self.key_shape).sigmoid()
        moment = summary[..., self.key_size:].unflatten(-1, self.moment_shape)
        query_tokens = low if query_tokens is None else query_tokens
        descriptor = torch.cat((query_tokens, two_harmonics(query_tokens)), dim=-1) if self.positional else query_tokens
        query = linear(descriptor, self.query_weight, self.query_bias).unflatten(-1, (self.heads, -1)).transpose(-2, -3)
        query = 1 + 0.5 * query.tanh()
        if self.mean_query:
            query = query.mean(dim=-2, keepdim=True).expand_as(query)
        message = (query @ moment) / (query @ key.unsqueeze(-1))
        signed = silu(message.transpose(-2, -3).flatten(-2))
        return torch.cat((low, signed), dim=-1)

    def fit_receiver(self, known, targets):
        known = known.flatten(0, -2).double()
        targets = torch.cat(targets, dim=-1).flatten(0, -2).double()
        self.receiver_center = known.mean(dim=0)
        self.receiver_spread = known.std(dim=0).clamp_min(1e-4)
        design = self._design(known)
        gram = design.mT @ design
        penalty = CONFIG["receiver_ridge"] * len(design) * torch.eye(gram.shape[-1], dtype=gram.dtype)
        penalty[0, 0] = 0
        self.receiver_weights = torch.linalg.solve(gram + penalty, design.mT @ targets)
        return ((design @ self.receiver_weights - targets).square().mean(dim=0).sqrt()).tolist()

    def _design(self, known):
        normalized = (known.to(self.receiver_center) - self.receiver_center) / self.receiver_spread
        return torch.cat((torch.ones_like(normalized[..., :1]), normalized), dim=-1)

    def output(self, known):
        if self.receiver_weights is None:
            result = linear(known, self.output_weight, self.output_bias)
        else:
            result = (self._design(known) @ self.receiver_weights).to(known)
        return result.chunk(2, dim=-1)

    def forward(self, low, moments, bounded_energy):
        return self.output(self.condition(low, moments, bounded_energy))


class RawReceiverControl(nn.Module):
    def __init__(self, backbone, raw_query, raw_components):
        super().__init__()
        self.backbone = backbone
        self.raw_query = raw_query
        self.raw_components = raw_components

    def _map(self, state, direction):
        first = state[..., 0]
        low, moments, energy, position, available = self.backbone._project(first)
        rotated = self.backbone._rotate(first, moments, energy, position, available, direction)
        raw = (first if direction == 1 else rotated)[..., None]
        query = raw if self.raw_query else low
        known = self.backbone.readout.condition(low, moments, energy, query)
        readout = self.backbone.readout
        offset, scale = readout.output(known)
        contrast = raw - low
        if self.raw_components[0]:
            offset = offset + contrast * readout.output_weight[0, 0]
        if self.raw_components[1]:
            scale = scale + contrast * readout.output_weight[1, 0]
        log_scale = self.backbone.log_scale_limit * scale.tanh()
        active = state[..., 1:]
        affine = active * log_scale.exp() + offset if direction == 1 else (active - offset) * (-log_scale).exp()
        return torch.cat((rotated[..., None], affine), dim=-1), direction * log_scale.sum(dim=(-2, -1))

    def forward(self, state):
        return self._map(state, 1)

    def inverse(self, state):
        return self._map(state, -1)


class ExactSummaryReplay(SequenceFlow):
    def __init__(self, original, regressions, angle_limit, mean_query=False, raw_query=False,
                 raw_components=(False, False)):
        nn.Module.__init__(self)
        self.layers = nn.ModuleList()
        for depth, layer in enumerate(original.layers):
            regression = regressions[depth]["low_fourier_and_energy"]
            readout = CheckpointReadout(layer.mixer, regression, mean_query)
            mixer = TemporalSummaryAffine(readout, angle_limit=angle_limit)
            if raw_query or any(raw_components):
                mixer = RawReceiverControl(mixer, raw_query, raw_components)
            self.layers.append(FlowBlock(2, mixer,
                                         feature_factory=lambda _features: layer.features))

    def fit_receivers(self, original, training):
        errors = []
        current = training
        for layer, native in zip(reversed(self.layers), reversed(original.layers)):
            low, moments, energy, _, _ = layer.mixer._project(current[..., 0])
            known = layer.mixer.readout.condition(low, moments, energy)
            targets = audit.readout(native.mixer, current[..., :1], "native", {})
            errors.append(layer.mixer.readout.fit_receiver(known, targets))
            current = native.inverse(current)[0]
        return list(reversed(errors))


class TrainableAuditReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.affine = nn.Linear(7, 2)

    def forward(self, low, moments, bounded_energy):
        sample = torch.cat((moments.tanh(), bounded_energy), dim=-1)[..., None, :].expand(*low.shape[:-1], 6)
        return self.affine(torch.cat((low.tanh(), sample), dim=-1)).chunk(2, dim=-1)


def small_audit(mixer, seed, batch=4, tokens=9):
    generator = torch.Generator().manual_seed(seed)
    first = torch.randn(batch, tokens, 2, dtype=torch.float64, generator=generator)
    independent = torch.randn(batch, tokens, 2, dtype=torch.float64, generator=generator)
    mixer = mixer.double()
    moved, logdet = mixer(first)
    restored, inverse_logdet = mixer.inverse(moved)
    backward, independent_inverse_logdet = mixer.inverse(independent)
    new_independent, independent_logdet = mixer(backward)
    invariants_a = mixer._project(first[..., 0])
    invariants_b = mixer._project(moved[..., 0])
    complement_a = first[..., :1] - invariants_a[0]
    complement_b = moved[..., :1] - invariants_b[0]
    forward_jac = jacobian(mixer, first[0])
    inverse_jac = jacobian(mixer.inverse, moved[0])
    independent_jac = jacobian(mixer.inverse, independent[0])
    zero = first[0].clone()
    zero[:, 0] = 0
    _, zero_logdet = mixer(zero)
    zero_jac = jacobian(mixer, zero)
    translation_basis = torch.eye(forward_jac.shape[-1], dtype=forward_jac.dtype)
    details = {
        "forward_then_inverse": float((restored - first).abs().max()),
        "inverse_then_forward": float((new_independent - independent).abs().max()),
        "determinant_closure": max(float((logdet + inverse_logdet).abs().max()),
                                   float((independent_logdet + independent_inverse_logdet).abs().max())),
        "low_moments_error": float((invariants_a[1] - invariants_b[1]).abs().max()),
        "complement_energy_error": float((complement_a.square().sum(dim=-2) - complement_b.square().sum(dim=-2)).abs().max()),
        "forward_ad_logdet_error": float((torch.linalg.slogdet(forward_jac).logabsdet - logdet[0]).abs()),
        "inverse_ad_logdet_error": float((torch.linalg.slogdet(independent_jac).logabsdet - independent_inverse_logdet[0]).abs()),
        "jacobian_product_error": float((inverse_jac @ forward_jac - translation_basis).abs().max()),
        "zero_first_channel_ad_logdet_error": float((torch.linalg.slogdet(zero_jac).logabsdet - zero_logdet).abs()),
        "first_channel_rms_change": float((moved[..., 0] - first[..., 0]).square().mean().sqrt()),
        "second_channel_rms_change": float((moved[..., 1] - first[..., 1]).square().mean().sqrt()),
        "smallest_token_max_change": float((moved[..., 0] - first[..., 0]).abs().amax(dim=0).min()),
        "x2_from_x1_offdiag_jacobian": float(forward_jac[1::2, 0::2].masked_fill(
            torch.eye(tokens, dtype=torch.bool), 0).abs().max()),
    }
    errors = tuple(value for key, value in details.items() if not key.endswith("change") and not key.endswith("jacobian"))
    assert max(errors) < 1e-10, details
    assert min(details["smallest_token_max_change"], details["x2_from_x1_offdiag_jacobian"]) > 1e-5, details
    return details


def trainable_audit(seed):
    with torch.enable_grad(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        mixer = TemporalSummaryAffine(TrainableAuditReadout()).double()
        x = torch.randn(9, 2, dtype=torch.float64)
        y = torch.randn(9, 2, dtype=torch.float64)
        result = {"forward": directional_check(mixer, x), "inverse": directional_check(mixer, y)}
    assert max(max(details.values()) for details in result.values()) < 2e-8, result
    counts = {}
    generator = torch.Generator().manual_seed(seed)
    for dtype in (torch.float64, torch.float32, torch.bfloat16):
        mixer = mixer.to(dtype=torch.float64 if dtype == torch.float64 else torch.float32)
        rows = {}
        for tokens in (1, 2, 6, 9, 128):
            x = torch.randn(2, tokens, 2, dtype=dtype, generator=generator)
            y = torch.randn(2, tokens, 2, dtype=dtype, generator=generator)
            moved, ld_x = mixer(x)
            restored, ld_recovered = mixer.inverse(moved)
            inverse, ld_y = mixer.inverse(y)
            independently_restored, ld_independent = mixer(inverse)
            rows[str(tokens)] = {
                "max_scaled_forward_then_inverse": float(((restored - x).abs() / (1 + x.abs())).max()),
                "max_scaled_inverse_then_forward": float(((independently_restored - y).abs() / (1 + y.abs())).max()),
                "max_absolute_ld_closure": max(float((ld_x + ld_recovered).abs().max()),
                                               float((ld_y + ld_independent).abs().max())),
            }
        counts[str(dtype)] = rows
    result["by_precision_and_sequence_length"] = counts
    return result


@torch.no_grad()
def run():
    torch.set_num_threads(CONFIG["threads"])
    residual.DEVICE = "cpu"
    windows = load_development()
    training, raw, held, correction, prior, prefix, calibration = residual.prepare(windows)
    held_correction = prefix(raw)[1] + correction
    dimension = held.shape[-2] * held.shape[-1]
    baseline = np.asarray(calibration["static_window_losses"])
    indices = torch.randperm(len(windows["train"][0]), generator=torch.Generator().manual_seed(CONFIG["summary_seed"]))
    reference = training[indices[:CONFIG["training_summary_windows"]]]
    independent = prior.sample(24, held.shape[-2], held.shape[-1], generator=torch.Generator().manual_seed(31742))
    months = windows["validation"][1].astype("datetime64[M]")
    count = len(np.unique(months))
    draws = np.random.default_rng(CONFIG["bootstrap_seed"]).integers(count, size=(CONFIG["bootstrap_draws"], count))
    checkpoints = audit.load_checkpoints(residual.OUTPUT)["shared_linear_affine"]
    score_rows = {}
    parity = {}
    fits = {}
    audits = {}
    for seed, (flow, evidence) in checkpoints.items():
        print("checkpoint", seed, flush=True)
        regressions = audit.train_summaries(flow, reference)
        moderate = CONFIG["angle_limit"]
        retained = audit.AffineReplay(flow, regressions, shift="low_fourier_and_energy", scale="low_fourier_and_energy")
        fitted = ExactSummaryReplay(flow, regressions, moderate).eval()
        fits[str(seed)] = fitted.fit_receivers(flow, reference)
        models = {
            "native_archive": flow,
            "compressed_summary_retained_raw": retained,
            "projected_receiver_identity_rotation": ExactSummaryReplay(flow, regressions, 0),
            "projected_receiver_active_rotation": ExactSummaryReplay(flow, regressions, moderate),
            "mean_query_active_rotation": ExactSummaryReplay(flow, regressions, moderate, mean_query=True),
            "train_distilled_receiver_active_rotation": fitted,
            "raw_query_only_identity_rotation": ExactSummaryReplay(flow, regressions, 0, raw_query=True),
            "raw_direct_only_identity_rotation": ExactSummaryReplay(flow, regressions, 0, raw_components=(True, True)),
            "raw_direct_shift_only_identity_rotation": ExactSummaryReplay(flow, regressions, 0, raw_components=(True, False)),
            "raw_direct_scale_only_identity_rotation": ExactSummaryReplay(flow, regressions, 0, raw_components=(False, True)),
            "recoverable_raw_receiver_active_rotation": ExactSummaryReplay(flow, regressions, moderate,
                                                                          raw_query=True, raw_components=(True, True)),
        }
        for label, model in models.items():
            scores, details = audit.intervention_scores(model, held, independent, prior, baseline)
            latent, logdet = model.inverse(held)
            direct = (-(prior.log_density(latent) + logdet + held_correction) / dimension).double().numpy()
            details["direct_normalized_nll_agreement_max"] = float(np.max(np.abs(scores - direct)))
            assert details["direct_normalized_nll_agreement_max"] < 2e-6
            if label == "native_archive":
                parity[str(seed)] = float(np.max(np.abs(direct - evidence["validation"]["window_losses"])))
                assert parity[str(seed)] < 2e-5
            score_rows.setdefault(label, {})[seed] = scores, details
            print(label, round(details["nll"], 7), flush=True)
        audits[str(seed)] = small_audit(fitted.layers[-1].mixer, CONFIG["audit_seed"])
    averages = {label: np.stack([details[0] for _, details in sorted(rows.items())]).mean(axis=0)
                for label, rows in score_rows.items()}
    comparisons = {}
    for label, values in averages.items():
        comparisons[label] = {
            "nll": float(values.mean()),
            "paired_vs_static": monthly_bootstrap(values, baseline, months, draws),
            "paired_vs_native": monthly_bootstrap(values, averages["native_archive"], months, draws),
            "paired_vs_compressed_raw": monthly_bootstrap(values, averages["compressed_summary_retained_raw"], months, draws),
            "paired_vs_projected_identity": monthly_bootstrap(values, averages["projected_receiver_identity_rotation"], months, draws),
            "by_seed": {str(seed): details[1] for seed, details in score_rows[label].items()},
            "window_losses": values.tolist(),
        }
    result = {
        "config": CONFIG,
        "train_windows": len(windows["train"][0]),
        "development_windows": len(held),
        "static_nll": float(baseline.mean()),
        "archived_vs_cpu_max_abs": parity,
        "train_distillation_rmse_shift_raw_scale_by_depth": fits,
        "float64_primitive_audit": audits,
        "trainable_receiver_audit": trainable_audit(CONFIG["audit_seed"]),
        "comparisons": comparisons,
    }
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    run()
