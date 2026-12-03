import torch

from experiments import stage_d_adaptive_companion_planes as prior
from experiments import stage_d_anchor_capacity_fit as anchors
from experiments import stage_d_sparse_banded_fit as study
from src.candidates.contextual_companion_frame import ContextualCompanionFrameTransport
from src.candidates.learned_companion_frame import LearnedFrameCharacterTransport


OUTPUT = study.OUTPUT.parent / "stage_d_contextual_companion_planes_v1"
PROTOCOL = study.ROOT / "research" / "contextual_companion_planes_protocol.md"
MODELS = ("adaptive_torus", "center_matched", "contextual_torus")
CANDIDATES = ("center_matched", "contextual_torus")
COMPARISONS = (("contextual_torus", "center_matched"), ("contextual_torus", "adaptive_torus"),
               ("center_matched", "adaptive_torus"))


class MatchedCenterControl(ContextualCompanionFrameTransport):
    def _companion_action(self, values, parameters, gate, direction):
        centers, shift, gain = parameters.split((4, 4, 2), dim=-1)
        amplitude = (1 + 0.5 * gain.tanh().repeat_interleave(2, dim=-1))
        return LearnedFrameCharacterTransport._companion_action(self, values, centers + amplitude * shift, gate, direction)


def build(name, backend, source_seed=None):
    model = prior.build("adaptive_torus", backend, source_seed)
    if name == "adaptive_torus":
        return model
    conjugate = model.layers[0].mixer.fibre
    old = conjugate.fibre
    architecture = ContextualCompanionFrameTransport if name == "contextual_torus" else MatchedCenterControl
    candidate = architecture(
        old.features, bands=old.bands, heads=old.heads, width=old.width, bins=old.bins, radial=old.radial,
        companion=old.companion, max_deviation=old.max_deviation, positional=old.positional,
        shift=old.shift, spline_builder=old.spline_builder, fused=backend == "fused",
        geometry="mixed", order=2, learn_core=True,
    )
    candidate.projection.load_state_dict(old.projection.state_dict())
    candidate.load_static_readout(old.readout.weight)
    with torch.no_grad():
        candidate.base_table.copy_(old.base_table)
    conjugate.fibre = candidate
    return model


def readiness():
    result = anchors.readiness(build, CANDIDATES)
    initial = []
    rng = torch.Generator(device="cuda").manual_seed(51967)
    observed = torch.randn(4, 49, 16, generator=rng, device="cuda")
    with torch.no_grad():
        for seed in prior.ANCESTORS:
            reference = build("adaptive_torus", "fused", seed).cuda()(observed)
            for name in CANDIDATES:
                tested = build(name, "fused", seed).cuda()(observed)
                state, logdet = (float((a - b).abs().max()) for a, b in zip(tested, reference, strict=True))
                assert max(state, logdet) < 3e-5
                initial.append({"seed": seed, "arm": name, "state": state, "logdet": logdet})
    return {**result, "warm_start_continuity": initial}


def main():
    prior.FRAMES.update(prior.initialize()["seeds"])
    study.STEPS = prior.UPDATES
    study.SECONDS = prior.SECONDS
    study.SEEDS = tuple(prior.ANCESTORS)
    study.run(OUTPUT, PROTOCOL, MODELS, build, readiness, COMPARISONS)


if __name__ == "__main__":
    main()
