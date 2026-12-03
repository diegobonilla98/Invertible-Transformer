import torch
from torch import nn

from experiments import stage_d_anchor_capacity_fit as anchors
from experiments import stage_d_ball_companion_fit as balls
from experiments import stage_d_sparse_banded_fit as study
from src.candidates.companion_character_transport import CompanionCharacterTransport
from src.evaluators.synthetic import gaussian_log_density


OUTPUT = study.OUTPUT.parent / "stage_d_companion_characters_v1"
PROTOCOL = study.ROOT / "research" / "companion_character_image_protocol.md"
STEPS = 1200
GEOMETRIES = {"mixed_harmonic": "mixed", "independent_harmonic": "independent", "disk_rotation": "rotation"}
CANDIDATES = ("ball_angular", *GEOMETRIES)
MODELS = ("anchor_full", *CANDIDATES, "dense_coupling")
COMPARISONS = (("mixed_harmonic", "independent_harmonic"), ("mixed_harmonic", "disk_rotation"),
               ("mixed_harmonic", "ball_angular"), ("mixed_harmonic", "anchor_full"),
               ("mixed_harmonic", "dense_coupling"), ("independent_harmonic", "disk_rotation"),
               ("disk_rotation", "anchor_full"))


class SharedFeatureTail(nn.Module):
    def __init__(self, backbone, features):
        super().__init__()
        self.backbone = backbone
        pattern = torch.tensor([-0.45, 0.30, -0.20, 0.15])
        self.tail_scale = nn.Parameter(pattern.repeat(features // len(pattern)))

    @property
    def layers(self):
        return self.backbone.layers

    def _tail(self, state, direction):
        log_scale = direction * 0.35 * self.tail_scale.to(state).tanh()
        return state * log_scale.exp(), state.shape[-2] * log_scale.sum()

    def forward(self, state):
        output, logdet = self.backbone(state)
        transformed, tail_logdet = self._tail(output, 1)
        return transformed, logdet + tail_logdet

    def inverse(self, state):
        prepared, tail_logdet = self._tail(state, -1)
        recovered, logdet = self.backbone.inverse(prepared)
        return recovered, logdet + tail_logdet


def build(name, backend):
    model = balls.build("ball_angular" if name in GEOMETRIES else name, backend)
    if name in GEOMETRIES:
        for block in model.layers:
            conjugate = block.mixer.fibre
            old = conjugate.fibre
            candidate = CompanionCharacterTransport(
                old.features, bands=old.bands, heads=old.heads, width=old.width, bins=old.bins, radial=old.radial,
                companion=old.companion, max_deviation=old.max_deviation, positional=old.positional,
                shift=old.shift, spline_builder=old.spline_builder, geometry=GEOMETRIES[name],
            )
            candidate.load_state_dict(old.state_dict())
            conjugate.fibre = candidate
    return SharedFeatureTail(model, 16)


def rotation_gradient():
    torch.manual_seed(94023)
    model = build("disk_rotation", "native").double()
    anchors.activate(model)
    part = model.layers[-1].mixer.fibre.fibre
    state = torch.randn(4, 9, 16, dtype=torch.float64) * 0.75
    moved, logdet = part(state)
    changed, increment = model._tail(moved, 1)
    plain = (gaussian_log_density(moved) + logdet).sum()
    weighted = (gaussian_log_density(changed) + logdet + increment).sum()
    parameter = part.readout.weight
    old = torch.autograd.grad(plain, parameter, retain_graph=True)[0]
    new = torch.autograd.grad(weighted, parameter)[0]
    selected = part.scalar_channels
    channels = selected + part.band_width
    without_tail = float(old.reshape(part.bands, channels, -1)[:, selected:].norm())
    with_tail = float(new.reshape(part.bands, channels, -1)[:, selected:].norm())
    assert without_tail < 1e-12 and with_tail > 1e-4, (without_tail, with_tail)
    return {"without_final_feature_tail": without_tail, "with_final_feature_tail": with_tail}


def readiness():
    return {**anchors.readiness(build, CANDIDATES), "terminal_rotation_gradient": rotation_gradient()}


def main():
    study.STEPS = STEPS
    study.run(OUTPUT, PROTOCOL, MODELS, build, readiness, COMPARISONS)


if __name__ == "__main__":
    main()
