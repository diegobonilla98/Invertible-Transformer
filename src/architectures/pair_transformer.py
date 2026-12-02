from src.architectures.fit import SequenceFlow
from src.architectures.hybrid import Composition
from src.candidates.edge import EdgeAttention
from src.candidates.projective_pair import ProjectivePairAttention
from src.candidates.radial_pair import RadialPairAttention


def pair_transformer(features, depth, heads=2, mode="projective", schedule="cover"):
    if mode not in ("amplitude", "angular_amplitude", "projective"):
        raise ValueError("choose amplitude, angular_amplitude, or projective")
    if schedule not in ("cover", "pilot"):
        raise ValueError("choose cover or pilot routing")
    layers = iter(range(depth))

    def factory():
        layer = next(layers)
        topology = "adjacent" if schedule == "cover" and layer < 2 else ("adjacent", "bipartite")[layer % 2]
        settings = {
            "heads": heads, "kernel": "linear", "shift": (0, 1, 6, 8)[layer % 4] + 2 * (layer // 4),
            "topology": topology,
            "partner_feature_shift": layer % 2,
        }
        if mode == "amplitude":
            return RadialPairAttention(features, width=28, group_size=2, **settings)
        if mode == "projective":
            return ProjectivePairAttention(features, width=28, group_size=2, **settings)
        return Composition([
            RadialPairAttention(features, width=12, group_size=2, **settings),
            EdgeAttention(features, width=8, relative=True, balanced=True, **settings),
        ])

    return SequenceFlow(features, factory, depth)
