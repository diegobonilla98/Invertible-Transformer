import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).parent
RESULTS = ROOT / "results" / "stage_e_noaa_monomial_placement_v1"
OUTPUT = ROOT / "plots" / "noaa_monomial_placement.pdf"
COMPARISONS = (("pre_signed_minus_post_signed", "Before vs after"),
               ("pre_signed_minus_pre_axis", "Signed vs axis, before"),
               ("factorial_interaction", "Placement × sign"),
               ("pre_signed_minus_pre_affine", "Before vs affine"),
               ("pre_signed_minus_frozen", "Before vs frozen"))
ARMS = (("pre_signed", "Signed, before"), ("post_signed", "Signed, after"),
        ("pre_affine", "Affine, before"))
STATIONS = (("46014", "Point Arena"), ("46028", "Cape San Martin"), ("46011", "Santa Maria"))


def main():
    summary = json.loads((RESULTS / "unseen_confirmation.json").read_text(encoding="utf-8"))["adjudication"]
    with np.load(RESULTS / "unseen_confirmation_scores.npz") as archive:
        station_labels = archive["station"]
        frozen = archive["wall_time__frozen"].mean(axis=0)
        station_gains = {arm: {station: float((frozen - archive[f"wall_time__{arm}"].mean(axis=0))
                                              [station_labels == station].mean() * 1000)
                               for station, _ in STATIONS} for arm, _ in ARMS}
    figure, (paired, locations) = plt.subplots(1, 2, figsize=(9.0, 3.65), gridspec_kw={"width_ratios": [1.25, 1]})
    for budget, label, offset, color, marker in (("updates", "600 updates", -0.13, "#17677c", "o"),
                                                 ("wall_time", "8 optimizer seconds", 0.13, "#955024", "s")):
        for index, (comparison, _) in enumerate(COMPARISONS):
            point = summary[budget]["paired"][comparison]
            mean = point["candidate_minus_reference"] * 1000
            lower, upper = np.asarray(point["two_sided_95"]) * 1000
            paired.errorbar(mean, index + offset, xerr=[[mean - lower], [upper - mean]],
                            color=color, fmt=marker, capsize=2, markersize=4, label=label if index == 0 else None)
    paired.set_title("Placement contrasts on unseen sites", loc="left")
    paired.set_xlabel("Difference in NLL (millinats / coordinate)")
    paired.set_yticks(range(len(COMPARISONS)), [label for _, label in COMPARISONS])
    paired.set_ylim(len(COMPARISONS) - 0.5, -0.5)
    paired.legend(loc="upper center", bbox_to_anchor=(0.5, -0.23), ncol=2, fontsize=8, frameon=False)
    for (arm, label), offset, color, marker in zip(ARMS, (-0.22, 0, 0.22), ("#6b61a0", "#17677c", "#955024"),
                                                   ("D", "o", "s")):
        for index, (station, _) in enumerate(STATIONS):
            locations.scatter(station_gains[arm][station], index + offset, c=color, marker=marker, s=22,
                              label=label if index == 0 else None)
    locations.set_title("Gain over frozen after eight seconds", loc="left")
    locations.set_xlabel("NLL gain (millinats / coordinate)")
    locations.set_yticks(range(len(STATIONS)), [label for _, label in STATIONS])
    locations.set_ylim(len(STATIONS) - 0.5, -0.5)
    locations.legend(loc="upper center", bbox_to_anchor=(0.5, -0.23), ncol=2, fontsize=8, frameon=False)
    for axis in (paired, locations):
        axis.spines[["top", "right"]].set_visible(False)
        axis.axvline(0, color="#899499", lw=1, linestyle="--")
        axis.grid(axis="x", color="#e1e4e6")
        axis.set_axisbelow(True)
    figure.tight_layout(w_pad=2.2)
    figure.savefig(OUTPUT, bbox_inches="tight")


if __name__ == "__main__":
    main()
