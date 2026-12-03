import json

import matplotlib.pyplot as plt
import numpy as np

from experiments import noaa_coherent_prospective_release as release


ROOT = release.RESULT.parent
OUTPUT = ROOT.parent.parent / "plots" / "noaa_coherent_prospective.pdf"
COMPARISONS = (("pre_detail_only_minus_post_detail_only", "Detail after whitening"),
               ("pre_detail_only_minus_pre_affine", "Physical affine"),
               ("pre_detail_only_minus_pre_detail_local", "Physical detail, local"),
               ("pre_detail_only_minus_pre_window_phase", "Physical phase window"),
               ("pre_detail_only_minus_post_monomial", "Residual monomial"),
               ("pre_detail_only_minus_frozen", "Frozen flow"))
ARMS = (("pre_detail_only", "Physical detail"),
        ("pre_affine", "Physical affine"),
        ("pre_window_phase", "Physical phase window"),
        ("post_monomial", "Residual monomial"))
LABELS = ("St Georges", "Stonewall Bank", "West Santa Barbara")


def main():
    summary = json.loads(release.RESULT.read_text(encoding="utf-8"))["adjudication"]
    with np.load(release.SCORES) as scores:
        station = scores["station"]
        frozen = scores["wall_time__frozen"].mean(axis=0)
        station_gains = {arm: {location: float((frozen - scores[f"wall_time__{arm}"].mean(axis=0))
                                               [station == location].mean() * 1000)
                               for location in release.STATIONS} for arm, _ in ARMS}
    figure, (paired, locations) = plt.subplots(1, 2, figsize=(9.0, 3.8), gridspec_kw={"width_ratios": [1.32, 1.0]})
    for budget, label, offset, color, marker in (("updates", "600 updates", -0.13, "#17677c", "o"),
                                                 ("wall_time", "8 optimizer seconds", 0.13, "#955024", "s")):
        for index, (comparison, _) in enumerate(COMPARISONS):
            point = summary[budget]["paired"][comparison]
            mean = point["candidate_minus_reference"] * 1000
            lower, upper = np.asarray(point["two_sided_95"]) * 1000
            paired.errorbar(mean, index + offset, xerr=[[mean - lower], [upper - mean]],
                            color=color, fmt=marker, capsize=2, markersize=4, label=label if index == 0 else None)
    paired.set_title("Held contrasts for physical detail", loc="left")
    paired.set_xlabel("Difference in NLL (millinats / coordinate)")
    paired.set_yticks(range(len(COMPARISONS)), [label for _, label in COMPARISONS])
    paired.set_ylim(len(COMPARISONS) - 0.5, -0.5)
    paired.legend(loc="upper center", bbox_to_anchor=(0.5, -0.23), ncol=2, fontsize=8, frameon=False)
    for (arm, label), offset, color, marker in zip(ARMS, (-0.24, -0.08, 0.08, 0.24),
                                                   ("#17677c", "#955024", "#7056a7", "#517344"), ("o", "D", "s", "^")):
        for index, site in enumerate(release.STATIONS):
            locations.scatter(station_gains[arm][site], index + offset, c=color, marker=marker, s=22,
                              label=label if index == 0 else None)
    locations.set_title("Gain over frozen after eight seconds", loc="left")
    locations.set_xlabel("NLL gain (millinats / coordinate)")
    locations.set_yticks(range(len(LABELS)), LABELS)
    locations.set_ylim(len(LABELS) - 0.55, -0.55)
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
