import hashlib
import json

import numpy as np

from experiments import noaa_coherent_prospective_release as release
from experiments.noaa_ndbc_confirmation import _intervals


OUTPUT = release.RESULT.parent / "exploratory_phase_contrasts.json"
REFERENCES = ("pre_affine", "post_monomial", "post_detail_only", "frozen")


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    metadata = json.loads(release.RESULT.read_text(encoding="utf-8"))
    checksum = hashlib.sha256(release.SCORES.read_bytes()).hexdigest()
    if checksum != metadata["score_archive_sha256"]:
        raise ValueError("the primary score archive changed")
    result = {"scope": "descriptive comparisons for an already registered secondary arm",
              "score_archive_sha256": checksum}
    with np.load(release.SCORES) as scores:
        month = (scores["utc"].astype("datetime64[M]") - np.datetime64("2022-01", "M")).astype(int)
        sizes = np.bincount(month, minlength=48)
        draws = np.random.default_rng(release.BOOTSTRAP_SEED).integers(48, size=(release.BOOTSTRAP_DRAWS, 48))
        station = scores["station"]
        for budget in ("updates", "wall_time"):
            result[budget] = {}
            for name in REFERENCES:
                delta = (scores[f"{budget}__pre_window_phase"] - scores[f"{budget}__{name}"]).mean(axis=0)
                site = {s: float(delta[station == s].mean()) for s in release.STATIONS}
                balanced, support = release.equal_site_interval(delta, month, station, draws)
                result[budget][name] = _intervals(delta, month, sizes, draws) | {
                    "by_station": site, "equal_site_mean": float(np.mean(list(site.values()))),
                    "equal_site_interval": balanced, "equal_site_bootstrap_draws": support,
                }
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
