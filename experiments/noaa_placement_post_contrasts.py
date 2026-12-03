import hashlib
import json

import numpy as np

from experiments import noaa_monomial_placement_release as release
from experiments.noaa_ndbc_confirmation import _intervals


ROOT = release.RESULT.parent
OUTPUT = ROOT / "exploratory_postchart_contrasts.json"


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    held = json.loads(release.RESULT.read_text(encoding="utf-8"))
    checksum = hashlib.sha256(release.SCORES.read_bytes()).hexdigest()
    if checksum != held["score_archive_sha256"]:
        raise ValueError("the archived physical losses changed")
    output = {"scope": "exploratory comparisons after the preregistered prechart test", "score_archive_sha256": checksum}
    with np.load(release.SCORES) as scores:
        station = scores["station"]
        utc = scores["utc"].astype("datetime64[M]")
        indices = (utc - np.datetime64("2022-01", "M")).astype(int)
        sizes = np.bincount(indices, minlength=48)
        draws = np.random.default_rng(release.BOOTSTRAP_SEED).integers(48, size=(10000, 48))
        for budget in ("updates", "wall_time"):
            output[budget] = {}
            for name in ("frozen", "pre_affine"):
                delta = (scores[f"{budget}__post_signed"] - scores[f"{budget}__{name}"]).mean(axis=0)
                result = _intervals(delta, indices, sizes, draws)
                result["by_station"] = {key: float(delta[station == key].mean()) for key in release.STATIONS}
                output[budget][f"post_signed_minus_{name}"] = result
    OUTPUT.write_text(json.dumps(output, allow_nan=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
