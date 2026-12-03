import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from experiments import cross_site_prsa_data as study


def release_scope():
    return {
        "archive_sha256": study.SOURCE_SHA256,
        "lengths": list(study.LENGTHS),
        "prospective_partitions": {name: [start, end, list(sites)] for name, (start, end, sites) in study.RESERVE_PARTS.items()},
    }


def verify_release_inputs(verify_lock, receipt):
    if not callable(verify_lock):
        raise PermissionError("a study-lock verifier is required before opening prospective rows")
    locked = verify_lock()
    scope = release_scope()
    if not isinstance(locked, dict) or any(locked.get(key) != value for key, value in scope.items()):
        raise PermissionError("the verified lock does not authorize exactly this prospective scope")
    manifest_bytes = Path(receipt).read_bytes()
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    if locked.get("eligibility_sha256") != manifest_sha256:
        raise ValueError("the eligibility receipt differs from the verified lock")
    manifest = json.loads(manifest_bytes)
    if manifest["archive"]["outer_sha256"] != scope["archive_sha256"] or manifest["prospective_partitions"] != scope["prospective_partitions"]:
        raise ValueError("the locked eligibility receipt describes a different archive or cohort")
    return manifest, manifest_sha256


def future_lines(stream, site, expected_future_sha256):
    start = study.hour_index(study.RESERVE_START)
    rows = [(index, line) for index, line in study.labeled_lines(stream, site) if index >= start]
    digest = hashlib.sha256()
    for _, line in rows:
        digest.update(line)
    observed = digest.hexdigest()
    if expected_future_sha256 is not None and observed != expected_future_sha256:
        raise ValueError(f"{site}: future raw lines differ from the eligibility hashes")
    return rows, observed


def load_prospective(*, verify_lock, length, cache=study.CACHE, receipt=study.OUTPUT):
    if length not in study.LENGTHS:
        raise ValueError("use a registered prospective length")
    manifest, receipt_sha = verify_release_inputs(verify_lock, receipt)
    payload = study.verified_archive(cache)
    with ZipFile(io.BytesIO(payload)) as outer:
        nested_payload = outer.read(study.INNER_ARCHIVE)
    nested_digest = hashlib.sha256(nested_payload).hexdigest()
    if nested_digest != manifest["archive"]["nested_sha256"]:
        raise ValueError("the nested official archive differs from the eligibility receipt")
    raw, present, receipts = {}, {}, {}
    with ZipFile(io.BytesIO(nested_payload)) as inner:
        for site in sorted({s for _, _, group in study.RESERVE_PARTS.values() for s in group}):
            entry = manifest["members"][site]
            member = inner.getinfo(entry["member"])
            if member.CRC != int(entry["crc32"], 16) or member.file_size != entry["bytes"]:
                raise ValueError(f"{site}: prospective payload does not match the recorded central directory")
            with inner.open(member) as source:
                expected = manifest["routing"][site].get("future_raw_line_sha256")
                lines, digest = future_lines(source, site, expected)
            last = study.hour_index(study.END)
            raw[site] = np.full((last, len(study.CHANNELS)), np.nan, dtype=np.float64)
            present[site] = np.zeros(last, dtype=bool)
            for index, line in lines:
                raw[site][index] = study.decode_concentrations(line, site)
                present[site][index] = True
            receipts[site] = {"future_rows": len(lines), "future_raw_line_sha256": digest,
                              "hash_matches_prelock_routing": expected is not None}
    windows, eligibility = {}, {}
    for name, (start, end, sites) in study.RESERVE_PARTS.items():
        windows[name], eligibility[name] = study.collect_windows(raw, present, start, end, sites, length)
    overlaps = np.intersect1d(windows["future_seen"]["start"], windows["future_unseen"]["start"])
    return windows, {"eligibility_sha256": receipt_sha, "archive_sha256": study.SOURCE_SHA256,
                     "nested_sha256": nested_digest, "window_length": length, "site_raw_lines": receipts,
                     "eligibility": eligibility, "same_period_common_start_count": len(overlaps)}
