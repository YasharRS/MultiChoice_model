"""Read the existing R10 manifests and keep comparison outputs separate."""

import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PUB = HERE.parent / "r10"


def prepare_output(out, assets, human_data):
    out = out.resolve()
    for base in [ROOT, assets, human_data]:
        if base is not None and out.is_relative_to(base.resolve()):
            raise ValueError("Choose an output directory outside the checkout and inputs")
    out.mkdir(parents=True, exist_ok=False)
    return out


def check_inputs(assets):
    """Verify the pinned code, aggregate references and native GPU data."""
    for anchor, manifest in [(ROOT, "source_sha256.json"), (assets, "artifact_sha256.json")]:
        for name, expected in json.loads((PUB / manifest).read_bytes()).items():
            with (anchor / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"R10 hash mismatch for {name}")


def paths_digest(paths):
    """Hash signed 32-bit little-endian triples, independent of NPZ headers."""
    return hashlib.sha256(paths.astype("<i4", copy=False).tobytes(order="C")).hexdigest()


def writecsv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def writejson(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
