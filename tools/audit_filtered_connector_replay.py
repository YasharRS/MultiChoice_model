"""Identify reproducible connector inputs before changing the shared weights."""
from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_checked(pin):
    path = Path(pin["path"])
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != pin["sha256"]:
        raise ValueError(f"Input no longer matches its research record: {path}")
    return path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def replay(model, feature_plan):
    task = model["task"]
    geometry = (180 * int(task[0]), 30, int(task[0]))
    features = read_json(feature_plan)["features"]
    phi_path = read_checked(features["phi"])
    basis = read_checked(features["fixed_visual_mapping"])
    if features["fixed_visual_mapping"]["sha256"] != model["visual_RFF_package"]["sha256"]:
        raise ValueError(f"{task}: feature basis differs from the current input")
    raw_weights = np.load(read_checked(model["actual_head"]), allow_pickle=False)
    if isinstance(raw_weights, np.lib.npyio.NpzFile):
        with raw_weights:
            weights = raw_weights["weights"]
    else:
        weights = raw_weights
    with ZipFile(read_checked(model["capsule"])) as archive:
        manifest = json.loads(archive.read("final_wang_frozen_inputs/manifest.json"))
        paired_plan = json.loads(archive.read("paired_plan.json"))
        sensory = archive.read("final_wang_frozen_inputs/evidence.npz")
    if (manifest["mapping_sha256"] != model["actual_head"]["sha256"]
            or manifest["checkpoint_sha256"] != model["checkpoint_sha256"]
            or sha(sensory) != manifest["evidence_sha256"]
            or sha(sensory) != model["frozen_evidence_sha256"]):
        raise ValueError(f"{task}: current capsule does not pin this head and evidence")
    with np.load(BytesIO(sensory), allow_pickle=False) as data:
        stored = data["input_evidence"]
        indices = data["index"]
        gain_hz = float(data["gain_hz"])
    if not np.array_equal(indices, np.arange(geometry[0])):
        raise ValueError(f"{task}: stored evidence indices are incomplete")
    first = paired_plan["repeats"][0]
    groups = [batch["items"] if isinstance(batch, dict) else batch for batch in first["batches"]]
    rows = [row for group in groups for row in group if row is not None]
    rows.sort(key=lambda row: row["index"])
    fields = ("source_id", "label", "noise_level")
    samples = features["samples"]
    if (first["repeat"] != 0 or [row["index"] for row in rows] != indices.tolist()
            or len(samples) != geometry[0]
            or any(any(row[key] != sample[key] for key in fields) for row, sample in zip(rows, samples))):
        raise ValueError(f"{task}: feature image labels or ordering differ from the physical plan")
    phi = np.load(phi_path, allow_pickle=False, mmap_mode="r")
    if (phi.shape != (*geometry[:2], 256) or weights.shape != (256, geometry[-1])
            or stored.shape != geometry or any(x.dtype != np.float64 for x in (phi, weights, stored))):
        raise ValueError(f"{task}: expected the frozen float64 arrays in original geometry")
    with threadpool_limits(limits=1):
        projected = np.maximum(phi @ weights, 0.0)
    contrast = model["contrast"]
    replayed = projected if contrast == 1.0 else (
        contrast * projected + (1.0 - contrast) * projected.mean(axis=-1, keepdims=True))
    difference = float(np.max(np.abs(replayed - stored)))
    exact = np.array_equal(replayed, stored)
    if (not np.isfinite(difference) or difference > 1e-12
            or not np.isclose(gain_hz, 40.0 * model["gain"] / model["static_q95"], rtol=1e-14, atol=0.0)):
        raise ValueError(f"{task}: current rates do not replay")
    return dict(task=task, images=geometry[0], bins=geometry[1], classes=geometry[2],
                feature_plan=dict(path=str(feature_plan.resolve()), sha256=sha(feature_plan.read_bytes())),
                feature_array=features["phi"], head=model["actual_head"],
                basis=dict(path=str(basis), sha256=model["visual_RFF_package"]["sha256"]),
                capsule=model["capsule"], original_evidence_sha256=sha(sensory),
                all_source_label_noise_keys_match=True, maximum_absolute_difference=difference,
                byte_equal_array=bool(exact), gain_hz=gain_hz, contrast=contrast,
                static_q95=model["static_q95"], new_weights=False, new_native_paths=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lineage", type=Path, required=True)
    parser.add_argument("--feature-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    rows = [replay(model, args.feature_root/model["task"]/"worker_plan.json")
            for model in read_json(args.lineage)["tasks"]]
    report = dict(schema="filtered_connector_replay_for_shared_weight_changes_v1",
                  lineage=dict(path=str(args.lineage.resolve()), sha256=sha(args.lineage.read_bytes())),
                  tasks=rows, status="verified", source_sha256=sha(Path(__file__).read_bytes()),
                  physical_reference_arrays_replaced=False, human_rows_read=False, new_fits=0, new_native_paths=0)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    for row in rows:
        print(row["task"], row["images"], row["maximum_absolute_difference"])


if __name__ == "__main__":
    main()
