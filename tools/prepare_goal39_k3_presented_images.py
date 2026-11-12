"""Preserve the exact 420 K3 source_0 TRAIN JPEGs from ETH-animal v32."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path, PurePosixPath
import re

from tools import prepare_goal39_k4_presented_images as shared


RESULT = shared.WORK / "pooled_human_fit_20261112_v39/k3_presented_images_01"
CASE = shared.WORK / "iterative_human_fit/20261031t201300z/frozen_case_analysis_3class/verified/comparison.json"
CASE_SHA256 = "94123d98c5f6323ec1e4bee26fe733df4717e021dc6ca8a9e948c9e4399410ad"
SAMPLE_SHA256 = "bd7c66e5f9b319a3282978cacdfdf43e199ebe3722de616437639d55b235abe4"
PREFIX = PurePosixPath("3-class_sim/3-class_sim/test_noisy")
CLASSES = ("cow", "dog", "horse")
NOISE = (.68, .74, .8, .86, .92)


def selection(output):
    case_ref, protocol_ref = shared.bind(CASE), shared.bind(shared.PROTOCOL)
    shared.require(case_ref["sha256"] == CASE_SHA256 and protocol_ref["sha256"] == shared.PROTOCOL_SHA256,
                   "Exact original source-fold and frozen-case manifests required")
    spec = shared.read(CASE)["splits"]["test_noisy"]
    sample_ref = shared.bind(spec["samples_path"])
    shared.require(sample_ref["sha256"] == spec["samples_sha256"] == SAMPLE_SHA256 and spec["n"] == 540,
                   "Exact presented stimulus manifest required")
    protocol = shared.read(shared.PROTOCOL)["tasks"]["3class"]
    scope = protocol["folds"]["source"][0]
    train, held = set(scope["train_ids"]), set(scope["validation_ids"])
    shared.require(protocol["classes"] == list(CLASSES) and len(train) == 84 and not train & held
                   and scope["train_rows"] == 8400, "Source_0 TRAIN partition differs")
    rows, profiles = [], defaultdict(set)
    samples = shared.read(spec["samples_path"])
    shared.require(len(samples) == 540 and [r["row_index"] for r in samples] == list(range(540)),
                   "Exact original stimulus index order required")
    for sample in samples:
        source = sample["source_id"]
        if source not in train:
            continue
        stimulus = sample["input"]
        name = PurePosixPath(stimulus["relative_path"])
        label, level = sample["label"], sample["noise_level"]
        shared.require(stimulus["kind"] == "original_TEST_file" and sample["split"] == "test_noisy"
                       and label in range(len(CLASSES)) and len(name.parts) == 2
                       and name.parts[0] == CLASSES[label] and name.suffix == ".jpg"
                       and not {"..", "."}.intersection(name.parts) and level in NOISE
                       and re.fullmatch(r"[0-9a-f]{64}", stimulus["image_sha256"]),
                       "Invalid original JPEG specification")
        target = output / "images" / name.parent.name / name.name
        rows.append(dict(index=sample["row_index"], source_id=source, label=label, noise_level=level,
                         path=str(target), sha256=stimulus["image_sha256"],
                         relative_path=(PREFIX / name).as_posix()))
        profiles[source].add((label, level))
    cells = Counter((r["label"], r["noise_level"]) for r in rows)
    shared.require(len(rows) == len({r["index"] for r in rows}) == len({r["relative_path"] for r in rows}) == 420
                   and set(profiles) == train
                   and all({level for _, level in pairs} == set(NOISE) and len({c for c, _ in pairs}) == 1
                           for pairs in profiles.values())
                   and cells == Counter({(k, n): 28 for k in range(3) for n in NOISE}),
                   "Missing or duplicated source_0 ownTRAIN stimuli")
    return rows, dict(sample_manifest=sample_ref, case_manifest=case_ref, protocol=protocol_ref)


def run(output):
    output = output.resolve()
    shared.require(output == RESULT.resolve(), "Choose the registered Goal39 K3 image archive path")
    rows, provenance = selection(output)
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "manifest.json"
    if destination.exists():
        data = shared.read(destination)
        shared.require(data["schema"] == "goal39_k3_presented_images_v1" and data["rows"] == rows
                       and all(shared.digest(r["path"]) == r["sha256"] for r in rows),
                       "Existing K3 archive differs")
        return data
    dataset = f"{shared.OWNER}/{shared.SLUG}"
    shared.preserve(output / "selection.json", dict(schema="goal39_k3_JPEG_selection_v1", rows=rows,
                    dataset=dataset, version=shared.VERSION, raw_human_data_read=False, **provenance))
    reused = shared.local_reuse(rows)
    pending = [row for row in rows if not Path(row["path"]).exists()]
    print(f"Exact local JPEGs reused: {reused}. Official version-32 members required: {len(pending)}.", flush=True)
    network = shared.download(pending) if pending else {}
    shared.require(all(shared.digest(row["path"]) == row["sha256"] for row in rows),
                   "Final JPEG SHA verification failed")
    result = dict(schema="goal39_k3_presented_images_v1", status="original_JPEGs_verified",
                  dataset=dataset, version=shared.VERSION, rows=rows, images=len(rows),
                  selected_scope="source_0 ownTRAIN K3 exact original presented JPEGs",
                  raw_human_data_read=False, held_human_outcomes_read=False,
                  source=shared.bind(__file__), downloader=shared.bind(shared.__file__), local_reused=reused,
                  official_members_fetched=len(pending),
                  storage_bytes=sum(Path(row["path"]).stat().st_size for row in rows),
                  **provenance, **network)
    shared.preserve(destination, result)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULT)
    args = parser.parse_args()
    finished = run(args.output)
    print(json.dumps({k: finished[k] for k in ("status", "images", "local_reused",
                                               "official_members_fetched", "storage_bytes")}))
