"""Reproduce compatibility of archived native controls for the column-joint pilot.

Run from Multichoice_model with work/vision_runtime/Scripts/python.exe. Only
read registered plans, frozen model evidence, and archived model endpoints.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

REPO = Path.cwd().resolve()
WORK = REPO.parent / "work"
sys.path.insert(0, str(REPO))

from behavioral.research.column_joint import EvidenceCapsule, transform
from bridge.class_column_capsule import ClassColumnEvidenceCapsule
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from bridge.input_compression_capsule import InputCompressionCapsule
from decision.synaptic_precision import SynapticCircuit

DIST = REPO / "dist/kaggle_parallel_vision"
BANKS = WORK / "kaggle_parallel_vision"
JOINT = "column-joint-20261106t160106z"
K3_CENTER = "goal35-class-column-20261105t113200z"
K4_CONTRAST = "20261031t201300z-input-cmp-20261102t014756z"
VISUAL_REFERENCE = "20261031t201300z-current-r10-20261101t213001z"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def binding(path):
    path = Path(path).resolve()
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path), "sha256": digest}


def normalized_circuit(circuit):
    derived = {"w_minus", "effective_w_minus", "effective_w_plus"}
    return SynapticCircuit(**{k: v for k, v in circuit.items() if k not in derived}).to_dict()


def load_capsule(job, task, capsule_type):
    manifest = Path(job["evidence_origin_manifest"])
    return capsule_type(
        manifest.parent,
        job["evidence_capsule"]["manifest_sha256"],
        task,
        job["expected_checkpoint_sha256"][task],
    )


def compatible_rows(endpoint, job, items, repeats, archived_setting, archived_refs):
    plan = job["native_plan"]
    decision = job["decision_readout"]
    expected = {(i, repeat) for i in items for repeat in repeats}
    seen = set()
    with endpoint.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = (row["index"], row["repeat"])
            if key not in expected:
                continue
            require(key not in seen, "Duplicate archived path")
            item = items[row["index"]]
            fields = ("split", "index", "source_id", "label", "noise_level")
            require(all(row[field] == item[field] for field in fields), "Stimulus identity changed")
            expected_slot = (item["expected_slot"] + row["repeat"]) % plan["batch_size"]
            require(row["slot"] == row["expected_slot"] == expected_slot, "Native slot changed")
            require(row["native_seed"] == plan["neural_seed"], "Native seed changed")
            physical = row["physical_native_path"]
            require(
                physical["ref"] in archived_refs
                and physical["version"] == 1
                and physical["batch"] == row["batch"]
                and physical["slot"] == row["slot"]
                and physical["seed"] == row["native_seed"],
                "Archived physical path differs",
            )
            require(row["setting"] == archived_setting, "Archived setting differs")
            for archived, locked in (
                ("threshold_hz", "threshold_hz"),
                ("readout_gate_fraction", "gate_fraction"),
                ("readout_rule", "rule"),
                ("readout_dwell_ms", "dwell_ms"),
                ("readout_margin_hz", "margin_hz"),
            ):
                require(row[archived] == decision[locked], "Locked readout differs")
            seen.add(key)
    require(seen == expected, "Incomplete archived comparison subset")
    return {"aligned_rows": len(seen), "repeats": list(repeats), "repeat0_rows": len(items)}


def audit(task, role, joint_job, archived_run, archived_job, entry, bank_path, endpoint):
    plan = joint_job["native_plan"]
    require(plan["coverage"]["native_repeats_per_image"] == 1, "Pilot scope differs")
    items = {
        item["index"]: item
        for batch in plan["batches"] if batch["phase"] == "column_joint_actual_image_R1"
        for item in batch["items"] if item is not None
    }
    require(set(items) == set(plan["coverage"]["image_indices"]), "Pilot indices differ")
    cap = load_capsule(joint_job, task, EvidenceCapsule)
    parent = cap.manifest["parent"]
    old_setting = entry.get("candidate")
    if old_setting is None:
        (old_setting,) = archived_job["native_plan"]["candidates"]
    if role == "K3 neutral center":
        archived = load_capsule(archived_job, task, ClassColumnEvidenceCapsule)
        case = archived.point_cases["center"]
        require(archived.manifest["parent"] == parent, "K3 archived t11 parent differs")
        require(archived.point_parameters["center"] == {"u_cow": 0.0, "u_dog": 0.0}, "Center changed")
        effective_contrast, repeats = 0.25, range(3)
    else:
        case = "causal-kernel"
        archived = load_capsule(archived_job, task, FrozenCaseEvidenceCapsule)
        require(
            archived_job["evidence_capsule"]["manifest_sha256"] == parent["manifest_sha256"]
            and old_setting["mapping_sha256"] == parent["mapping_sha256"],
            "K4 protected visual evidence identity differs",
        )
        if role == "K4 fixed connector contrast boundary":
            require(old_setting["input_compression"] == {"contrast_fraction": 0.5, "gain_fraction": 1.0}, "Compression changed")
            archived = InputCompressionCapsule(archived, old_setting)
            effective_contrast, repeats = 0.5, range(1)
        else:
            require(old_setting["contrast"] == 1.0, "Visual reference contrast changed")
            effective_contrast, repeats = 1.0, range(10)
    gain = {"3class": 16.0, "4class": 8.0}[task]
    require(old_setting["gain"] == gain and old_setting["window_ms"] == 1000.0, "Gain or window differs")
    require(normalized_circuit(old_setting["circuit"]) == parent["circuit"], "Physical circuit differs")
    parameters = {f"u{i}": 0.0 for i in range(int(task[0]) - 1)}
    parameters.update(log2_gain=0.0, contrast=effective_contrast)
    gain_hz = cap.gain_hz(parent["case"], gain)
    require(gain_hz == archived.gain_hz(case, gain), "Static Hz scale differs")
    for item in items.values():
        old_evidence = archived.evidence(case, item)
        new_evidence = transform(cap.base.evidence(parent["case"], item), parameters)
        require(np.array_equal(old_evidence, new_evidence), "Archived sensory array differs")
    require(binding(endpoint)["sha256"] == entry["endpoint_sha256"], "Verified native endpoint bytes changed")
    old_manifest = DIST / archived_run / "jobs_manifest.json"
    archived_refs = {j["kernel_slug"] for j in read(old_manifest)["jobs"] if j["tasks"] == [task]}
    return {
        "role": role,
        "task": task,
        "scope": "source_0 TRAIN pilot only",
        "archived_job_manifest": binding(old_manifest),
        "archived_bank": binding(bank_path),
        "archived_endpoint": binding(endpoint),
        "joint_capsule": binding(joint_job["evidence_origin_manifest"]),
        "archived_capsule": binding(archived_job["evidence_origin_manifest"]),
        "parent_mapping_sha256": parent["mapping_sha256"],
        "archived_mapping_sha256": old_setting["mapping_sha256"],
        "physical_circuit": parent["circuit"],
        "gain_multiplier": gain,
        "gain_hz": gain_hz,
        "effective_contrast": effective_contrast,
        "input_parameters": parameters,
        "ordered_evidence_bit_exact": len(items),
        "native_seed": plan["neural_seed"],
        "locked_readout": joint_job["decision_readout"],
        **compatible_rows(endpoint, joint_job, items, repeats, old_setting, archived_refs),
    }


def main(output):
    manifest = DIST / JOINT / "jobs_manifest.json"
    joint = {job["native_plan"]["task"]: job for job in read(manifest)["jobs"]}
    results = []
    for task, role, run, folder, match in (
        ("3class", "K3 neutral center", K3_CENTER, "verified_native_20261106_01", "center"),
        ("4class", "K4 fixed connector contrast boundary", K4_CONTRAST, "verified_01", "ic-g1-c0.5"),
        ("4class", "K4 unchanged visual reference", VISUAL_REFERENCE, "verified_01", "case-baseline"),
    ):
        bank_path = BANKS / run / folder / "comparison.json"
        bank = read(bank_path)
        require(bank["status"] == "verified", "Only independently verified banks are reusable")
        jobs = read(DIST / run / "jobs_manifest.json")["jobs"]
        if role == "K3 neutral center":
            job = next(j for j in jobs if j["tasks"] == [task])
            entry = next(e for e in bank["candidates"] if e.get("point_name") == match)
        elif role == "K4 fixed connector contrast boundary":
            job = next(j for j in jobs if any(c["id"] == match for c in j["native_plan"]["candidates"]))
            entry = next(e for e in bank["candidates"] if e["candidate"]["id"] == match)
        else:
            job = next(j for j in jobs if j["tasks"] == [task])
            entry = next(e for e in bank["jobs"] if e["task"] == task)
        results.append(audit(task, role, joint[task], run, job, entry, bank_path, Path(entry["endpoint_path"])))
    report = {
        "schema": "archived_matched_control_parity_v1",
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "joint_jobs_manifest": binding(manifest),
        "reproducer": binding(__file__),
        "controls": results,
        "human_data_files_read": False,
        "held_human_outcomes_used": False,
        "new_native_paths": 0,
        "new_fits": 0,
        "scope_note": "Archived control paths only. Repeat zero aligns to the R1 screen. Repeats 1 onward are compatible with the rotated slot policy, but require like-for-like native candidate repeats. Existing joint trial IDs and protected references are unchanged. No old nonzero K3 postcontrast point is equivalent to the new precontrast operator.",
    }
    with Path(output).open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    for control in results:
        print(control["role"], control["ordered_evidence_bit_exact"], control["aligned_rows"])


if __name__ == "__main__":
    main(sys.argv[1])
