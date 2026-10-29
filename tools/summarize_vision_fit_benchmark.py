"""Verify a downloaded diagnostic inventory and summarize bounded fitting tests.

Reads opaque artifacts through their inventory mapping, never loads model files.
This diagnostic is not the full noise/CV evaluation and does not select a model
using held-out test scores. Invalid or unproven fits never receive an accuracy.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re


CHECKPOINT = "62d5b9ba66ed2aeee618247a32ed1d31f5d2fa3d7eb3e0b3a2e897d987178be7"
SOURCE = "5ec51704e6bc393c5830b7ec3970a38490b126f6933ff1417aba942a0139029c"
CLASSES = ["car", "cow", "cup", "pear"]
REPRESENTATIONS = ("temporal_potentials", "temporal_event_counts")
COUNTS = {"train_clean": 1496, "test_clean": 144, "test_noisy": 720}
TERMINAL = {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"}
RAW_LR = "reference_raw_l2_logistic_ovr_C1_regularized_bias"
SCALED_LR = "ALTERNATIVE_train_standardized_l2_logistic_ovr_C1_regularized_bias"
SVM = "train_standardized_l2_squared_hinge_ovr_C2.4_regularized_bias"


def _json(path):
    path = Path(path)
    if path.stat().st_size > 32 * 1024**2:
        raise ValueError("Diagnostic JSON exceeds the size limit")
    def unique(pairs):
        result = {}
        for name, value in pairs:
            if name in result:
                raise ValueError("Duplicate JSON field")
            result[name] = value
        return result
    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError("Non-finite JSON")))


def _hash(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def _number(value, *, minimum=0, maximum=None):
    return (isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
            and value >= minimum and (maximum is None or value <= maximum))


def _canonical(name):
    if not isinstance(name, str):
        raise ValueError("Artifact name must be text")
    normalized = name.replace("\\", "/")
    parts = normalized.split("/")
    if not normalized or normalized.startswith("/") or any(part in ("", ".", "..") or ":" in part for part in parts):
        raise ValueError("Unsafe canonical artifact path")
    return normalized


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


class ArtifactIndex:
    """Validate paths and bytes independently of shortened download filenames."""
    def __init__(self, inventory):
        self.inventory = inventory
        self.files = {}
        root = Path(inventory["local_directory"]).resolve()
        for item in inventory.get("files", []):
            name = _canonical(item["name"])
            if name in self.files:
                raise ValueError("Duplicate canonical artifact name")
            if item.get("backup_status") not in {"downloaded", "verified"}:
                raise ValueError("An artifact has no verified downloaded copy: " + name)
            path = Path(item["local_path"]).resolve()
            if root not in path.parents or not path.is_file():
                raise ValueError("Artifact path is unavailable or outside its backup directory")
            digest = item.get("sha256")
            if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest) or _hash(path) != digest:
                raise ValueError("Artifact SHA256 does not match: " + name)
            size = item.get("downloaded_bytes")
            if not isinstance(size, int) or isinstance(size, bool) or path.stat().st_size != size:
                raise ValueError("Artifact byte count does not match: " + name)
            self.files[name] = {"path": path, "sha256": digest, "bytes": size}

    def find(self, suffix):
        suffix = _canonical(suffix)
        matches = [name for name in self.files if name == suffix or name.endswith("/" + suffix)]
        if len(matches) != 1:
            raise ValueError("Expected exactly one artifact: " + suffix)
        return self.files[matches[0]]

    def read(self, suffix):
        return _json(self.find(suffix)["path"])


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _provenance(inventory, index):
    _require(inventory.get("schema") == "vision_artifact_inventory_v1", "Unsupported inventory schema")
    _require(inventory.get("session_status") in TERMINAL, "Notebook is not terminal")
    _require(inventory.get("backup_complete") is True, "Published output backup is incomplete")
    _require(isinstance(inventory.get("version_number"), int) and not isinstance(inventory["version_number"], bool)
             and inventory["version_number"] > 0,
             "Invalid notebook version")
    ref = inventory.get("ref")
    _require(isinstance(ref, str) and ref.count("/") == 1 and ref.split("/")[0] == inventory.get("account"),
             "Notebook/account binding differs")
    remote = index.read("remote_job_manifest.json")
    identity = index.read("fit_benchmark/feature_identity.json")
    marker = index.read("fit_benchmark/cache/complete.json")
    timing = index.read("fit_benchmark/extraction_timing.json")
    _require(remote.get("kernel_slug") == ref and remote.get("account") == inventory["account"],
             "Remote diagnostic belongs to another notebook")
    _require(remote.get("bundle_sha256") == SOURCE, "Remote scientific source hash differs")
    _require(remote.get("expected_checkpoint_sha256", {}).get("4class") == CHECKPOINT,
             "Remote checkpoint hash differs")
    _require(remote.get("tasks") == ["4class"] and remote.get("profiles") == ["v31_reference"],
             "Remote task or preprocessing differs")
    _require(remote.get("expected_counts", {}).get("4class") == COUNTS, "Remote expected counts differ")
    _require(remote.get("diagnostic") is True and remote.get("status") == "complete",
             "Diagnostic did not finish its benchmark matrix")
    _require(identity.get("task_id") == "4class" and identity.get("class_names") == CLASSES,
             "Feature class mapping differs")
    checkpoint = identity.get("checkpoint", {})
    _require(checkpoint.get("task_id") == "4class" and checkpoint.get("checkpoint_sha256") == CHECKPOINT,
             "Feature checkpoint binding differs")
    preprocessing = identity.get("preprocessing", {})
    _require(preprocessing.get("profile") == "v31_reference" and preprocessing.get("timesteps") == 30
             and preprocessing.get("image_padding_value") == 0 and preprocessing.get("spike_padding_value") == 0,
             "Feature preprocessing differs")
    _require(identity.get("source_bundle_sha256") == SOURCE and identity.get("snn_training") is False
             and identity.get("diagnostic") is True, "Feature diagnostic/source/frozen-weight identity differs")
    manifests = identity.get("manifest", {})
    for split, count in (("train_clean", 1496), ("test_clean", 144)):
        rows = manifests.get(split)
        _require(isinstance(rows, list) and len(rows) == count, "Feature sample count differs: " + split)
        labels = [row.get("label") for row in rows if isinstance(row, dict)]
        _require(len(labels) == count and all(isinstance(label, int) and not isinstance(label, bool) and 0 <= label < 4 for label in labels),
                 "Invalid feature labels: " + split)
        _require(all(labels.count(label) == count // 4 for label in range(4)), "Class counts differ: " + split)
        _require(all(row.get("noise_level") == 0 for row in rows), "Benchmark contains noisy samples")
    identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    _require(marker.get("schema_version") == 2 and marker.get("geometry") == [30, 400, 15, 15],
             "Conv3 geometry differs from 30x400x15x15")
    _require(marker.get("identity") == identity and marker.get("identity_sha256") == identity_hash,
             "Cache identity hash differs")
    _require(isinstance(checkpoint.get("parameter_sha256"), str)
             and re.fullmatch(r"[a-f0-9]{64}", checkpoint["parameter_sha256"])
             and marker.get("parameter_sha256") == checkpoint["parameter_sha256"], "Frozen parameter hash differs")
    required_cache = {f"{representation}_{split}.npy" for representation in REPRESENTATIONS
                      for split in ("train_clean", "test_clean")} | {"samples_train_clean.json", "samples_test_clean.json"}
    _require(required_cache.issubset(marker.get("file_sha256", {})), "Cache file integrity manifest is incomplete")
    for name, digest in marker.get("file_sha256", {}).items():
        _require(index.find("fit_benchmark/cache/" + name)["sha256"] == digest, "Cache file hash differs: " + name)
    _require(timing.get("images") == 1640, "Extraction image count differs")
    for key in ("transform_seconds", "conv3_wall_seconds", "conv3_cuda_event_milliseconds", "extraction_total_seconds"):
        _require(_number(timing.get(key)), "Invalid extraction timing: " + key)
    return dict(task="4class", classes=CLASSES, preprocessing="v31_reference",
        train_samples=1496, test_samples=144, feature_geometry=[30, 400], spatial_geometry=[15, 15],
        checkpoint_sha256=CHECKPOINT, source_bundle_sha256=SOURCE, parameter_sha256=marker["parameter_sha256"],
        weight_history="Historical W_4-class_V1 frozen SNN; not the three-class noise-robust checkpoint",
        remote_status=remote.get("status")), timing, remote


def _candidate_result(value, representation):
    candidate = value.get("candidate", {})
    identifier = candidate.get("id")
    _require(isinstance(identifier, str) and re.fullmatch(r"[A-Za-z0-9_-]+", identifier), "Invalid candidate identifier")
    family = value.get("objective_family")
    _require(family in {RAW_LR, SCALED_LR, SVM}, "Unrecognized optimization objective")
    valid = value.get("status") == "converged" and value.get("valid") is True
    counts, limit = value.get("n_iter"), value.get("max_iter")
    valid = valid and (isinstance(counts, list) and bool(counts) and isinstance(limit, int) and not isinstance(limit, bool)
                       and all(isinstance(n, int) and not isinstance(n, bool) and 0 <= n < limit for n in counts))
    valid = valid and not value.get("convergence_warnings")
    if candidate.get("learner") == "torch_lr":
        gradient, tolerance = value.get("gradient_infinity_norm"), value.get("gradient_absolute_tolerance")
        valid = valid and _number(gradient) and _number(tolerance, minimum=1e-15) and gradient <= tolerance
    valid = bool(valid and _number(value.get("accuracy"), maximum=1) and _number(value.get("train_accuracy"), maximum=1))
    # psutil's first nonblocking cpu_percent() observation is a warm-up value,
    # usually 0.0. It has no measurement interval and must not become a CPU
    # peak for fits that finish before the next ten-second heartbeat.
    cpu = [sample.get("cpu_percent") for sample in value.get("cpu_samples", [])
           if isinstance(sample, dict) and _number(sample.get("elapsed_seconds"), minimum=1)]
    memory = [sample.get("rss_bytes") for sample in value.get("cpu_samples", []) if isinstance(sample, dict)]
    objective = value.get("train_objective", {}).get("total")
    fit_seconds, process_cpu_seconds = value.get("fit_seconds"), value.get("process_cpu_seconds")
    average_cpu = (100 * process_cpu_seconds / fit_seconds
                   if _number(process_cpu_seconds) and _number(fit_seconds, minimum=1e-15) else None)
    return dict(representation=representation, candidate=identifier, objective_family=family,
        objective_scope="different LR regularization after train standardization" if family == SCALED_LR else "same raw reference LR objective" if family == RAW_LR else "same standardized SVM objective",
        status=value.get("status", "unknown"), valid=valid,
        accuracy=value["accuracy"] if valid else None, train_accuracy=value["train_accuracy"] if valid else None,
        fit_seconds=value.get("fit_seconds") if _number(value.get("fit_seconds")) else None,
        wall_seconds=value.get("wall_seconds") if _number(value.get("wall_seconds")) else None,
        process_cpu_seconds=value.get("process_cpu_seconds") if _number(value.get("process_cpu_seconds")) else None,
        cpu_peak_percent=max((v for v in cpu if _number(v)), default=None),
        cpu_average_percent=average_cpu,
        rss_peak_bytes=max((v for v in memory if _number(v)), default=None),
        native_threads=[pool.get("num_threads") for pool in value.get("threadpools_during_fit", []) if isinstance(pool, dict)],
        n_iter=counts, max_iter=limit, convergence_warnings=value.get("convergence_warnings", []),
        train_objective=objective if valid and _number(objective) else None,
        experimental=bool(candidate.get("experimental")),
        gradient_infinity_norm=value.get("gradient_infinity_norm"),
        gradient_absolute_tolerance=value.get("gradient_absolute_tolerance"),
        host_to_device_seconds=value.get("host_to_device_seconds"),
        peak_gpu_allocated_bytes=value.get("peak_gpu_allocated_bytes"),
        binary_subfits=value.get("binary_subfits", []),
        reason=None if valid else "No valid converged accuracy: failed/timed out/unavailable or convergence evidence is insufficient")


def _representation(index, representation):
    report = index.read("fit_benchmark/results/" + representation + "/benchmark.json")
    _require(report.get("schema") == "vision_fit_benchmark_v1" and report.get("status") == "complete",
             "Representation benchmark is incomplete: " + representation)
    _require(report.get("train_samples") == 1496 and report.get("test_samples") == 144
             and report.get("feature_statistics", {}).get("shape") == [1496, 12000],
             "Representation sample count or flattened geometry differs")
    _require(report.get("feature_statistics", {}).get("dtype") == "float64", "Benchmark fit dtype differs")
    stats = report["feature_statistics"]
    _require(_number(stats.get("density"), maximum=1) and isinstance(stats.get("zero_columns"), int)
             and not isinstance(stats["zero_columns"], bool) and 0 <= stats["zero_columns"] <= 12000,
             "Invalid feature density/zero-column statistics")
    for name in ("train_x.npy", "train_y.npy", "test_x.npy", "test_y.npy"):
        digest = report.get("files", {}).get(name)
        _require(index.find("fit_benchmark/data/" + representation + "/" + name)["sha256"] == digest,
                 "Benchmark data hash differs: " + representation + "/" + name)
    results = [_candidate_result(item, representation) for item in report.get("results", [])]
    ids = [item["candidate"] for item in results]
    _require(ids and len(ids) == len(set(ids)) and ids == report.get("candidate_order"), "Candidate results/order differ")
    candidates = {item["candidate"]: item for item in results}
    comparisons = []
    for item in report.get("comparisons", []):
        first, second = candidates.get(item.get("first")), candidates.get(item.get("second"))
        if not first or not second or not first["valid"] or not second["valid"]:
            continue
        if first["objective_family"] != second["objective_family"] or item.get("objective_family") != first["objective_family"]:
            continue
        keys = ("train_prediction_agreement", "test_prediction_agreement", "max_abs_train_score_delta", "objective_relative_delta")
        if not all(_number(item.get(key), maximum=1 if key.endswith("agreement") else None) for key in keys):
            continue
        comparisons.append({key: item[key] for key in ("first", "second", "objective_family", *keys)})
    return dict(representation=representation, feature_statistics=report["feature_statistics"],
                timeout_seconds=report.get("timeout_seconds"), results=results, comparisons=comparisons)


def summarize_inventory(inventory_path, output_dir):
    inventory_path, output_dir = Path(inventory_path).resolve(), Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    inventory = _json(inventory_path)
    summary = dict(schema="vision_fit_diagnostic_summary_v1", generated_at=datetime.now(timezone.utc).isoformat(),
        inventory=str(inventory_path), ref=inventory.get("ref"), account=inventory.get("account"),
        version_number=inventory.get("version_number"), status="invalid", provenance_valid=False,
        errors=[], representations=[], extraction_timing=None,
        scope="Independent fitting diagnostic on full four-class clean TRAIN/TEST; not the full five-noise/grouped-CV production evaluation",
        selection_rule="Compare runtime and training objective/convergence. Held-out TEST accuracy never selects settings.",
        gpu_note="scikit-learn fits run on CPU; optional CUDA float64 LBFGS is experimental. CUDA event spans are not utilization percentages.")
    try:
        index = ArtifactIndex(inventory)
        identity, timing, remote = _provenance(inventory, index)
        representations = [_representation(index, name) for name in REPRESENTATIONS]
        summary.update(status="complete", provenance_valid=True, identity=identity,
                       extraction_timing=timing, representations=representations,
                       verified_artifacts=len(index.files), runtime=remote.get("runtime"))
        try:
            summary["last_archived_gpu_sample"] = index.read("fit_benchmark/gpu_latest.json")
        except ValueError:
            pass
    except (OSError, KeyError, ValueError, TypeError) as exc:
        summary["errors"].append(str(exc))
    _write_json(output_dir / "summary.json", summary)
    _write_report(summary, output_dir)
    return summary


def _format(value, digits=2):
    return f"{value:.{digits}f}" if _number(value) else "—"


def _write_report(summary, directory):
    rows = [item for representation in summary["representations"] for item in representation["results"]]
    fields = ("representation", "candidate", "status", "valid", "objective_scope", "fit_seconds", "wall_seconds",
              "process_cpu_seconds", "cpu_peak_percent", "cpu_average_percent", "rss_peak_bytes", "accuracy", "train_accuracy",
              "train_objective", "experimental", "gradient_infinity_norm", "peak_gpu_allocated_bytes")
    with (directory / "timings.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# Frozen Vision fitting diagnostic", "", f"Notebook: `{summary.get('ref')}` · version `{summary.get('version_number')}`.", "",
        summary["scope"] + ".", "", summary["selection_rule"], "",
        "This report does not replace the running evaluations. It contains no noisy-test sweep or grouped five-fold SVM selection. "
        "The three-class robust and four-class historical SNN checkpoints have different training histories.", ""]
    if not summary["provenance_valid"]:
        lines.extend(["**Invalid or incomplete provenance; no accuracy is accepted.**", ""])
        lines.extend("- " + message for message in summary["errors"])
    else:
        identity, timing = summary["identity"], summary["extraction_timing"]
        lines.extend(["Verified full clean TRAIN/TEST counts: **1496 / 144**, classes **car, cow, cup, pear**. "
            "Conv3 geometry: **30 × 400 × 15 × 15**; each readout uses **12,000 features**.", "",
            f"Frozen checkpoint: `{identity['checkpoint_sha256']}`.",
            f"Scientific source: `{identity['source_bundle_sha256']}`.", "",
            f"Feature extraction: **{_format(timing['extraction_total_seconds'])} s** total; "
            f"CPU preprocessing **{_format(timing['transform_seconds'])} s**; "
            f"Conv3 synchronized wall time **{_format(timing['conv3_wall_seconds'])} s**. "
            "The remainder includes image I/O, copies, summaries and hashing. CUDA-event elapsed spans do not measure utilization.", ""])
        for representation in summary["representations"]:
            stats = representation["feature_statistics"]
            lines.extend([f"## {representation['representation']}", "",
                f"Feature density: {_format(100 * stats['density'])}% · TRAIN-zero columns: {stats['zero_columns']}.", "",
                "| Candidate | Status | Fit seconds | CPU average % | CPU peak % | Valid TEST accuracy |",
                "|---|---|---:|---:|---:|---:|"])
            for item in representation["results"]:
                accuracy = _format(100 * item["accuracy"]) + "%" if item["valid"] else "invalid / unavailable"
                lines.append(f"| `{item['candidate']}` | {item['status']} | {_format(item['fit_seconds'])} | {_format(item['cpu_average_percent'])} | {_format(item['cpu_peak_percent'])} | {accuracy} |")
            lines.extend(["", "Raw LogReg variants retain the reference objective, including the regularized bias. "
                "The standardized LogReg alternative changes effective regularization and is reported separately. "
                "Primal and dual SVM variants share the standardized squared-hinge objective.", ""])
            if representation["comparisons"]:
                lines.extend(["Training-objective and prediction comparisons (same objective only):", "",
                    "| First | Second | Relative TRAIN objective difference | TRAIN prediction agreement |",
                    "|---|---|---:|---:|"])
                for item in representation["comparisons"]:
                    lines.append(f"| `{item['first']}` | `{item['second']}` | {item['objective_relative_delta']:.3g} | {100 * item['train_prediction_agreement']:.2f}% |")
                lines.append("")
        lines.extend([summary["gpu_note"], "",
            "CPU average is 100 × process CPU seconds / fit wall seconds; 100% corresponds to one CPU core. "
            "CPU peaks use interval samples after startup. Ten-second sampling can miss fast fits, so their peak is unavailable, not zero.", "",
            "Native iteration counts use different stopping rules across algorithms; a small runtime alone does not establish equivalent convergence. "
            "Timeouts and nonconverged fits have no valid accuracy.", ""])
    (directory / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    summary = summarize_inventory(args.inventory, args.output)
    print(json.dumps({key: summary.get(key) for key in ("ref", "status", "provenance_valid", "errors")}))
    return 0 if summary["provenance_valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
