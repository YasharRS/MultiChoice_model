"""Collect downloaded frozen-vision reports without importing model dependencies.

Reads report ZIPs directly, never deserializes joblib files or extracts archives.
The exit status describes reporting/protocol completeness, not scientific validity.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import zipfile


TASKS = {
    "3class": {"classes": ["cow", "dog", "horse"], "counts": (1122, 108, 540),
               "checkpoint_kind": "gray_noise_robust"},
    "4class": {"classes": ["car", "cow", "cup", "pear"], "counts": (1496, 144, 720),
               "checkpoint_kind": "legacy_W_4_class_V1"},
}
PROFILES = ("v31_reference", "gray_background")
REPRESENTATIONS = ("temporal_potentials", "temporal_event_counts")
PROBES = ("legacy_lr", "linear_svm")
PREFIXES = (5, 10, 15, 20, 25, 30)
NOISE = (0.68, 0.74, 0.80, 0.86, 0.92)
CHECKPOINTS = {
    "3class": "464435a46972290e7a4692b1c23d99f43355c738846de4192ea80ddcdd5eb19e",
    "4class": "62d5b9ba66ed2aeee618247a32ed1d31f5d2fa3d7eb3e0b3a2e897d987178be7",
}
INPUT_VERSIONS = {"multi-choice": {"owner": "yasharrs", "version": 21, "version_id": 18653442},
                  "eth-animal": {"owner": "yasharrs", "version": 32, "version_id": 18624252}}
JOBS = {"3class-both": {"account": "yasharrs", "tasks": ["3class"], "profiles": list(PROFILES)},
        "4class-reference": {"account": "yasharrshahir", "tasks": ["4class"], "profiles": [PROFILES[0]]},
        "4class-gray": {"account": "yshahir", "tasks": ["4class"], "profiles": [PROFILES[1]]}}
CSV_FIELDS = ("task", "profile", "representation", "probe", "prefix_bins", "status", "condition_status",
              "split", "noise_level", "n", "accuracy", "zero_feature_fraction",
              "train_accuracy", "selected_C", "class_names", "confusion_matrix", "recall",
              "predicted_frequency", "reason", "source_report")


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _read_json(text):
    def reject(value):
        raise ValueError(f"Non-finite JSON constant: {value}")
    return json.loads(text, parse_constant=reject)


class Store:
    """A filesystem subtree or an archive, with relative POSIX member names."""

    def __init__(self, path):
        self.path = Path(path).resolve()
        self.archive = zipfile.ZipFile(self.path) if self.path.is_file() else None
        if self.archive:
            names = [i.filename for i in self.archive.infolist() if not i.is_dir()]
            if len(names) != len(set(names)):
                raise ValueError(f"Duplicate ZIP member names: {self.path}")
            for name in names:
                member = PurePosixPath(name)
                if member.is_absolute() or ".." in member.parts or "\\" in name or ":" in name:
                    raise ValueError(f"Unsafe ZIP member name: {self.path}")
            self.names = set(names)
        else:
            self.names = {p.relative_to(self.path).as_posix() for p in self.path.rglob("*.json")}

    def read(self, name):
        if self.archive:
            info = self.archive.getinfo(name)
            if info.file_size > 40 * 1024**2:
                raise ValueError(f"JSON report is unexpectedly large: {name}")
            return _read_json(self.archive.read(name).decode("utf-8-sig"))
        return _read_json((self.path / name).read_text(encoding="utf-8-sig"))

    def label(self, name):
        return f"{self.path}!/{name}" if self.archive else str(self.path / name)

    def close(self):
        if self.archive:
            self.archive.close()


def _stores(inputs):
    paths = set()
    for entry in inputs:
        path = Path(entry).resolve()
        if not path.exists():
            yield None, f"Missing input: {path}"
            continue
        paths.add(path)
        if path.is_dir():
            paths.update(path.rglob("*.zip"))
    # Parent directory stores include JSON in nested directories; duplicate reports
    # found through overlapping inputs are deduplicated by content later.
    for path in sorted(paths, key=str):
        try:
            yield Store(path), None
        except (OSError, ValueError, zipfile.BadZipFile) as exc:
            yield None, f"Cannot read {path}: {exc}"


def discover(inputs):
    runs, jobs, errors = [], [], []
    seen_runs, seen_jobs = set(), set()
    for store, error in _stores(inputs):
        if error:
            errors.append(error)
            continue
        try:
            for name in sorted(store.names):
                if PurePosixPath(name).name == "remote_job_manifest.json":
                    job = store.read(name)
                    key = _digest(job)
                    if key not in seen_jobs:
                        jobs.append({"source": store.label(name), "manifest": job})
                        seen_jobs.add(key)
                if PurePosixPath(name).name != "run_manifest.json":
                    continue
                manifest = store.read(name)
                base = str(PurePosixPath(name).parent)
                prefix = "" if base == "." else base + "/"
                reports = []
                for report_name in sorted(store.names):
                    if (report_name.startswith(prefix + "reports/")
                            and PurePosixPath(report_name).name == "report.json"):
                        folder = PurePosixPath(report_name).parent
                        extra = {}
                        for filename in ("historical_baseline_check.json", "gray_control_predictions.json"):
                            candidate = str(folder / filename)
                            if candidate in store.names:
                                extra[filename.removesuffix(".json")] = store.read(candidate)
                        reports.append({"representation": folder.name, "report": store.read(report_name),
                                        "source": store.label(report_name), **extra})
                gray_name = prefix + "gray_control.json"
                cache_name = prefix + "cache/complete.json"
                run = {"manifest": manifest, "source": store.label(name), "reports": reports,
                       "gray_control": store.read(gray_name) if gray_name in store.names else None,
                       "cache_evidence": store.read(cache_name) if cache_name in store.names else None}
                # Source locations differ between a ZIP and its unpacked equivalent.
                semantic = {"manifest": manifest, "reports": [
                    {k: v for k, v in r.items() if k != "source"} for r in reports],
                    "gray_control": run["gray_control"], "cache_evidence": run["cache_evidence"]}
                key = _digest(semantic)
                if key not in seen_runs:
                    seen_runs.add(key)
                    runs.append(run)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            errors.append(f"Invalid report in {store.path}: {exc}")
        finally:
            store.close()
    return runs, jobs, errors


def _levels(mapping):
    return sorted(float(x) for x in mapping)


def _equal_levels(a, b):
    return len(a) == len(b) and all(abs(x - y) < 1e-6 for x, y in zip(sorted(a), sorted(b)))


def _metric_errors(item, n, names, label):
    errors = []
    if item.get("n") != n:
        errors.append(f"{label}: expected {n} samples, got {item.get('n')}")
    matrix = item.get("confusion_matrix", [])
    if (len(matrix) != len(names) or any(not isinstance(r, list) or len(r) != len(names) for r in matrix)
            or any(not isinstance(v, int) or v < 0 for r in matrix for v in r)):
        errors.append(f"{label}: invalid confusion matrix")
    elif sum(sum(r) for r in matrix) != n:
        errors.append(f"{label}: confusion-matrix count mismatch")
    elif (not isinstance(item.get("accuracy"), (int, float)) or not math.isclose(
            item["accuracy"], sum(matrix[i][i] for i in range(len(names))) / n, abs_tol=1e-10)):
        errors.append(f"{label}: accuracy disagrees with confusion matrix")
    if item.get("class_names") != names:
        errors.append(f"{label}: class-order mismatch")
    for field in ("accuracy", "zero_feature_fraction"):
        value = item.get(field)
        if not isinstance(value, (float, int)) or not math.isfinite(value) or not 0 <= value <= 1:
            errors.append(f"{label}: missing or invalid {field}")
    for field in ("recall", "predicted_frequency"):
        values = item.get(field, {})
        if set(values) != set(names) or any(
                not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1
                for v in values.values()):
            errors.append(f"{label}: missing or invalid {field}")
        elif field == "predicted_frequency" and not math.isclose(sum(values.values()), 1, abs_tol=1e-8):
            errors.append(f"{label}: response frequencies do not sum to one")
    return errors


def _attempt_ok(attempts):
    return bool(attempts and attempts[-1].get("valid") is True
                and not attempts[-1].get("capped", False)
                and not attempts[-1].get("convergence_warnings"))


def _fit_valid(item):
    """A label alone cannot override contradictory convergence evidence."""
    if item.get("status") != "validated":
        return False
    if "cross_validation" not in item:
        return _attempt_ok(item.get("fit_attempts"))
    cv = item["cross_validation"]
    selected = [c for c in cv.get("candidates", []) if c.get("C") == cv.get("selected_C")]
    return bool(cv.get("status") == "validated" and _attempt_ok(cv.get("final_fit_attempts"))
                and len(selected) == 1 and selected[0].get("valid")
                and len(selected[0].get("folds", [])) == 5
                and all(f.get("valid") and _attempt_ok(f.get("fit_attempts")) for f in selected[0]["folds"]))


def _probe_errors(item, probe, spec, label):
    errors = []
    if item.get("status") != "validated":
        reason = item.get("cross_validation", {}).get("reason", "solver did not converge or fit failed")
        return [f"{label}: {item.get('status', 'missing')} — {reason}"]
    if probe == "linear_svm":
        cv = item.get("cross_validation", {})
        if (cv.get("status") != "validated" or cv.get("cv_folds") != 5
                or cv.get("seed") != 0 or not _attempt_ok(cv.get("final_fit_attempts"))):
            errors.append(f"{label}: invalid SVM convergence/CV evidence")
        candidates = cv.get("candidates", [])
        if not _equal_levels([c.get("C", -1) for c in candidates], (.03, .1, .3, 1, 2.4, 10)):
            errors.append(f"{label}: unexpected SVM C grid")
        selected = [c for c in candidates if c.get("C") == cv.get("selected_C")]
        if len(selected) != 1 or not selected[0].get("valid") or len(selected[0].get("folds", [])) != 5:
            errors.append(f"{label}: selected SVM lacks five valid training folds")
        elif any(not f.get("valid") or not _attempt_ok(f.get("fit_attempts")) for f in selected[0]["folds"]):
            errors.append(f"{label}: selected SVM contains a nonconverged fold")
    elif not _attempt_ok(item.get("fit_attempts")):
        errors.append(f"{label}: missing valid solver-convergence evidence")
    evaluations = item.get("evaluations", {})
    for split, count, levels in (("test_clean", spec["counts"][1], (0.0,)),
                                 ("test_noisy", spec["counts"][2], NOISE)):
        metrics = evaluations.get(split, {})
        errors.extend(_metric_errors(metrics, count, spec["classes"], f"{label}/{split}"))
        by_noise = metrics.get("by_noise", {})
        if not _equal_levels(_levels(by_noise), levels):
            errors.append(f"{label}/{split}: wrong or missing noise levels")
        for level, values in by_noise.items():
            errors.extend(_metric_errors(values, count // len(levels), spec["classes"],
                                          f"{label}/{split}/noise={level}"))
    return errors


def _rows(item, base):
    result = []
    if not _fit_valid(item):
        status = "invalid_convergence" if item.get("status") == "validated" else item.get("status", "missing")
        return [{**base, "status": status,
                 "reason": item.get("cross_validation", {}).get("reason", "fit failed or did not converge")}]
    for split, metrics in item.get("evaluations", {}).items():
        if split not in ("test_clean", "test_noisy"):
            continue
        points = [("all", metrics)] if split == "test_noisy" else []
        points.extend(metrics.get("by_noise", {}).items())
        for level, values in points:
            result.append({**base, "status": item["status"], "split": split, "noise_level": level,
                           **{k: values.get(k) for k in ("n", "accuracy", "zero_feature_fraction", "class_names",
                                                        "confusion_matrix", "recall", "predicted_frequency")},
                           "train_accuracy": item.get("train_accuracy"),
                           "selected_C": item.get("cross_validation", {}).get("selected_C")})
    return result


def _validate_jobs(jobs, prepared):
    errors = []
    if prepared is None:
        errors.append("Prepared jobs_manifest.json is required to bind results to the intended submitted batch")
        prepared = {}
    expected_jobs = {j.get("job"): j for j in prepared.get("jobs", [])}
    if set(expected_jobs) != set(JOBS):
        errors.append("Prepared job list does not match the three approved jobs")
    grouped = {}
    for artifact in jobs:
        grouped.setdefault(artifact["manifest"].get("job"), []).append(artifact["manifest"])
    if set(grouped) != set(JOBS):
        errors.append("Expected exactly three final remote job manifests")
    for name, contract in JOBS.items():
        remote = grouped.get(name, [])
        if len(remote) != 1:
            errors.append(f"{name}: expected one nonconflicting final job manifest, got {len(remote)}")
            continue
        manifest = remote[0]
        if manifest.get("status") != "complete" or not manifest.get("ended_at"):
            errors.append(f"{name}: remote job is not complete ({manifest.get('status')})")
        if any(manifest.get(k) != v for k, v in contract.items()):
            errors.append(f"{name}: wrong account/task/preprocessing assignment")
        if (manifest.get("run_id") != prepared.get("run_id")
                or manifest.get("bundle_sha256") != prepared.get("bundle_sha256")
                or manifest.get("kernel_slug") != expected_jobs.get(name, {}).get("kernel_slug")):
            errors.append(f"{name}: batch, kernel identity, or code bundle mismatch")
        recorded_versions = manifest.get("expected_input_versions", {})
        dependency = recorded_versions.get("vision-offline-dependencies")
        if (any(recorded_versions.get(k) != v for k, v in INPUT_VERSIONS.items())
                or set(recorded_versions) - set(INPUT_VERSIONS) - {"vision-offline-dependencies"}
                or (dependency is not None and dependency != {"owner": "yshahir", "version": 1})
                or recorded_versions != expected_jobs.get(name, {}).get("expected_input_versions")):
            errors.append(f"{name}: input version contract changed")
        if manifest.get("expected_checkpoint_sha256") != {t: CHECKPOINTS[t] for t in contract["tasks"]}:
            errors.append(f"{name}: reviewed checkpoint hash contract changed")
        execution = manifest.get("execution", {})
        if any(execution.get(k) != v for k, v in {"evaluate": True, "smoke_sources": 0,
                "full_spatial": False, "snn_training": False, "wang_fitting": False, "seed": 0}.items()):
            errors.append(f"{name}: execution scope or seed differs from the approved evaluation")
    return errors


def collect(inputs, jobs_manifest=None):
    runs, jobs, errors = discover(inputs)
    prepared = jobs_manifest
    if prepared is not None and not isinstance(prepared, dict):
        try:
            prepared = _read_json(Path(prepared).read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            errors.append(f"Cannot read prepared jobs manifest: {exc}")
            prepared = None
    errors.extend(_validate_jobs(jobs, prepared))
    conditions, main, temporal = [], [], []
    expected = {(t, p) for t in TASKS for p in PROFILES}
    grouped = {}
    for run in runs:
        identity = run["manifest"].get("identity", {})
        key = (identity.get("task_id"), identity.get("preprocessing", {}).get("profile"))
        grouped.setdefault(key, []).append(run)
    for key in sorted(expected):
        task, profile = key
        entry = {"task": task, "profile": profile, "errors": [], "reports": []}
        matches = grouped.get(key, [])
        if not matches:
            entry.update(status="missing", errors=["No downloaded run manifest for this condition"])
            conditions.append(entry)
            continue
        if len(matches) != 1:
            entry.update(status="invalid", errors=["Multiple nonidentical runs for this condition; provide only the intended job outputs"])
            conditions.append(entry)
            continue
        run = matches[0]
        identity, spec = run["manifest"]["identity"], TASKS[task]
        err = entry["errors"]
        entry.update(source=run["source"], checkpoint=identity.get("checkpoint"), gray_control=run["gray_control"])
        if identity.get("run_kind") != "full":
            err.append("Partial/smoke extraction cannot establish a full-data result")
        if identity.get("class_names") != spec["classes"]:
            err.append("Manifest class order differs from task")
        checkpoint = identity.get("checkpoint", {})
        cache = run.get("cache_evidence") or {}
        entry["cache_evidence"] = {k: cache.get(k) for k in (
            "schema_version", "geometry", "identity_sha256", "parameter_sha256")}
        if (cache.get("schema_version") != 2 or cache.get("geometry") != [30, 400, 15, 15]
                or cache.get("parameter_sha256") != checkpoint.get("parameter_sha256")
                or cache.get("identity_sha256") != _digest(identity) or cache.get("identity") != identity):
            err.append("Missing/inconsistent cache evidence for shared 15x15 geometry and unchanged weights")
        if checkpoint.get("task_id") != task or checkpoint.get("checkpoint_kind") != spec["checkpoint_kind"]:
            err.append("Wrong task-bound checkpoint metadata")
        if checkpoint.get("checkpoint_sha256") != CHECKPOINTS[task]:
            err.append("Checkpoint file hash differs from the reviewed task-specific weights")
        for field in ("checkpoint_sha256", "parameter_sha256"):
            if not isinstance(checkpoint.get(field), str) or len(checkpoint[field]) != 64:
                err.append(f"Missing checkpoint {field}")
        if task == "3class":
            marker = checkpoint.get("completion_marker") or {}
            if marker.get("dataset_mode") != task or marker.get("completed") is not True or marker.get("layer_idx") != 3:
                err.append("Three-class robust checkpoint completion marker is missing/invalid")
        manifest = identity.get("manifest", {})
        for split, count in zip(("train_clean", "test_clean", "test_noisy"), spec["counts"]):
            samples = manifest.get(split, [])
            if len(samples) != count:
                err.append(f"{split}: expected {count} input records, got {len(samples)}")
            levels = sorted({float(s.get("noise_level", -1)) for s in samples})
            if not _equal_levels(levels, NOISE if split == "test_noisy" else (0.0,)):
                err.append(f"{split}: unexpected input noise levels")
        if profile == "gray_background" and (run["gray_control"] or {}).get("dog_active") != 0:
            err.append("Corrected gray-image control is absent or has DoG activity")
        for representation in REPRESENTATIONS:
            found = [r for r in run["reports"] if r["representation"] == representation]
            if len(found) != 1:
                err.append(f"{representation}: expected one report, got {len(found)}")
                continue
            artifact = found[0]
            report = artifact["report"]
            entry["reports"].append(artifact)
            label = f"{task}/{profile}/{representation}"
            if (report.get("run_kind") != "full" or report.get("training_samples") != spec["counts"][0]
                    or report.get("feature_shape") != [30, 400] or report.get("seed") != 0
                    or report.get("class_names") != spec["classes"] or report.get("fit_data") != "clean TRAIN only"):
                err.append(f"{label}: wrong training/features/protocol metadata")
            for probe in PROBES:
                item = report.get("probes", {}).get(probe, {})
                err.extend(_probe_errors(item, probe, spec, f"{label}/{probe}"))
                if probe == "legacy_lr" and item.get("status") == "validated":
                    settings = item.get("settings", {})
                    if any(settings.get(k) != v for k, v in {"C": 1.0, "solver": "liblinear", "multiclass": "OVR", "scaling": "none", "seed": 0}.items()):
                        err.append(f"{label}: reference LR settings changed")
                main.extend(_rows(item, {"task": task, "profile": profile, "representation": representation,
                                         "probe": probe, "source_report": artifact["source"]}))
            items = report.get("temporal", [])
            if sorted(x.get("prefix_bins", -1) for x in items) != list(PREFIXES):
                err.append(f"{label}: incomplete/duplicate latency-bin prefixes")
            for item in items:
                prefix = item.get("prefix_bins")
                err.extend(_probe_errors(item, "temporal_lr", spec, f"{label}/prefix={prefix}"))
                temporal.extend(_rows(item, {"task": task, "profile": profile, "representation": representation,
                                             "probe": "temporal_lr", "prefix_bins": prefix,
                                             "source_report": artifact["source"]}))
        entry["status"] = "invalid" if err else "complete"
        conditions.append(entry)
    for key in set(grouped) - expected:
        errors.append(f"Unexpected downloaded condition: {key}")
    for task in TASKS:
        checkpoints = {c.get("checkpoint", {}).get("checkpoint_sha256") for c in conditions
                       if c["task"] == task and c.get("checkpoint")}
        if len(checkpoints) > 1:
            errors.append(f"{task}: preprocessing profiles used different checkpoint files")
    implementations = {_digest(r["manifest"].get("identity", {}).get("implementation")) for r in runs}
    if len(implementations) > 1:
        errors.append("Runs used different vision implementations")
    bundle_hashes = set()
    for job in jobs:
        status = job["manifest"].get("status")
        if status in ("failed", "error"):
            errors.append(f"Remote job reported {status}: {job['source']}")
        if job["manifest"].get("validation_errors"):
            errors.append(f"Remote job validation errors: {job['source']}: {job['manifest']['validation_errors']}")
        digest = job["manifest"].get("bundle_sha256")
        if digest:
            bundle_hashes.add(digest)
    if len(bundle_hashes) > 1:
        errors.append("Remote jobs used different code bundles")
    condition_status = {(c["task"], c["profile"]): c["status"] for c in conditions}
    for row in main + temporal:
        row["condition_status"] = condition_status[(row["task"], row["profile"])]
    complete = not errors and all(c["status"] == "complete" for c in conditions)
    return {"schema_version": 1, "status": "complete" if complete else "incomplete_or_invalid",
            "prepared_batch": {k: (prepared or {}).get(k) for k in ("run_id", "bundle_sha256")},
            "scope": "report completeness, provenance metadata, and solver convergence; not scientific validation",
            "conditions": conditions, "jobs": jobs, "errors": errors,
            "main_rows": main, "temporal_rows": temporal,
            "interpretation": [
                "Three-class weights were trained with gray-noise robustness; four-class W_4-class_V1 has a different training history.",
                "Differences between three and four classes do not isolate the number-of-alternatives effect.",
                "97.22% (140/144) is only a historical four-class reference-potential LogReg control; it is not a three-class target.",
                "Latency-code prefixes are ordered bins, not reaction times or milliseconds.",
                "Test-set results are descriptive; do not select preprocessing or tune models using TEST scores.",
            ]}


def write_outputs(result, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    for name, rows in (("main_metrics.csv", result["main_rows"]), ("temporal_metrics.csv", result["temporal_rows"])):
        with (output / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows({k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v
                              for k, v in row.items()} for row in rows)
    lines = ["# Frozen Vision comparison", "", f"Collection status: **{result['status']}**.", "", result["scope"], "",
             "| Task | Preprocessing | Protocol/report status |", "|---|---|---|"]
    lines += [f"| {c['task']} | {c['profile']} | {c['status']} |" for c in result["conditions"]]
    lines += ["", "## Main probe results", "", "| Task | Preprocessing | Features | Probe | Clean | Noisy pooled |", "|---|---|---|---|---:|---:|"]
    historical_notes = []
    for condition in result["conditions"]:
        for artifact in condition["reports"]:
            for probe in PROBES:
                item = artifact["report"].get("probes", {}).get(probe, {})
                values = []
                for split in ("test_clean", "test_noisy"):
                    accuracy = item.get("evaluations", {}).get(split, {}).get("accuracy")
                    status = "invalid_convergence" if item.get("status") == "validated" else item.get("status", "missing")
                    values.append(f"{accuracy:.2%}" if _fit_valid(item) and accuracy is not None else status)
                lines.append(f"| {condition['task']} | {condition['profile']} | {artifact['representation']} | {probe} | {' | '.join(values)} |")
                if condition["task"] == "4class" and condition["profile"] == "v31_reference" and artifact["representation"] == "temporal_potentials" and probe == "legacy_lr":
                    check = artifact.get("historical_baseline_check", {})
                    historical_notes.append(f"Historical 97.22% control: `{check.get('status', 'not available')}`.")
    lines += ["", *historical_notes, "", "## Acceptance issues", ""]
    issues = list(result["errors"])
    for condition in result["conditions"]:
        issues += [f"{condition['task']}/{condition['profile']}: {e}" for e in condition["errors"]]
    lines += [f"- {e}" for e in issues] or ["No reporting/protocol issues detected."]
    lines += ["", "## Interpretation", ""] + [f"- {s}" for s in result["interpretation"]]
    (output / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs-manifest", type=Path, help="Prepared jobs_manifest.json; required for a complete acceptance result")
    parser.add_argument("--allow-partial", action="store_true", help="Write partial results without returning exit code 2")
    args = parser.parse_args(argv)
    result = collect(args.inputs, args.jobs_manifest)
    write_outputs(result, args.output)
    print(json.dumps({"status": result["status"], "conditions": [
        {k: c[k] for k in ("task", "profile", "status")} for c in result["conditions"]],
        "output": str(args.output.resolve())}))
    return 0 if result["status"] == "complete" or args.allow_partial else 2


if __name__ == "__main__":
    raise SystemExit(main())
