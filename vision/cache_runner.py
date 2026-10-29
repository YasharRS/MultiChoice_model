"""Validate published frozen features and evaluate them without importing Torch."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path, PurePosixPath
import shutil
import time

import joblib
import numpy as np

from .config import EVAL_NOISE_LEVELS, TASKS
from .data import Sample
from .evaluation import evaluate_representation
from .reporting import baseline_comparison, paired_changes, _channel_diagnostics, write_json


REPRESENTATIONS = ("temporal_potentials", "temporal_event_counts")
SPLITS = ("train_clean", "test_clean", "test_noisy")


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _inside(root, relative):
    name = PurePosixPath(str(relative))
    if (name.is_absolute() or not name.parts or ".." in name.parts
            or "\\" in str(relative) or any(":" in part for part in name.parts)):
        raise ValueError("Unsafe feature artifact path")
    result = (Path(root) / Path(*name.parts)).resolve()
    if not result.is_relative_to(Path(root).resolve()):
        raise ValueError("Feature artifact path escapes its source")
    return result


def validate_feature_source(job, input_root):
    """Authenticate identity, geometry, file bytes and row order before fitting."""
    expected = job["extraction_source"]
    candidates = []
    for path in Path(input_root).rglob("fast_feature_manifest.json"):
        data = _read(path)
        if data.get("kernel_slug") == expected["ref"] and data.get("run_id") == expected["run_id"]:
            candidates.append((path, data))
    if len(candidates) != 1:
        raise ValueError(f"Expected one exact extraction source, found {len(candidates)}")
    path, feature = candidates[0]
    root = path.parent
    if (feature.get("schema") != "vision_fast_features_v1" or feature.get("stage") != "extract"
            or feature.get("status") != "features_complete"):
        raise ValueError("Extraction did not publish a completed feature manifest")
    for key in ("account", "job", "bundle_sha256", "vendor_sha256"):
        if feature.get(key) != expected.get(key):
            raise ValueError("Extraction source identity differs: " + key)
    for key in ("expected_checkpoint_sha256", "expected_counts", "expected_input_versions"):
        if feature.get(key) != job.get(key):
            raise ValueError("Extraction protocol differs: " + key)
    files = feature.get("files", {})
    if not isinstance(files, dict) or not files:
        raise ValueError("Missing feature artifact inventory")
    for relative, item in files.items():
        local = _inside(root, relative)
        if (not local.is_file() or local.stat().st_size != item["bytes"]
                or file_sha256(local) != item["sha256"]):
            raise ValueError("Missing/corrupt feature artifact: " + relative)
    for task, digest in job["expected_checkpoint_sha256"].items():
        if not any(item.get("sha256") == digest for item in files.values()):
            raise ValueError("Published frozen input checkpoint is missing: " + task)
    expected_conditions = {(t, p) for t in job["tasks"] for p in job["profiles"]}
    conditions = feature.get("conditions", [])
    if {(c.get("task"), c.get("profile")) for c in conditions} != expected_conditions or len(conditions) != len(expected_conditions):
        raise ValueError("Extraction task/preprocessing conditions differ")
    validated = []
    for condition in conditions:
        task, profile = condition["task"], condition["profile"]
        spec = TASKS[task]
        run_path = _inside(root, condition["run_manifest"])
        marker_path = _inside(root, condition["cache_marker"])
        cache = _inside(root, condition["cache_directory"])
        run_directory = _inside(root, condition["run_directory"])
        if run_path != run_directory / "run_manifest.json" or cache != run_directory / "cache" or marker_path != cache / "complete.json":
            raise ValueError("Condition run/cache paths do not describe one source")
        for filename in ("gray_control.json", "gray_control_features.npz"):
            if (run_directory / filename).relative_to(root).as_posix() not in files:
                raise ValueError("Gray control is not bound to the feature manifest")
        with np.load(run_directory / "gray_control_features.npz", allow_pickle=False) as blank:
            if set(blank.files) != set(REPRESENTATIONS) or any(
                    blank[key].shape != (30, 400) or not np.isfinite(blank[key]).all() for key in REPRESENTATIONS):
                raise ValueError("Invalid blank-input feature summaries")
            if profile == "gray_background" and (np.any(blank["temporal_event_counts"])
                    or _read(run_directory / "gray_control.json").get("dog_active") != 0):
                raise ValueError("Corrected gray control has spurious input or output activity")
        for required in (condition["run_manifest"], condition["cache_marker"]):
            if required not in files:
                raise ValueError("Unlisted feature provenance file")
        run, marker = _read(run_path), _read(marker_path)
        identity = run["identity"]
        checkpoint = identity["checkpoint"]
        counts = {split: len(identity["manifest"][split]) for split in SPLITS}
        if (identity["task_id"] != task or identity["preprocessing"]["profile"] != profile
                or identity["class_names"] != list(spec.classes) or identity["run_kind"] != "full"
                or counts != spec.expected_counts or condition["counts"] != counts
                or checkpoint["task_id"] != task or checkpoint["checkpoint_kind"] != spec.checkpoint_kind
                or checkpoint["checkpoint_sha256"] != job["expected_checkpoint_sha256"][task]
                or condition["checkpoint_sha256"] != checkpoint["checkpoint_sha256"]):
            raise ValueError("Frozen checkpoint/task/count binding mismatch")
        if spec.marker_required:
            completion = checkpoint.get("completion_marker", {})
            if not (completion.get("completed") is True and completion.get("dataset_mode") == task
                    and completion.get("layer_idx") == 3):
                raise ValueError("Missing robust three-class training provenance")
        if (condition["geometry"] != [30, 400, 15, 15] or marker.get("geometry") != [30, 400, 15, 15]
                or marker.get("schema_version") != 2 or marker.get("identity") != identity
                or marker.get("identity_sha256") != fingerprint(identity)
                or marker.get("parameter_sha256") != checkpoint["parameter_sha256"]
                or condition["parameter_sha256"] != checkpoint["parameter_sha256"]):
            raise ValueError("Feature geometry, cache identity or frozen parameter evidence differs")
        samples = {}
        features = {r: {} for r in REPRESENTATIONS}
        for split in SPLITS:
            rows_path = cache / f"samples_{split}.json"
            sample_relative = rows_path.relative_to(root).as_posix()
            if (sample_relative not in files or marker["file_sha256"].get(rows_path.name)
                    != files[sample_relative]["sha256"]):
                raise ValueError("Cached sample manifest is not hash-bound")
            rows = _read(rows_path)
            original_rows = identity["manifest"][split]
            if len(rows) != counts[split]:
                raise ValueError("Sample count differs from cached identity")
            for row, original in zip(rows, original_rows):
                if (not isinstance(row["label"], int) or isinstance(row["label"], bool)
                        or row["label"] < 0 or row["label"] >= len(spec.classes)):
                    raise ValueError("Cached label is outside the task")
                if any(row[key] != original[key] for key in ("relative_path", "label", "source_id", "noise_level")):
                    raise ValueError("Image/label/noise/cache order is not aligned")
                if row["class_name"] != spec.classes[row["label"]] or row["split"] != split:
                    raise ValueError("Cached class labels or split names differ")
            levels = sorted({float(row["noise_level"]) for row in rows})
            if not np.allclose(levels, EVAL_NOISE_LEVELS if split == "test_noisy" else (0.0,), rtol=0, atol=1e-12):
                raise ValueError("Unexpected noise levels")
            samples[split] = [Sample(**row) for row in rows]
            for representation in REPRESENTATIONS:
                array_path = cache / f"{representation}_{split}.npy"
                relative = array_path.relative_to(root).as_posix()
                if relative not in files or marker["file_sha256"].get(array_path.name) != files[relative]["sha256"]:
                    raise ValueError("Cache array is not bound to both artifact manifests")
                array = np.load(array_path, mmap_mode="r", allow_pickle=False)
                if array.shape != (counts[split], 30, 400) or not np.isfinite(array).all():
                    raise ValueError("Wrong or nonfinite feature geometry")
                features[representation][split] = array
        train_sources = {s.source_id for s in samples["train_clean"]}
        test_sources = {s.source_id for s in samples["test_clean"]}
        if train_sources & test_sources or {s.source_id for s in samples["test_noisy"]} != test_sources:
            raise ValueError("TRAIN/TEST source groups overlap or noisy pairing differs")
        validated.append(dict(condition=condition, identity=identity, run=run, marker=marker,
                              run_directory=run_directory, cache=cache, samples=samples, features=features))
    return root, feature, validated, file_sha256(path)


def run_cached_evaluation(job, input_root=Path("/kaggle/input"), output_root=Path("/kaggle/working/vision_outputs")):
    """Fit every requested readout from validated caches; never load an SNN."""
    started = time.perf_counter()
    root, feature, conditions, manifest_hash = validate_feature_source(job, input_root)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    options = dict(job.get("evaluation_options", {}))
    options.setdefault("fit_backend", "subprocess")
    settings = dict(schema="vision_cached_evaluation_v1", source=job["extraction_source"],
                    feature_manifest_sha256=manifest_hash, options=options,
                    implementation={name: file_sha256(Path(__file__).with_name(name))
                        for name in ("evaluation.py", "fit_backend.py", "fit_worker.py", "fit_transforms.py", "cache_runner.py")},
                    environment={name: importlib.metadata.version(name) for name in ("numpy", "scikit-learn", "scipy", "joblib")})
    rows, invalid = [], []
    for verified in conditions:
        identity = verified["identity"]
        task, profile = identity["task_id"], identity["preprocessing"]["profile"]
        spec = TASKS[task]
        directory = output_root / verified["condition"]["run_directory"].removeprefix("vision_outputs/")
        directory.mkdir(parents=True, exist_ok=True)
        write_json(directory / "run_manifest.json", verified["run"])
        write_json(directory / "cache" / "complete.json", verified["marker"])
        for split in SPLITS:
            shutil.copyfile(verified["cache"] / f"samples_{split}.json", directory / "cache" / f"samples_{split}.json")
        gray_path = verified["run_directory"] / "gray_control.json"
        shutil.copyfile(gray_path, directory / "gray_control.json")
        blank_path = verified["run_directory"] / "gray_control_features.npz"
        blank = np.load(blank_path, allow_pickle=False) if blank_path.is_file() else None
        for representation in REPRESENTATIONS:
            report_dir = directory / "reports" / fingerprint(settings)[:12] / representation
            report_dir.mkdir(parents=True, exist_ok=True)
            write_json(report_dir / "report_identity.json", settings)
            features = verified["features"][representation]
            samples = verified["samples"]
            write_json(report_dir / "channel_diagnostics.json", _channel_diagnostics(features, samples, spec.classes))
            train_y = np.array([s.label for s in samples["train_clean"]], dtype=np.int64)
            groups = np.array([s.source_id for s in samples["train_clean"]])
            evaluations = {split: (features[split], np.array([s.label for s in samples[split]], dtype=np.int64),
                                   np.array([s.noise_level for s in samples[split]])) for split in ("test_clean", "test_noisy")}
            print(f"Fitting linear diagnostic probes: {task}/{profile}/{representation}", flush=True)
            report = evaluate_representation(features["train_clean"], train_y, evaluations, list(spec.classes),
                                             report_dir, groups, run_label="full",
                                             representation_name=f"{task} / {profile} / {representation}", **options)
            paired_changes(report, samples, report_dir)
            write_json(report_dir / "historical_baseline_check.json", baseline_comparison(task, profile, representation, report, "full"))
            gray_predictions = {}
            for probe, item in report["probes"].items():
                if item["status"] == "validated" and blank is not None:
                    predictor = joblib.load(report_dir / probe / "model.joblib")
                    vector = blank[representation].reshape(1, -1)
                    gray_predictions[probe] = dict(label=spec.classes[int(predictor.predict(vector)[0])],
                                                  decision_scores=np.asarray(predictor.decision_function(vector)).tolist())
                if item["status"] != "validated":
                    invalid.append(f"{task}/{profile}/{representation}/{probe}: {item['status']}")
                rows.append(dict(task=task, profile=profile, representation=representation, probe=probe,
                                 status=item["status"], run_kind="full", checkpoint_kind=spec.checkpoint_kind,
                                 report=str(report_dir / "report.json"),
                                 test_clean=item.get("evaluations", {}).get("test_clean", {}).get("accuracy"),
                                 test_noisy=item.get("evaluations", {}).get("test_noisy", {}).get("accuracy")))
            write_json(report_dir / "gray_control_predictions.json", gray_predictions)
            if sorted(p["prefix_bins"] for p in report.get("temporal", [])) != [5, 10, 15, 20, 25, 30]:
                invalid.append(f"{task}/{profile}/{representation}: missing temporal prefixes")
            for item in report.get("temporal", []):
                if item["status"] != "validated":
                    invalid.append(f"{task}/{profile}/{representation}/prefix{item['prefix_bins']}: {item['status']}")
            if job.get("run_fast_alternative", True):
                from .kernel_probe import evaluate_kernel_probe
                alternative = evaluate_kernel_probe(features["train_clean"], train_y, evaluations,
                                                    list(spec.classes), report_dir / "alternative_raw_kernel_svc", groups,
                                                    wall_seconds=job.get("alternative_wall_seconds", 90))
                write_json(report_dir / "alternative_raw_kernel_svc.json", alternative)
            write_json(output_root / "summary.json", rows)
            print(f"READOUT_REPRESENTATION_FINISHED {task}/{profile}/{representation}", flush=True)
        if blank is not None:
            blank.close()
    result = dict(schema="vision_cached_evaluation_v1", status="complete" if not invalid else "complete_with_invalid_fits",
                  summary=rows, validation_errors=invalid, source=job["extraction_source"],
                  feature_manifest_sha256=manifest_hash, elapsed_seconds=time.perf_counter()-started,
                  snn_training=False, wang_fitting=False)
    write_json(output_root / "evaluation_complete.json", result)
    return result
