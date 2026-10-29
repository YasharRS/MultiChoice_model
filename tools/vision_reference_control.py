"""Fresh task-specific clean reference control; importing starts no work.

Only clean images, explicitly bound frozen weights and one raw OVR LogReg fit
are used. The four-class historical score is never an optimization goal.
"""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import time


CLASSES = ("car", "cow", "cup", "pear")
COUNTS = {"train_clean": 1496, "test_clean": 144}
REFERENCE_CONFUSION = [[36, 0, 0, 0], [1, 34, 1, 0], [0, 0, 36, 0], [0, 2, 0, 34]]


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _claim_output(output_dir):
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("Fresh control requires an empty output directory: " + str(root))
    # Keep this marker, including on failure: restarting must use a new directory.
    with (root / "fresh_run.lock").open("x", encoding="utf-8") as stream:
        stream.write("Fresh control: outputs and previous fit attempts are never reused.\n")
    return root


def _validate_samples(manifests, classes=CLASSES, counts=COUNTS):
    class_count = len(classes)
    if not class_count or len(set(classes)) != class_count or set(counts) != set(COUNTS):
        raise ValueError("Explicit distinct classes and both clean split counts are required")
    if set(manifests) != set(counts):
        raise ValueError("Control accepts exactly clean TRAIN and clean TEST")
    for split, expected in counts.items():
        rows = manifests[split]
        if expected % class_count or len(rows) != expected or Counter(row.class_name for row in rows) != Counter({c: expected // class_count for c in classes}):
            raise ValueError("Unexpected full-data counts for " + split)
        for row in rows:
            if (row.split != split or row.noise_level != 0.0 or
                    not isinstance(row.label, int) or isinstance(row.label, bool) or
                    row.label not in range(class_count) or classes[row.label] != row.class_name):
                raise ValueError("Clean label/class/noise identity mismatch")
        if len({row.source_id for row in rows}) != len(rows):
            raise ValueError("Duplicate clean source identity")
    if {r.source_id for r in manifests["train_clean"]} & {r.source_id for r in manifests["test_clean"]}:
        raise ValueError("TRAIN and TEST source views overlap")


def _check_features(array, count):
    import numpy as np
    if array.shape != (count, 30, 400) or array.dtype != np.float32 or not np.isfinite(array).all():
        raise ValueError("Expected finite float32 (N,30,400) raw temporal potentials")


def _validated_fit(model, attempts, class_count=4):
    if model is None or len(attempts) != 1:
        raise RuntimeError("Reference classifier did not produce one converged fresh fit")
    record = attempts[0]
    iterations = record.get("n_iter", [])
    if (record.get("valid") is not True or record.get("status") != "validated" or
            record.get("cache_reused", False) or record.get("capped", False) or
            record.get("convergence_warnings") or record.get("max_iter") != 2000 or
            len(iterations) != class_count or any(not isinstance(n, int) or isinstance(n, bool) or n <= 0 or n >= 2000 for n in iterations) or
            list(model.classes_) != list(range(class_count))):
        raise RuntimeError("Invalid, cached, capped, or nonconverged reference classifier")
    return record


def _checkpoint_contract(path, expected_sha256, task_id, marker_required):
    """Reject wrong weights/task markers before constructing a visual model."""
    path = Path(path)
    if _hash(path) != expected_sha256:
        raise ValueError("Frozen checkpoint SHA256 does not match the requested control")
    if not marker_required:
        return None
    marker = path.with_suffix(".complete.json")
    if not marker.is_file():
        raise ValueError("Task-specific robust completion marker is required")
    payload = json.loads(marker.read_text(encoding="utf-8"))
    if (payload.get("dataset_mode") != task_id or payload.get("completed") is not True or
            payload.get("layer_idx") != 3 or payload.get("weight_file") != path.name):
        raise ValueError("Checkpoint completion marker task/layer/filename mismatch")
    return dict(path=str(marker), sha256=_hash(marker), payload=payload)


def run_control(output_dir, expected_checkpoint_sha256, data_root=None,
                weights_root=None, device="cuda", source_bundle_sha256=None, task_id="4class"):
    """Extract fresh clean features and fit exactly one bounded reference probe.

    Return a report with status ``complete`` or ``failed``. A valid result may
    differ from the historical score; no setting is changed to force agreement.
    """
    if (not isinstance(expected_checkpoint_sha256, str) or len(expected_checkpoint_sha256) != 64 or
            any(c not in "0123456789abcdef" for c in expected_checkpoint_sha256)):
        raise ValueError("An explicit lowercase SHA256 checkpoint identity is required")
    if device not in ("cuda", "cpu"):
        raise ValueError("Choose explicit cuda or cpu; no automatic device fallback")
    from vision.config import TASKS
    if task_id not in ("3class", "4class"):
        raise ValueError("Reference control task must be 3class or 4class")
    spec = TASKS[task_id]
    classes = tuple(spec.classes)
    counts = {split: spec.expected_counts[split] for split in COUNTS}
    class_count = len(classes)
    root = _claim_output(output_dir)
    started = time.perf_counter()
    report = dict(schema="vision_reference_control_v1", status="running", task=task_id,
                  profile="v31_reference", class_names=list(classes), expected_counts=counts,
                  expected_checkpoint_sha256=expected_checkpoint_sha256,
                  source_bundle_sha256=source_bundle_sha256, fresh_extraction=True,
                  fresh_classifier=True, snn_training=False, noisy_images=False,
                  svm=False, temporal_prefixes=False, decision_fitting=False, timings={})
    _write_json(root / "report.json", report)
    try:
        import joblib
        import numpy as np
        from PIL import Image
        import torch
        from vision.checkpoints import load_evaluation_checkpoint, state_sha256
        from vision.config import TASKS, resolve_roots
        from vision.data import build_manifest
        from vision.fit_backend import SubprocessFitter
        from vision.model import VisionModel
        from vision.preprocessing import S1Transform, SPYKETORCH_COMMIT

        torch.set_num_threads(2)
        torch.manual_seed(0)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(0)
        # The source workflow did not override backend precision/algorithm flags.
        # Preserve those defaults and record them instead of silently changing
        # convolution numerics for a historical control.
        report["torch_settings"] = dict(seed=0, cpu_threads=torch.get_num_threads(),
            deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
            cudnn_benchmark=torch.backends.cudnn.benchmark,
            cudnn_deterministic=torch.backends.cudnn.deterministic,
            cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
            cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32)
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable; refusing CPU fallback")
        installed = json.loads(importlib.metadata.distribution("SpykeTorch-miladmozafari").read_text("direct_url.json") or "{}")
        if installed.get("vcs_info", {}).get("commit_id") != SPYKETORCH_COMMIT:
            raise RuntimeError("Pinned SpykeTorch source provenance is required")
        data, weights = resolve_roots(data_root, weights_root)
        checkpoint_path = weights / spec.checkpoint_relative
        marker_contract = _checkpoint_contract(checkpoint_path, expected_checkpoint_sha256,
                                                 task_id, spec.marker_required)
        source = data / spec.data_subdir
        manifests = {"train_clean": build_manifest(source / "train", classes, "train_clean"),
                     "test_clean": build_manifest(source / "test", classes, "test_clean")}
        _validate_samples(manifests, classes=classes, counts=counts)
        model = VisionModel()
        checkpoint = load_evaluation_checkpoint(model, spec, weights, device=device)
        if checkpoint["checkpoint_sha256"] != expected_checkpoint_sha256:
            raise ValueError("Checkpoint changed during loading")
        if marker_contract and checkpoint["completion_marker"] != marker_contract["payload"]:
            raise ValueError("Robust completion marker changed during loading")
        initial_parameters = state_sha256(model)
        if model.training or any(p.requires_grad for p in model.parameters()):
            raise ValueError("Loaded visual weights must be frozen in evaluation mode")
        copy = root / "input_weights" / checkpoint_path.name
        copy.parent.mkdir()
        shutil.copyfile(checkpoint_path, copy)
        if _hash(copy) != expected_checkpoint_sha256:
            raise ValueError("Saved full Conv1-Conv3 checkpoint copy differs")
        if marker_contract:
            marker_copy = copy.with_suffix(".complete.json")
            shutil.copyfile(marker_contract["path"], marker_copy)
            if _hash(marker_copy) != marker_contract["sha256"]:
                raise ValueError("Copied robust completion marker differs")
            report["completion_marker_sha256"] = marker_contract["sha256"]
        transform = S1Transform("v31_reference")
        report.update(checkpoint=checkpoint, parameter_sha256_before=initial_parameters,
                      preprocessing=transform.metadata(), geometry=[30, 400, 15, 15], device=device,
                      versions={p: importlib.metadata.version(p) for p in
                                ("torch", "torchvision", "numpy", "Pillow", "scikit-learn", "joblib")})
        _write_json(root / "report.json", report)
        features, labels = {}, {}
        for split, rows in manifests.items():
            split_started = time.perf_counter()
            array = np.lib.format.open_memmap(root / f"temporal_potentials_{split}.npy", mode="w+",
                                             dtype=np.float32, shape=(len(rows), 30, 400))
            sample_rows = []
            print(f"REFERENCE_CONTROL extraction {split} START count={len(rows)}", flush=True)
            for index, sample in enumerate(rows):
                digest = _hash(sample.path)
                with Image.open(sample.path) as image:
                    if image.size != (256, 256):
                        raise ValueError("Original 256x256 clean image required: " + sample.path)
                    x = transform(image).to(device)
                with torch.inference_mode():
                    activity = model.extract_conv3(x)
                    if tuple(activity.potentials.shape) != (30, 400, 15, 15):
                        raise ValueError("Conv3 geometry differs from reference 15x15 geometry")
                    values = activity.potentials.amax(dim=(-2, -1)).detach().cpu().numpy()
                _check_features(values[None, ...], 1)
                array[index] = values
                sample_rows.append({**sample.to_dict(), "file_sha256": digest})
                if (index + 1) % 100 == 0 or index + 1 == len(rows):
                    print(f"{task_id} v31_reference {split}: {index + 1}/{len(rows)}", flush=True)
            array.flush()
            _check_features(array, len(rows))
            features[split] = array
            labels[split] = np.array([s.label for s in rows], dtype=np.int64)
            np.save(root / f"labels_{split}.npy", labels[split], allow_pickle=False)
            _write_json(root / f"samples_{split}.json", sample_rows)
            report["timings"][split + "_extraction_seconds"] = time.perf_counter() - split_started
        if (state_sha256(model) != initial_parameters or
                _checkpoint_contract(checkpoint_path, expected_checkpoint_sha256, task_id, spec.marker_required) != marker_contract):
            raise ValueError("Frozen model or input checkpoint changed during extraction")
        del activity, x, model
        if device == "cuda":
            torch.cuda.empty_cache()
        fit_started = time.perf_counter()
        print(f"Fitting linear diagnostic probes: {task_id}/v31_reference/temporal_potentials", flush=True)
        print("REFERENCE_CONTROL fitting ONLY fresh raw OVR LogReg", flush=True)
        fitter = SubprocessFitter(root / "_fit", options=dict(lr_wall_seconds=120,
                                   native_threads=1, resume=False, storage="dense"))
        classifier, attempts = fitter.fit("lr", features["train_clean"].reshape(counts["train_clean"], 12000),
            labels["train_clean"], np.array([r.source_id for r in manifests["train_clean"]]),
            (2000,), seed=0, context={"probe": f"fresh_{task_id}_reference_lr", "role": "full_clean_TRAIN"})
        report["timings"]["classifier_seconds"] = time.perf_counter() - fit_started
        report["fit_attempts"] = attempts
        _validated_fit(classifier, attempts, class_count=class_count)
        joblib.dump(classifier, root / "classifier.joblib")
        test_count = counts["test_clean"]
        test = features["test_clean"].reshape(test_count, 12000)
        predicted = np.asarray(classifier.predict(test), dtype=np.int64)
        scores = np.asarray(classifier.decision_function(test), dtype=np.float64)
        if predicted.shape != (test_count,) or scores.shape != (test_count, class_count) or not np.isfinite(scores).all() or not np.isin(predicted, range(class_count)).all():
            raise ValueError("Invalid task-specific classifier predictions")
        truth = labels["test_clean"]
        confusion = np.zeros((class_count, class_count), dtype=int)
        np.add.at(confusion, (truth, predicted), 1)
        correct = int(np.sum(truth == predicted))
        np.savez_compressed(root / "predictions_test_clean.npz", y_true=truth, y_pred=predicted, scores=scores)
        with (root / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["true/predicted", *classes])
            writer.writerows([name, *row] for name, row in zip(classes, confusion.tolist()))
        report.update(status="complete", valid=True, n_correct=correct, test_count=test_count,
                      accuracy=correct / test_count, confusion_matrix=confusion.tolist(),
                      predicted_counts={name: int(np.sum(predicted == i)) for i, name in enumerate(classes)},
                      predicted_frequency={name: float(np.mean(predicted == i)) for i, name in enumerate(classes)},
                      support={name: int(np.sum(truth == i)) for i, name in enumerate(classes)},
                      recall={name: float(confusion[i, i] / np.sum(truth == i)) for i, name in enumerate(classes)},
                      zero_feature_fraction=float(np.mean(~np.any(test != 0, axis=1))),
                      zero_feature_fraction_by_class={name: float(np.mean(~np.any(test[truth == i] != 0, axis=1))) for i, name in enumerate(classes)},
                      zero_feature_fraction_by_split={split: float(np.mean(~np.any(values.reshape(len(values), -1) != 0, axis=1))) for split, values in features.items()},
                      bias_note="Recall and prediction frequencies describe the frozen vision plus trained readout; they do not establish a causal SNN mechanism.",
                      feature_shape=[30, 400], fit_data="all clean TRAIN only",
                      historical_comparison_applicable=task_id == "4class",
                      parameter_sha256_after=initial_parameters,
                      classifier_settings=dict(C=1, penalty="l2", solver="liblinear", multiclass="OVR",
                        scaling="none", class_weight=None, fit_intercept=True, tol=1e-4,
                        max_iter=2000, seed=0, native_threads=1, wall_seconds=120,
                        exact_TRAIN_zero_columns_removed=True))
        if task_id == "4class":
            report.update(historical_accuracy=140 / 144, historical_accuracy_matches=correct == 140,
                          historical_confusion_matches=confusion.tolist() == REFERENCE_CONFUSION)
        report["timings"]["total_seconds"] = time.perf_counter() - started
        report["artifacts"] = {p.relative_to(root).as_posix(): dict(bytes=p.stat().st_size, sha256=_hash(p))
            for p in sorted(root.rglob("*")) if p.is_file() and "_fit" not in p.relative_to(root).parts
            and p.name not in ("report.json", "fresh_run.lock")}
        _write_json(root / "report.json", report)
        print(f"REFERENCE_CONTROL COMPLETE {correct}/{test_count} accuracy={correct / test_count:.8f}", flush=True)
    except Exception as exc:
        for key in ("accuracy", "n_correct", "confusion_matrix", "predicted_frequency", "predicted_counts", "recall", "support"):
            report.pop(key, None)
        report.update(status="failed", valid=False, error_type=type(exc).__name__, error=str(exc))
        report["timings"]["total_seconds"] = time.perf_counter() - started
        _write_json(root / "report.json", report)
        print(f"REFERENCE_CONTROL FAILED {type(exc).__name__}: {exc}", flush=True)
    return report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--expected-checkpoint-sha256", required=True)
    parser.add_argument("--data-root")
    parser.add_argument("--weights-root")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--task-id", choices=("3class", "4class"), default="4class")
    args = parser.parse_args()
    result = run_control(args.output_dir, args.expected_checkpoint_sha256, args.data_root, args.weights_root, args.device, task_id=args.task_id)
    raise SystemExit(0 if result["status"] == "complete" else 1)
