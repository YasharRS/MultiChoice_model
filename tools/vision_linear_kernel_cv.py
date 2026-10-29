"""Exploratory raw linear C-SVC quality probe with TRAIN-only source-group CV.

This is OVO hinge loss with unregularized intercepts. It is a different
objective from the standardized squared-hinge LinearSVC reference. No scaling
is fitted and TEST never selects C. The caller owns the whole-process wall cap.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import time
import warnings

if __package__:
    from .vision_fit_benchmark_core import DATA_NAMES, file_hash, load_data, write_json
else:
    from vision_fit_benchmark_core import DATA_NAMES, file_hash, load_data, write_json


C_GRID = (.03, .1, .3, 1., 2.4, 10.)
OBJECTIVE = "ALTERNATIVE raw linear-kernel C-SVC; OVO L1 hinge and unregularized intercept; different from standardized LinearSVC squared hinge"


def _now():
    return datetime.now(timezone.utc).isoformat()


def load_groups(path, labels):
    import numpy as np
    if path is None:
        return np.arange(len(labels)), dict(source="one_group_per_training_row", assumed_independent=True,
            note="No source JSON supplied; source-level independence is an explicit assumption")
    values = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(values, list) or len(values) != len(labels):
        raise ValueError("Source JSON must align one-to-one with TRAIN rows")
    groups = []
    for index, item in enumerate(values):
        if not isinstance(item, dict):
            raise ValueError("Source rows must be objects")
        sample = item.get("sample", item)
        if not isinstance(sample, dict) or not isinstance(sample.get("source_id"), str) or not sample["source_id"]:
            raise ValueError("Each TRAIN sample needs a nonempty source_id")
        if "label" in sample and sample["label"] != int(labels[index]):
            raise ValueError("Source JSON labels do not match TRAIN row order")
        groups.append(sample["source_id"])
    return np.asarray(groups), dict(source=str(Path(path).resolve()), assumed_independent=False,
                                    sha256=file_hash(path), unique_groups=len(set(groups)))


def _fit(gram, labels, c, max_iter):
    import numpy as np
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.svm import SVC
    model = SVC(C=float(c), kernel="precomputed", max_iter=max_iter, tol=1e-3,
                probability=False, decision_function_shape="ovr", random_state=0)
    started = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(gram, labels)
    iterations = np.asarray(model.n_iter_, dtype=int).reshape(-1).tolist()
    warning_list = [dict(category=item.category.__name__, message=str(item.message)) for item in caught]
    valid = (not any(issubclass(item.category, ConvergenceWarning) or item.category.__name__ == "LinAlgWarning" for item in caught)
             and model.fit_status_ == 0 and not any(n >= max_iter for n in iterations)
             and np.isfinite(model.dual_coef_).all() and np.isfinite(model.intercept_).all())
    return model, dict(valid=bool(valid), status="converged" if valid else "nonconverged",
                      fit_seconds=time.perf_counter() - started, n_iter=iterations,
                      fit_status=int(model.fit_status_), warnings=warning_list, balanced_accuracy=None)


def select_c_from_gram(gram, labels, groups, *, progress=None, max_iter=20000):
    """Select using TRAIN only; this function has no held-out TEST argument."""
    import numpy as np
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import StratifiedGroupKFold
    labels, groups = np.asarray(labels), np.asarray(groups)
    if (gram.shape != (len(labels), len(labels)) or groups.shape != labels.shape
            or not np.isfinite(gram).all() or not isinstance(max_iter, int) or isinstance(max_iter, bool) or max_iter <= 0):
        raise ValueError("Invalid TRAIN Gram, groups or iteration cap")
    classes = np.unique(labels)
    if len(classes) < 2 or any(len(np.unique(groups[labels == value])) < 5 for value in classes):
        raise ValueError("Five-fold group CV needs at least five source groups per class")
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    splits = list(splitter.split(np.zeros((len(labels), 1)), labels, groups))
    fold_identity = []
    for index, (training, validation) in enumerate(splits, 1):
        if set(groups[training]) & set(groups[validation]):
            raise ValueError("Training and validation source groups overlap")
        if set(np.unique(labels[training])) != set(classes) or set(np.unique(labels[validation])) != set(classes):
            raise ValueError("Each TRAIN fold must contain all classes")
        fold_identity.append(dict(fold=index, train_indices=training.tolist(), validation_indices=validation.tolist(),
                                  train_groups=int(len(np.unique(groups[training]))),
                                  validation_groups=int(len(np.unique(groups[validation]))), source_groups_disjoint=True))
    result = dict(metric="mean_validation_balanced_accuracy", folds=5, seed=0, C_grid=list(C_GRID),
                  tie_break="smaller C within absolute score tolerance 1e-12", folds_identity=fold_identity,
                  candidates=[], selected_C=None, selected_validation_balanced_accuracy=None)
    best_score = -math.inf
    for c in C_GRID:
        candidate = dict(C=c, valid=False, mean_balanced_accuracy=None, folds=[])
        result["candidates"].append(candidate)
        for number, (training, validation) in enumerate(splits, 1):
            if progress:
                progress(result, dict(phase="fitting_fold", C=c, fold=number, measured_at=_now()))
            started = time.perf_counter()
            model, fold = _fit(gram[np.ix_(training, training)], labels[training], c, max_iter)
            fold["fold"] = number
            if fold["valid"]:
                predicted = model.predict(gram[np.ix_(validation, training)])
                scores = model.decision_function(gram[np.ix_(validation, training)])
                if np.isfinite(scores).all():
                    fold["balanced_accuracy"] = float(balanced_accuracy_score(labels[validation], predicted))
                else:
                    fold.update(valid=False, status="nonfinite_predictions")
            fold["wall_seconds"] = time.perf_counter() - started
            candidate["folds"].append(fold)
            if progress:
                progress(result, dict(phase="finished_fold", C=c, fold=number, valid=fold["valid"],
                                      fit_seconds=fold["fit_seconds"], measured_at=_now()))
        candidate["valid"] = all(fold["valid"] for fold in candidate["folds"])
        if candidate["valid"]:
            score = float(np.mean([fold["balanced_accuracy"] for fold in candidate["folds"]]))
            candidate["mean_balanced_accuracy"] = score
            if score > best_score + 1e-12:
                best_score = score
                result.update(selected_C=c, selected_validation_balanced_accuracy=score)
    return result


def predict_backup(bundle, features):
    import numpy as np
    if not bundle.get("valid_for_evaluation"):
        raise ValueError("This fit is not valid for evaluation")
    x = np.asarray(features, dtype=np.float64).reshape(len(features), -1)
    if x.shape[1] != bundle["train_basis"].shape[1] or not np.isfinite(x).all():
        raise ValueError("Prediction feature geometry/values differ")
    return bundle["model"].predict(x @ bundle["train_basis"].T)


def run_cv(data_dir, output_dir, groups_path=None, *, max_iter=20000):
    import joblib
    import numpy as np
    import sklearn
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
    from threadpoolctl import threadpool_limits
    output = Path(output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a new empty output directory")
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    train, labels, test, test_labels = load_data(data_dir)
    groups, group_info = load_groups(groups_path, labels)
    report = dict(schema="vision_raw_linear_kernel_group_cv_v1", status="running", valid=False,
                  started_at=_now(), objective=OBJECTIVE, preprocessing="raw features; no learned transform",
                  selection_data="TRAIN group CV only; clean TEST used only after C selection",
                  scope="Exploratory quality probe, not an equivalent replacement for the reference SVM",
                  max_iter=max_iter, groups=group_info, train_shape=list(train.shape), test_shape=list(test.shape),
                  class_order=np.unique(labels).tolist(), sklearn_version=sklearn.__version__, numpy_version=np.__version__,
                  native_threads=1, hardware=dict(system=platform.system(), processor=platform.processor(), logical_cpus=os.cpu_count()),
                  data_sha256={name: file_hash(Path(data_dir) / name) for name in DATA_NAMES},
                  test_accuracy=None, test_balanced_accuracy=None)
    write_json(output / "report.json", report)
    with threadpool_limits(limits=1):
        gram_started = time.perf_counter()
        # A fixed raw linear kernel has no fitted preprocessing. Reusing its
        # entries is equivalent to recomputing each fold's train/cross kernels.
        gram = train @ train.T
        report.update(train_gram_seconds=time.perf_counter() - gram_started, train_gram_bytes=int(gram.nbytes))
        def progress(cv, current):
            report["cv"] = cv
            write_json(output / "progress.json", current)
            write_json(output / "report.json", report)
            print(f"LINEAR_CV {current['phase']} C={current['C']:g} fold={current['fold']}/5", flush=True)
        cv = select_c_from_gram(gram, labels, groups, progress=progress, max_iter=max_iter)
        report["cv"] = cv
        if cv["selected_C"] is None:
            report.update(status="no_valid_candidate", ended_at=_now(), total_seconds=time.perf_counter() - started)
            write_json(output / "report.json", report)
            return report
        model, final_fit = _fit(gram, labels, cv["selected_C"], max_iter)
        report["final_fit"] = final_fit
        valid = final_fit["valid"]
        if valid:
            inference_started = time.perf_counter()
            test_gram = test @ train.T
            predictions = model.predict(test_gram)
            scores = model.decision_function(test_gram)
            valid = bool(np.isfinite(scores).all())
            report["test_inference_seconds"] = time.perf_counter() - inference_started
            if valid:
                report.update(test_accuracy=float(accuracy_score(test_labels, predictions)),
                    test_balanced_accuracy=float(balanced_accuracy_score(test_labels, predictions)),
                    test_confusion_matrix=confusion_matrix(test_labels, predictions, labels=model.classes_).tolist())
                np.savez_compressed(output / "predictions.npz", test_predictions=predictions, test_scores=scores)
        bundle = dict(schema="vision_raw_linear_kernel_cv_backup_v1", model=model,
                      train_basis=np.ascontiguousarray(train), valid_for_evaluation=valid, selected_C=cv["selected_C"],
                      objective=OBJECTIVE, data_sha256=report["data_sha256"], source_groups=groups,
                      sklearn_version=sklearn.__version__, numpy_version=np.__version__)
        model_started = time.perf_counter()
        temporary = output / "model.joblib.part"
        joblib.dump(bundle, temporary, compress=3)
        os.replace(temporary, output / "model.joblib")
        report.update(model_backup_seconds=time.perf_counter() - model_started,
                      model_backup=dict(path=str(output / "model.joblib"), bytes=(output / "model.joblib").stat().st_size,
                                        sha256=file_hash(output / "model.joblib")))
    report.update(valid=valid, status="converged" if valid else "nonconverged_final_fit",
                  ended_at=_now(), total_seconds=time.perf_counter() - started)
    write_json(output / "report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--groups", type=Path, help="Aligned cache/samples_train_clean.json source IDs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    run_cv(args.data, args.output, args.groups)


if __name__ == "__main__":
    main()
