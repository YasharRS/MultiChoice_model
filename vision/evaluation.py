"""Linear diagnostic probes for frozen visual features.

These classifiers measure visual information. Their scores are not firing rates,
confidence reports, or inputs to a Wang decision circuit.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import time
import warnings
from pathlib import Path
from typing import Callable, Sequence

import joblib
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    for retry in range(20):
        try:
            temporary.replace(path)
            break
        except PermissionError:
            if retry == 19:
                raise
            time.sleep(.01)


def _safe_name(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ValueError(f"Unsafe report name: {value!r}")
    return value


def _features(value: np.ndarray, name: str, shape: tuple[int, int] | None = None) -> np.ndarray:
    value = np.asarray(value)
    if value.ndim != 3 or value.shape[0] == 0 or min(value.shape[1:]) == 0:
        raise ValueError(f"{name} must have nonempty shape (N,T,K), got {value.shape}")
    if shape is not None and tuple(value.shape[1:]) != shape:
        raise ValueError(f"{name} geometry differs from training: {value.shape[1:]} != {shape}")
    if not np.isfinite(value).all():
        raise ValueError(f"{name} contains non-finite features")
    return value


def _labels(value: np.ndarray, n: int, classes: int, name: str) -> np.ndarray:
    value = np.asarray(value)
    if value.shape != (n,) or not np.issubdtype(value.dtype, np.integer):
        raise ValueError(f"{name} must contain {n} integer labels")
    if np.any((value < 0) | (value >= classes)):
        raise ValueError(f"{name} contains labels outside [0,{classes})")
    return value.astype(np.int64, copy=False)


def _flatten(value: np.ndarray) -> np.ndarray:
    # Float64 also prevents unsigned event-count arithmetic in the probe pipeline.
    return np.asarray(value, dtype=np.float64).reshape(len(value), -1)


def _iterations(model: object) -> list[int]:
    if isinstance(model, Pipeline):
        return _iterations(model.steps[-1][1])
    if isinstance(model, OneVsRestClassifier):
        return [n for estimator in model.estimators_ for n in _iterations(estimator)]
    return np.asarray(getattr(model, "n_iter_", []), dtype=int).reshape(-1).tolist()


def _checked_fit(
    factory: Callable[[int], object],
    x: np.ndarray,
    y: np.ndarray,
    iteration_limits: Sequence[int],
) -> tuple[object | None, list[dict]]:
    """Retry only numerical optimization; never accept a warned/capped fit."""
    attempts = []
    for limit in iteration_limits:
        model = factory(int(limit))
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(x, y)
            messages = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
            counts = _iterations(model)
            capped = any(n >= int(limit) for n in counts)
            valid = not messages and not capped
            attempts.append({"max_iter": int(limit), "n_iter": counts,
                             "convergence_warnings": messages, "capped": capped, "valid": valid})
            if valid:
                return model, attempts
        except (ValueError, FloatingPointError, ArithmeticError) as exc:
            attempts.append({"max_iter": int(limit), "valid": False,
                             "error": f"{type(exc).__name__}: {exc}"})
    return None, attempts


def _lr_factory(seed: int) -> Callable[[int], OneVsRestClassifier]:
    # Explicit OVR preserves the v31 semantics when sklearn removes multi_class.
    return lambda limit: OneVsRestClassifier(LogisticRegression(
        C=1.0, penalty="l2", solver="liblinear", fit_intercept=True,
        class_weight=None, tol=1e-4, max_iter=limit, random_state=seed,
    ), n_jobs=1)


def _svm_factory(c: float, seed: int) -> Callable[[int], Pipeline]:
    return lambda limit: Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LinearSVC(C=c, penalty="l2", loss="squared_hinge", dual=True,
                                 fit_intercept=True, class_weight=None, tol=1e-4,
                                 max_iter=limit, random_state=seed)),
    ])


def _select_svm(
    x: np.ndarray, y: np.ndarray, groups: np.ndarray, c_grid: Sequence[float],
    cv_folds: int, seed: int, iteration_limits: Sequence[int],
) -> tuple[object | None, dict]:
    result = {"selection_metric": "mean_validation_balanced_accuracy", "seed": seed,
              "cv_folds": cv_folds, "candidates": [], "splits": []}
    if cv_folds < 2:
        raise ValueError("cv_folds must be at least two")
    grid = sorted(set(float(c) for c in c_grid))
    if not grid or any(not np.isfinite(c) or c <= 0 for c in grid):
        raise ValueError("svm_c_grid must contain positive, finite values")
    try:
        for label in np.unique(y):
            if len(np.unique(groups[y == label])) < cv_folds:
                raise ValueError(f"Class {label} has fewer than {cv_folds} independent source groups")
        splitter = StratifiedGroupKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
        splits = list(splitter.split(x, y, groups))
        for train, validation in splits:
            if set(groups[train]).intersection(groups[validation]):
                raise ValueError("Source groups overlap between training and validation")
            if not np.array_equal(np.unique(y[train]), np.unique(y)):
                raise ValueError("A training fold is missing a class")
            if not np.array_equal(np.unique(y[validation]), np.unique(y)):
                raise ValueError("A validation fold is missing a class")
            result["splits"].append({"train_indices": train.tolist(),
                                      "validation_indices": validation.tolist()})
    except ValueError as exc:
        result.update(status="failed", reason=str(exc))
        return None, result

    best_c, best_score = None, -np.inf
    for c in grid:
        candidate = {"C": c, "folds": [], "valid": True}
        scores = []
        for train, validation in splits:
            model, attempts = _checked_fit(_svm_factory(c, seed), x[train], y[train], iteration_limits)
            fold = {"fit_attempts": attempts, "valid": model is not None}
            if model is None:
                candidate["valid"] = False
                candidate["folds"].append(fold)
                break
            score = float(balanced_accuracy_score(y[validation], model.predict(x[validation])))
            scores.append(score)
            fold["balanced_accuracy"] = score
            candidate["folds"].append(fold)
        if candidate["valid"]:
            score = float(np.mean(scores))
            candidate["mean_balanced_accuracy"] = score
            # Ascending C order plus this tolerance implements the smaller-C tie rule.
            if score > best_score + 1e-12:
                best_c, best_score = c, score
        result["candidates"].append(candidate)
    if best_c is None:
        result.update(status="failed", reason="No SVM candidate converged in every training fold")
        return None, result
    model, attempts = _checked_fit(_svm_factory(best_c, seed), x, y, iteration_limits)
    result.update(selected_C=best_c, selected_validation_balanced_accuracy=best_score,
                  final_fit_attempts=attempts, status="validated" if model is not None else "failed")
    if model is None:
        result["reason"] = "Selected SVM did not converge when refitted on all training data"
    return model, result


def _summary(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return {"n": 0, "mean": None, "median": None, "q25": None, "q75": None}
    return {"n": int(len(values)), "mean": float(values.mean()), "median": float(np.median(values)),
            "q25": float(np.quantile(values, .25)), "q75": float(np.quantile(values, .75))}


def _scores(model: object, x: np.ndarray, classes: int) -> np.ndarray:
    score = np.asarray(model.decision_function(x), dtype=np.float64)
    if classes == 2 and score.ndim == 1:
        score = np.column_stack((-score, score))
    if score.shape != (len(x), classes) or not np.isfinite(score).all():
        raise ValueError("Classifier returned invalid class scores")
    if not np.array_equal(model.classes_, np.arange(classes)):
        raise ValueError("Classifier class columns do not match the recorded class order")
    return score


def classification_metrics(
    y: np.ndarray, predictions: np.ndarray, scores: np.ndarray,
    raw_features: np.ndarray, class_names: Sequence[str],
) -> dict:
    """Forced-choice accuracy includes inactive inputs; inactivity is separate."""
    c = len(class_names)
    labels = np.arange(c)
    matrix = confusion_matrix(y, predictions, labels=labels)
    totals = matrix.sum(axis=1)
    recall = np.divide(np.diag(matrix), totals, out=np.zeros(c, dtype=float), where=totals > 0)
    flat = np.asarray(raw_features).reshape(len(y), -1)
    inactive = np.all(flat == 0, axis=1)
    magnitude = np.linalg.norm(flat.astype(np.float64, copy=False), axis=1)
    competitors = scores.copy()
    competitors[np.arange(len(y)), y] = -np.inf
    margin = scores[np.arange(len(y)), y] - competitors.max(axis=1)
    return {
        "n": int(len(y)), "accuracy": float(accuracy_score(y, predictions)),
        "macro_f1": float(f1_score(y, predictions, labels=labels, average="macro", zero_division=0)),
        "confusion_matrix": matrix.tolist(), "class_names": list(class_names),
        "recall": {name: float(recall[i]) if totals[i] else None for i, name in enumerate(class_names)},
        "predicted_frequency": {name: float(np.mean(predictions == i)) for i, name in enumerate(class_names)},
        "zero_feature_fraction": float(inactive.mean()), "feature_l2_magnitude": _summary(magnitude),
        "true_class_margin": _summary(margin),
        "by_class": {name: {"n": int(np.sum(y == i)),
                             "zero_feature_fraction": float(inactive[y == i].mean()) if np.any(y == i) else None,
                             "feature_l2_magnitude": _summary(magnitude[y == i]),
                             "true_class_margin": _summary(margin[y == i])}
                     for i, name in enumerate(class_names)},
    }


def _evaluate_model(
    model: object, evaluations: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    class_names: Sequence[str], directory: Path,
) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    results = {}
    rows = []
    for split, (raw, y, noise) in evaluations.items():
        x = _flatten(raw)
        predictions = np.asarray(model.predict(x), dtype=np.int64)
        scores = _scores(model, x, len(class_names))
        metrics = classification_metrics(y, predictions, scores, raw, class_names)
        metrics["by_noise"] = {}
        for level in sorted(np.unique(noise)):
            mask = noise == level
            per_level = classification_metrics(y[mask], predictions[mask], scores[mask], raw[mask], class_names)
            key = f"{float(level):.6g}"
            metrics["by_noise"][key] = per_level
            for name in class_names:
                rows.append({"split": split, "noise_level": float(level), "class": name,
                             "n": per_level["by_class"][name]["n"], "accuracy": per_level["accuracy"],
                             "recall": per_level["recall"][name],
                             "predicted_frequency": per_level["predicted_frequency"][name],
                             "zero_feature_fraction": per_level["by_class"][name]["zero_feature_fraction"]})
        np.savez_compressed(directory / f"predictions_{split}.npz", y_true=y, y_pred=predictions,
                            scores=scores, noise_levels=noise)
        results[split] = metrics
    _write_json(directory / "metrics.json", results)
    with (directory / "metrics_by_noise.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["split"])
        writer.writeheader()
        writer.writerows(rows)
    return results


def _figure(figsize: tuple[float, float]):
    # Use a local noninteractive canvas without changing a notebook's backend.
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=figsize)
    FigureCanvasAgg(figure)
    return figure, figure.subplots()


def _plot_results(results: dict, directory: Path, title: str) -> None:

    points = []
    for split, metrics in results.items():
        for level, item in metrics["by_noise"].items():
            fig, ax = _figure((5.5, 4.5))
            matrix = np.asarray(item["confusion_matrix"])
            ax.imshow(matrix, cmap="Blues")
            for row in range(len(matrix)):
                for column in range(len(matrix)):
                    ax.text(column, row, str(matrix[row, column]), ha="center", va="center")
            names = item["class_names"]
            ax.set(xticks=np.arange(len(names)), yticks=np.arange(len(names)),
                   xticklabels=names, yticklabels=names, xlabel="Predicted class", ylabel="True class",
                   title=f"{title}: {split}, noise={level}, accuracy={item['accuracy']:.3f}")
            for label in ax.get_xticklabels():
                label.set_rotation(35)
                label.set_ha("right")
            fig.tight_layout()
            fig.savefig(directory / f"confusion_{split}_noise_{level}.png", dpi=130)
            fig.clear()
            points.append((float(level), split, item))
    if points:
        points.sort(key=lambda p: (p[0], p[1]))
        fig, ax = _figure((7, 4.5))
        ax.plot([p[0] for p in points], [p[2]["accuracy"] for p in points], "o-", label="Overall accuracy")
        for name in points[0][2]["class_names"]:
            ax.plot([p[0] for p in points], [p[2]["recall"][name] for p in points], "o--", label=name)
        ax.set(xlabel="Fraction of foreground pixels replaced by gray", ylabel="Accuracy / class recall",
               ylim=(-.02, 1.02), title=title)
        ax.grid(alpha=.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(directory / "accuracy_by_noise.png", dpi=130)
        fig.clear()


def evaluate_representation(
    train_x: np.ndarray, train_y: np.ndarray,
    evaluations: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    class_names: Sequence[str], output_dir: Path, groups: np.ndarray,
    prefixes: Sequence[int] = (5, 10, 15, 20, 25, 30), seed: int = 0,
    svm_c_grid: Sequence[float] = (.03, .1, .3, 1, 2.4, 10), cv_folds: int = 5,
    svm_iterations: Sequence[int] = (20000, 100000), run_temporal: bool = True,
    run_label: str = "full", representation_name: str = "Conv3",
    fit_backend: str = "legacy", fit_options: dict | None = None,
) -> dict:
    """Fit training-only linear probes, then reuse them unchanged for every test set.

    ``validated`` means the solver converged, not that the scientific model is
    validated. No classifier score is converted to a neural rate or confidence.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if run_label not in ("full", "smoke"):
        raise ValueError("run_label must be full or smoke")
    scope_title = " [DEVELOPMENT SUBSET / SMOKE]" if run_label == "smoke" else ""
    names = list(class_names)
    if len(names) < 2 or len(set(names)) != len(names):
        raise ValueError("class_names must contain distinct class names")
    train_x = _features(train_x, "train_x")
    train_y = _labels(train_y, len(train_x), len(names), "train_y")
    if not np.array_equal(np.unique(train_y), np.arange(len(names))):
        raise ValueError("Training data must contain every recorded class")
    groups = np.asarray(groups)
    if groups.shape != (len(train_y),):
        raise ValueError("groups must contain one source-image group per training sample")
    if not evaluations:
        raise ValueError("At least one evaluation split is required")
    checked_evaluations = {}
    for split, (x, y, noise) in evaluations.items():
        _safe_name(split)
        x = _features(x, split, tuple(train_x.shape[1:]))
        y = _labels(y, len(x), len(names), split)
        noise = np.asarray(noise, dtype=float)
        if noise.shape != (len(x),) or not np.isfinite(noise).all() or np.any((noise < 0) | (noise > 1)):
            raise ValueError(f"Invalid noise levels in {split}")
        checked_evaluations[split] = (x, y, noise)
    x = _flatten(train_x)
    report = {"schema_version": 1, "run_kind": run_label, "representation_name": representation_name,
              "class_names": names, "training_samples": len(train_y),
              "feature_shape": list(train_x.shape[1:]), "seed": seed,
              "fit_data": "clean TRAIN only", "validation_scope": "solver convergence and training-fold selection",
              "training_feature_sha256": hashlib.sha256(x.tobytes()).hexdigest(), "probes": {}, "temporal": []}
    if fit_backend not in ("legacy", "subprocess"):
        raise ValueError("fit_backend must be legacy or subprocess")
    if fit_backend == "subprocess":
        return _evaluate_bounded(train_x, train_y, checked_evaluations, names, output_dir, groups,
            prefixes, seed, svm_c_grid, cv_folds, svm_iterations, run_temporal, representation_name,
            scope_title, report, fit_options)
    if fit_options:
        raise ValueError("fit_options require the opt-in subprocess backend")

    lr, attempts = _checked_fit(_lr_factory(seed), x, train_y, (2000, 10000))
    lr_report = {"status": "validated" if lr is not None else "failed", "fit_attempts": attempts,
                 "settings": {"C": 1.0, "penalty": "l2", "solver": "liblinear", "multiclass": "OVR",
                              "scaling": "none", "reference_max_iter": 2000, "tol": 1e-4, "seed": seed}}
    if lr is not None:
        directory = output_dir / "legacy_lr"
        lr_report["evaluations"] = _evaluate_model(lr, checked_evaluations, names, directory)
        lr_report["train_accuracy"] = float(accuracy_score(train_y, lr.predict(x)))
        joblib.dump(lr, directory / "model.joblib")
        _plot_results(lr_report["evaluations"], directory, representation_name + " - raw linear LogReg" + scope_title)
    report["probes"]["legacy_lr"] = lr_report

    svm, cv_report = _select_svm(x, train_y, groups, svm_c_grid, cv_folds, seed, svm_iterations)
    _write_json(output_dir / "svm_training_cv.json", cv_report)
    svm_report = {"status": cv_report["status"], "cross_validation": cv_report}
    if svm is not None:
        directory = output_dir / "linear_svm"
        svm_report["evaluations"] = _evaluate_model(svm, checked_evaluations, names, directory)
        svm_report["train_accuracy"] = float(accuracy_score(train_y, svm.predict(x)))
        joblib.dump(svm, directory / "model.joblib")
        _plot_results(svm_report["evaluations"], directory, representation_name + " - standardized linear SVM" + scope_title)
    report["probes"]["linear_svm"] = svm_report

    if run_temporal:
        for prefix in sorted(set(int(t) for t in prefixes)):
            if prefix < 1 or prefix > train_x.shape[1]:
                raise ValueError(f"Prefix {prefix} is outside the available latency bins")
            prefix_x = _flatten(train_x[:, :prefix])
            model, prefix_attempts = _checked_fit(_lr_factory(seed), prefix_x, train_y, (2000, 10000))
            item = {"prefix_bins": prefix, "status": "validated" if model is not None else "failed",
                    "fit_attempts": prefix_attempts}
            if model is not None:
                directory = output_dir / "temporal" / f"prefix_{prefix:02d}"
                subset = {split: (a[:, :prefix], y, noise) for split, (a, y, noise) in checked_evaluations.items()}
                item["evaluations"] = _evaluate_model(model, subset, names, directory)
                joblib.dump(model, directory / "model.joblib")
            report["temporal"].append(item)
        _plot_temporal(report["temporal"], output_dir, " | " + representation_name + scope_title)
    _write_json(output_dir / "report.json", report)
    return report


def _evaluate_bounded(train_x, train_y, evaluations, names, output_dir, groups,
                      prefixes, seed, c_grid, folds, svm_iterations, run_temporal,
                      representation_name, scope_title, report, options):
    """Persist useful LR/prefix results before bounded grouped SVM diagnostics."""
    import shutil
    from .fit_backend import SubprocessFitter
    fitter = SubprocessFitter(output_dir / "_fit_cache", options,
                              event_counts=np.issubdtype(train_x.dtype, np.integer))
    report.update(fit_backend="subprocess", fit_options=fitter.options, status="running")
    def persist(phase):
        report["phase"] = phase
        _write_json(output_dir / "report.json", report)
        _write_json(output_dir / "fit_progress.json", dict(phase=phase, fit_backend="subprocess"))
        print(f"VISION_EVALUATION {representation_name}: {phase}", flush=True)
    def evaluate_and_checkpoint(model, sets, directory, title):
        directory.mkdir(parents=True, exist_ok=True)
        temporary = directory / "model.joblib.tmp"
        joblib.dump(model, temporary)
        temporary.replace(directory / "model.joblib")
        print(f"VISION_EVALUATION model checkpoint: {directory.name}; evaluating clean/noisy splits", flush=True)
        result = _evaluate_model(model, sets, names, directory)
        print(f"VISION_EVALUATION metrics saved: {directory.name}; plotting", flush=True)
        _plot_results(result, directory, title + scope_title)
        return result
    persist("full_LR")
    x = _flatten(train_x)
    lr, attempts = fitter.fit("lr", x, train_y, groups, (2000, 10000), seed=seed, context=dict(probe="legacy_lr", prefix_bins=train_x.shape[1]))
    lr_report = dict(status="validated" if lr is not None else "failed", fit_attempts=attempts,
        settings=dict(C=1.0, penalty="l2", solver="liblinear", multiclass="OVR", scaling="none",
                      reference_max_iter=2000, tol=1e-4, seed=seed,
                      exact_train_zero_columns_removed=True, storage=fitter.storage))
    report["probes"]["legacy_lr"] = lr_report
    if lr is not None:
        lr_report["evaluations"] = evaluate_and_checkpoint(lr, evaluations, output_dir / "legacy_lr",
                                                          representation_name + " - raw linear LogReg")
        lr_report["train_accuracy"] = float(accuracy_score(train_y, lr.predict(x)))
    persist("LR_saved")
    if run_temporal:
        for prefix in sorted(set(int(value) for value in prefixes)):
            if not 1 <= prefix <= train_x.shape[1]:
                raise ValueError("Temporal prefix outside available ordered bins")
            persist(f"prefix_{prefix}")
            directory = output_dir / "temporal" / f"prefix_{prefix:02d}"
            if prefix == train_x.shape[1]:
                item = dict(prefix_bins=prefix, status=lr_report["status"], fit_attempts=attempts,
                            reused_full_LR=True)
                if lr is not None:
                    directory.mkdir(parents=True, exist_ok=True)
                    for path in (output_dir / "legacy_lr").iterdir():
                        if path.name == "model.joblib" or path.name.startswith("predictions_") or path.name.startswith("metrics"):
                            shutil.copy2(path, directory / path.name)
                    item["evaluations"] = lr_report["evaluations"]
            else:
                prefix_x = _flatten(train_x[:, :prefix])
                model, prefix_attempts = fitter.fit("lr", prefix_x, train_y, groups, (2000, 10000),
                    seed=seed, context=dict(probe="temporal_LR", prefix_bins=prefix))
                item = dict(prefix_bins=prefix, status="validated" if model is not None else "failed",
                            fit_attempts=prefix_attempts)
                if model is not None:
                    sets = {split: (raw[:, :prefix], labels, noise) for split, (raw, labels, noise) in evaluations.items()}
                    item["evaluations"] = evaluate_and_checkpoint(model, sets, directory,
                        representation_name + f" - raw LogReg prefix {prefix}")
            report["temporal"].append(item)
            persist(f"prefix_{prefix}_saved")
        _plot_temporal(report["temporal"], output_dir, " | " + representation_name + scope_title)
    persist("grouped_SVM_search")
    svm, cv = fitter.select_svm(x, train_y, groups, c_grid, folds, seed, svm_iterations, output_dir / "svm_training_cv.json")
    svm_report = dict(status=cv["status"], cross_validation=cv)
    report["probes"]["linear_svm"] = svm_report
    if svm is not None:
        svm_report["evaluations"] = evaluate_and_checkpoint(svm, evaluations, output_dir / "linear_svm",
                                                            representation_name + " - standardized linear SVM")
        svm_report["train_accuracy"] = float(accuracy_score(train_y, svm.predict(x)))
    report["status"] = "complete"
    persist("complete")
    return report


def _plot_temporal(temporal: list[dict], directory: Path, scope_title: str = "") -> None:
    curves = {}
    for item in temporal:
        if item["status"] != "validated":
            continue
        for split, metrics in item["evaluations"].items():
            for level, per_level in metrics["by_noise"].items():
                curves.setdefault((split, level), []).append((item["prefix_bins"], per_level["accuracy"]))
    if not curves:
        return
    fig, ax = _figure((7, 4.5))
    for (split, level), points in sorted(curves.items()):
        ax.plot([p[0] for p in points], [p[1] for p in points], "o-", label=f"{split}, noise={level}")
    ax.set(xlabel="Available latency-code bins (not milliseconds)", ylabel="Linear decoding accuracy",
           ylim=(-.02, 1.02), title="Clean-trained LogReg: latency-bin decoding" + scope_title)
    ax.grid(alpha=.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(directory / "latency_bin_decoding.png", dpi=130)
    fig.clear()
