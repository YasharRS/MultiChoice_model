"""Fresh single-thread CPU worker. Never imports vision.model or Torch."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
import warnings

# These limits must precede every numeric import, even when this file is run
# directly rather than via the backend's already-restricted environment.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def stamp():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for retry in range(20):
        try:
            os.replace(temporary, path)
            break
        except PermissionError:
            if retry == 19:
                raise
            time.sleep(.01)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def atomic_model(path, model):
    import joblib
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    joblib.dump(model, temporary)
    os.replace(temporary, path)


def run(config):
    import numpy as np
    import joblib
    import sklearn.multiclass as multiclass
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC
    from threadpoolctl import threadpool_info, threadpool_limits
    from vision.fit_transforms import TrainZeroColumns

    folder = Path(config["directory"])
    result_path, progress_path = folder / "result.json", folder / "progress.json"
    identity, settings = config["identity_sha256"], config["settings"]
    limit, kind = config["max_iter"], settings["kind"]
    result = dict(identity_sha256=identity, status="initializing", valid=False, max_iter=limit,
                  n_iter=[], convergence_warnings=[], binary_fits=[], started_at=stamp())
    write_json(result_path, result)
    for name, expected in config["versions"].items():
        if name == "python":
            import platform
            actual = platform.python_version()
        else:
            actual = importlib.metadata.version(name)
        if actual != expected:
            raise ValueError("Worker package version differs from the cache identity: " + name)
    for name, expected in config["code_sha256"].items():
        if digest(Path(__file__).parent / name) != expected:
            raise ValueError("Worker source changed after fit identity was prepared")
    x = np.load(config["x_path"], mmap_mode="r", allow_pickle=False)
    y = np.load(config["y_path"], allow_pickle=False)
    if (hashlib.sha256(memoryview(np.ascontiguousarray(x)).cast("B")).hexdigest() != config["x_sha256"]
            or hashlib.sha256(y.tobytes()).hexdigest() != config["y_sha256"]):
        raise ValueError("Worker training arrays differ from the fit identity")
    features = TrainZeroColumns(settings["storage"])
    features.fit(x)
    mask_hash = hashlib.sha256(features.mask_.tobytes()).hexdigest()
    if mask_hash != config["mask_sha256"]:
        raise ValueError("Training feature mask differs from the fit identity")
    if kind == "lr":
        estimator = LogisticRegression(C=1.0, penalty="l2", solver="liblinear", dual=False,
            fit_intercept=True, class_weight=None, tol=1e-4, max_iter=limit, random_state=settings["seed"])
    else:
        estimator = LinearSVC(C=settings["C"], penalty="l2", loss="squared_hinge", dual=settings["dual"],
            fit_intercept=True, class_weight=None, tol=1e-4, max_iter=limit, random_state=settings["seed"])
    # Explicit sequential binary OVR enables durable class checkpoints. The
    # convex objective and sorted class columns match native LinearSVC OVR.
    stages = [("features", features)]
    if kind == "svm":
        stages.append(("scaler", StandardScaler()))  # Preserve mean centering.
    stages.append(("classifier", OneVsRestClassifier(estimator, n_jobs=1)))
    model = Pipeline(stages)
    original_binary = multiclass._fit_binary
    binary_records = []

    class InvalidFit(Exception):
        pass

    def observed_binary(*args, **kwargs):
        index = len(binary_records)
        target_hash = hashlib.sha256(np.asarray(args[2], dtype=np.int8).tobytes()).hexdigest()
        class_identity = dict(identity_sha256=identity, max_iter=limit, binary_index=index, target_sha256=target_hash)
        model_path, record_path = folder / f"class_{index:02d}.joblib", folder / f"class_{index:02d}.json"
        if settings["resume"] and record_path.is_file() and model_path.is_file():
            record = json.loads(record_path.read_text())
            if (record.get("identity") == class_identity and record.get("valid") is True
                    and record.get("model_sha256") == digest(model_path)):
                binary_records.append({**record, "cache_reused": True})
                write_json(progress_path, dict(phase="class_cached", binary_index=index + 1,
                    fit_label=config["fit_label"], measured_at=stamp()))
                return joblib.load(model_path)
        write_json(progress_path, dict(phase="class_start", binary_index=index + 1,
            classes_total=len(np.unique(y)), fit_label=config["fit_label"], measured_at=stamp()))
        started = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            fitted = original_binary(*args, **kwargs)
        counts = np.asarray(getattr(fitted, "n_iter_", []), dtype=int).reshape(-1).tolist()
        messages = [str(item.message) for item in caught if issubclass(item.category, ConvergenceWarning)]
        finite = all(np.isfinite(getattr(fitted, field)).all() for field in ("coef_", "intercept_"))
        valid = finite and bool(counts) and not messages and all(count < limit for count in counts)
        record = dict(identity=class_identity, max_iter=limit, n_iter=counts, valid=valid,
            convergence_warnings=messages, capped=any(count >= limit for count in counts), finite_parameters=finite,
            fit_seconds=time.perf_counter() - started)
        if valid:
            atomic_model(model_path, fitted)
            record["model_sha256"] = digest(model_path)
        write_json(record_path, record)
        binary_records.append(record)
        write_json(progress_path, dict(phase="class_end", binary_index=index + 1, valid=valid,
            fit_label=config["fit_label"], measured_at=stamp(), n_iter=counts))
        if not valid:
            raise InvalidFit("Binary solver did not satisfy convergence checks")
        return fitted

    started, cpu_started = time.perf_counter(), time.process_time()
    try:
        with threadpool_limits(limits=1):
            result["threadpools"] = threadpool_info()
            result["status"] = "fitting"
            write_json(result_path, result)
            multiclass._fit_binary = observed_binary
            try:
                model.fit(x, y)
            finally:
                multiclass._fit_binary = original_binary
            write_json(progress_path, dict(phase="model_checkpoint", fit_label=config["fit_label"], measured_at=stamp()))
            atomic_model(folder / "model.joblib", model)
            result.update(status="validated", valid=True, model_sha256=digest(folder / "model.joblib"))
    except InvalidFit:
        result["status"] = "nonconverged"
    except Exception as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    result.update(binary_fits=binary_records, n_iter=[count for item in binary_records for count in item["n_iter"]],
        convergence_warnings=[message for item in binary_records for message in item["convergence_warnings"]],
        capped=any(item.get("capped") for item in binary_records),
        fit_seconds=time.perf_counter() - started, process_cpu_seconds=time.process_time() - cpu_started,
        mask_sha256=mask_hash, zero_columns_removed=int(np.sum(~features.mask_)), ended_at=stamp())
    result["torch_imported"] = "torch" in sys.modules
    write_json(result_path, result)
    write_json(progress_path, dict(phase="fit_end", status=result["status"], fit_label=config["fit_label"], measured_at=stamp()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    run(json.loads(args.config.read_text()))
