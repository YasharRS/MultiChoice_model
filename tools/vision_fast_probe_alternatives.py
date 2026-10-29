"""Bounded local comparisons of distinct linear readout objectives on frozen features.

TRAIN alone fits preprocessing and models. TEST scores are diagnostic and never
select a candidate. Each candidate has its own subprocess and full wall cap.
This file does not alter the Vision model or the deployed benchmark code.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

if __package__:
    from .vision_fit_benchmark_core import DATA_NAMES, file_hash, load_data, write_json, _stop_own_worker
else:
    from vision_fit_benchmark_core import DATA_NAMES, file_hash, load_data, write_json, _stop_own_worker


CANDIDATES = (
    dict(id="raw_ovr_logreg_c1_t1", learner="logreg", scale=False, max_iter=2000,
         objective="REFERENCE raw L2 OVR logistic C1; liblinear regularizes its intercept"),
    dict(id="scaled_ridge_alpha1_auto_t1", learner="ridge", scale=True,
         objective="ALTERNATIVE standardized L2 least-squares classification alpha1; unregularized intercept"),
    dict(id="scaled_linear_gram_svc_c1_t1", learner="svc_gram", scale=True, max_iter=20000,
         objective="ALTERNATIVE standardized linear-kernel C-SVC C1; OVO hinge loss and unregularized intercept; different from LinearSVC squared hinge"),
)


def _now():
    return datetime.now(timezone.utc).isoformat()


def _iterations(model):
    import numpy as np
    if hasattr(model, "estimators_"):
        return [n for item in model.estimators_ for n in _iterations(item)]
    value = getattr(model, "n_iter_", None)
    return [] if value is None else np.asarray(value, dtype=int).reshape(-1).tolist()


def _finite_parameters(model):
    import numpy as np
    if hasattr(model, "estimators_"):
        return all(_finite_parameters(item) for item in model.estimators_)
    names = ("dual_coef_", "intercept_") if getattr(model, "kernel", None) == "precomputed" else ("coef_", "intercept_")
    return all(np.isfinite(np.asarray(getattr(model, name))).all() for name in names)


def predict_backup(bundle, features):
    """Predict using an opaque saved bundle, including the SVC training basis."""
    import numpy as np
    x = np.asarray(features, dtype=np.float64).reshape(len(features), -1)
    if x.shape[1] != bundle["feature_count"] or not np.isfinite(x).all():
        raise ValueError("Prediction features differ from the fitted geometry")
    if bundle["scaler"] is not None:
        x = bundle["scaler"].transform(x)
    if bundle["candidate"]["learner"] == "svc_gram":
        x = x @ bundle["train_basis"].T
    return bundle["model"].predict(x)


def fit_candidate(data_dir, output_dir, candidate, *, data_hashes=None):
    """Worker implementation; its caller is responsible for the process cap."""
    import warnings
    import joblib
    import numpy as np
    import sklearn
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression, RidgeClassifier
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from threadpoolctl import threadpool_info, threadpool_limits

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    result = dict(candidate=candidate, status="initializing", valid=False, accuracy=None, train_accuracy=None,
                  started_at=_now(), native_threads=1, sklearn_version=sklearn.__version__, numpy_version=np.__version__,
                  objective=candidate["objective"], timings={}, test_selection=False)
    write_json(directory / "result.json", result)
    train, train_y, test, test_y = load_data(data_dir)
    result["timings"]["load_seconds"] = time.perf_counter() - started
    feature_count = train.shape[1]
    result.update(train_shape=list(train.shape), test_shape=list(test.shape), class_order=np.unique(train_y).tolist())
    scaler, basis = None, None
    with threadpool_limits(limits=1):
        result["threadpools"] = threadpool_info()
        step = time.perf_counter()
        if candidate.get("scale"):
            scaler = StandardScaler().fit(train)
            train, test = scaler.transform(train), scaler.transform(test)
        result["timings"]["scaling_seconds"] = time.perf_counter() - step
        result["preprocessing"] = "StandardScaler fitted on TRAIN only" if scaler is not None else "raw features"
        learner = candidate["learner"]
        if learner == "logreg":
            model = OneVsRestClassifier(LogisticRegression(C=1, solver="liblinear", penalty="l2",
                max_iter=int(candidate.get("max_iter", 2000)), tol=1e-4, random_state=0), n_jobs=1)
        elif learner == "ridge":
            model = RidgeClassifier(alpha=1, solver="auto", fit_intercept=True)
        elif learner == "svc_gram":
            basis = np.ascontiguousarray(train)
            step = time.perf_counter()
            train = basis @ basis.T
            result["timings"]["train_gram_seconds"] = time.perf_counter() - step
            step = time.perf_counter()
            test = test @ basis.T
            result["timings"]["test_gram_seconds"] = time.perf_counter() - step
            result["gram_bytes"] = int(train.nbytes + test.nbytes)
            model = SVC(C=1, kernel="precomputed", decision_function_shape="ovr", tol=1e-3,
                        max_iter=int(candidate.get("max_iter", 20000)), random_state=0)
        else:
            raise ValueError("Unknown diagnostic learner")
        result["status"] = "fitting"
        write_json(directory / "result.json", result)
        step, cpu_start = time.perf_counter(), time.process_time()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(train, train_y)
        result["timings"]["fit_seconds"] = time.perf_counter() - step
        result["fit_cpu_seconds"] = time.process_time() - cpu_start
        iterations = _iterations(model)
        result.update(n_iter=iterations, max_iter=candidate.get("max_iter"),
                      solver_actual=getattr(model, "solver_", getattr(model, "solver", None)),
                      warnings=[dict(category=item.category.__name__, message=str(item.message)) for item in caught])
        bad_warnings = [item for item in caught if issubclass(item.category, ConvergenceWarning)
                        or item.category.__name__ == "LinAlgWarning"
                        or "ill-conditioned" in str(item.message).lower() or "singular" in str(item.message).lower()]
        valid = (not bad_warnings and _finite_parameters(model) and getattr(model, "fit_status_", 0) == 0
                 and not any(n >= candidate.get("max_iter", math.inf) for n in iterations))
        result.update(valid=bool(valid), status="converged" if valid else "nonconverged",
                      convergence_gate="No convergence/numerical warning, finite parameters, successful solver status, iteration limit not reached; ridge auto uses a direct dense solve")
        if valid:
            step = time.perf_counter()
            train_pred, test_pred = model.predict(train), model.predict(test)
            train_scores, test_scores = np.asarray(model.decision_function(train)), np.asarray(model.decision_function(test))
            result["timings"]["predict_seconds"] = time.perf_counter() - step
            if not np.isfinite(train_scores).all() or not np.isfinite(test_scores).all():
                result.update(valid=False, status="nonfinite_predictions")
            else:
                result.update(accuracy=float(np.mean(test_pred == test_y)), train_accuracy=float(np.mean(train_pred == train_y)))
                np.savez_compressed(directory / "predictions.npz", train_predictions=train_pred,
                    test_predictions=test_pred, train_scores=train_scores, test_scores=test_scores)
        bundle = dict(schema="vision_fast_probe_backup_v1", model=model, scaler=scaler, train_basis=basis,
                      feature_count=feature_count, candidate=candidate, valid_for_evaluation=result["valid"],
                      data_sha256=data_hashes, sklearn_version=sklearn.__version__, numpy_version=np.__version__)
        step = time.perf_counter()
        temporary = directory / "model.joblib.part"
        joblib.dump(bundle, temporary, compress=3)
        os.replace(temporary, directory / "model.joblib")
        result["timings"]["model_backup_seconds"] = time.perf_counter() - step
    result.update(ended_at=_now(), worker_seconds=time.perf_counter() - started,
                  model_backup=dict(path=str(directory / "model.joblib"), bytes=(directory / "model.joblib").stat().st_size,
                                    sha256=file_hash(directory / "model.joblib")))
    write_json(directory / "result.json", result)
    return result


def run_benchmark(data_dir, output_dir, timeout=60, candidate_ids=None):
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive")
    known = {item["id"]: item for item in CANDIDATES}
    ids = list(known) if candidate_ids is None else list(candidate_ids)
    if not ids or len(set(ids)) != len(ids) or any(item not in known for item in ids):
        raise ValueError("Select unique known candidates")
    data_dir, output_dir = Path(data_dir).resolve(), Path(output_dir).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Use a new empty output directory to preserve earlier diagnostics")
    output_dir.mkdir(parents=True, exist_ok=True)
    train, train_y, test, test_y = load_data(data_dir)
    metadata = dict(schema="vision_fast_probe_alternatives_v1", status="running", started_at=_now(),
        scope="Local CPU diagnostics on fixed cached features; alternative objectives, no SNN training or production replacement",
        selection_rule="No automatic winner or TEST-based selection; compare convergence and TRAIN-only fitting costs on this same host",
        hardware=dict(system=platform.system(), machine=platform.machine(), processor=platform.processor(), logical_cpus=os.cpu_count()),
        timeout_seconds=timeout, data_sha256={name: file_hash(data_dir / name) for name in DATA_NAMES},
        train_shape=list(train.shape), test_shape=list(test.shape), class_order=sorted(set(train_y.tolist())), results=[])
    del train, train_y, test, test_y
    write_json(output_dir / "comparison.json", metadata)
    for identifier in ids:
        directory = output_dir / identifier
        directory.mkdir()
        config = directory / "worker.json"
        write_json(config, dict(data_dir=str(data_dir), output_dir=str(directory), candidate=known[identifier],
                                data_hashes=metadata["data_sha256"]))
        environment = os.environ.copy()
        for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            environment[variable] = "1"
        started, timed_out = time.monotonic(), False
        print(f"FAST_PROBE START {identifier} cap={timeout:g}s", flush=True)
        with (directory / "worker.log").open("wb") as stream:
            process = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "--worker", str(config)],
                env=environment, stdout=stream, stderr=subprocess.STDOUT, start_new_session=os.name == "posix")
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                _stop_own_worker(process)
            finally:
                if process.poll() is None:
                    _stop_own_worker(process)
        result_path = directory / "result.json"
        result = json.loads(result_path.read_text()) if result_path.exists() else dict(candidate=known[identifier])
        if timed_out or process.returncode != 0 or result.get("status") not in ("converged", "nonconverged", "nonfinite_predictions"):
            result.update(status="timeout" if timed_out else "worker_failed", valid=False, accuracy=None, train_accuracy=None)
        result.update(wall_seconds=time.monotonic() - started, exit_code=process.returncode)
        write_json(result_path, result)
        metadata["results"].append(result)
        write_json(output_dir / "comparison.json", metadata)
        print(f"FAST_PROBE END {identifier} {result['status']} wall={result['wall_seconds']:.2f}s", flush=True)
    metadata.update(status="complete", ended_at=_now())
    write_json(output_dir / "comparison.json", metadata)
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--candidates", help="Optional comma-separated candidate IDs")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        config = json.loads(args.worker.read_text())
        try:
            fit_candidate(config["data_dir"], config["output_dir"], config["candidate"], data_hashes=config["data_hashes"])
        except Exception as exc:
            write_json(Path(config["output_dir"]) / "result.json", dict(candidate=config["candidate"], status="error",
                       valid=False, accuracy=None, train_accuracy=None, error_type=type(exc).__name__, reason=str(exc)[:700]))
            raise
        return
    if args.data is None or args.output is None:
        parser.error("--data and --output are required")
    run_benchmark(args.data, args.output, args.timeout, args.candidates.split(",") if args.candidates else None)


if __name__ == "__main__":
    main()
