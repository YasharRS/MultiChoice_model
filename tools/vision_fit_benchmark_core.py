"""Independent bounded CPU diagnostics for frozen Conv3 readouts.

No training of an SNN occurs here. Each candidate runs in its own subprocess;
only that subprocess is terminated at its wall-clock limit. Convergence failures
never receive a valid accuracy. Candidate selection is based on training-time
convergence and objective checks, not held-out test scores.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


CANDIDATES = (
    dict(id="lr_raw_primal_dense_default", learner="lr", storage="dense", native_threads=None),
    dict(id="lr_raw_primal_dense_t1", learner="lr", storage="dense", native_threads=1),
    dict(id="lr_raw_primal_csr_t1", learner="lr", storage="csr", native_threads=1),
    dict(id="lr_raw_primal_zero_dense_t1", learner="lr", storage="dense", native_threads=1, drop_zero=True),
    dict(id="lr_raw_primal_zero_csr_t1", learner="lr", storage="csr", native_threads=1, drop_zero=True),
    dict(id="lr_raw_dual_csr_t1", learner="lr", storage="csr", native_threads=1, dual=True),
    dict(id="svm_scaled_dual_t1", learner="svm", storage="dense", native_threads=1, scale=True, dual=True),
    dict(id="svm_scaled_primal_t1", learner="svm", storage="dense", native_threads=1, scale=True, dual=False),
    dict(id="lr_scaled_primal_dense_t1", learner="lr", storage="dense", native_threads=1, scale=True),
    dict(id="lr_raw_lbfgs_bias_t1", learner="lr", storage="dense", native_threads=1, solver="lbfgs", explicit_bias=True),
)
OPTIONAL_CANDIDATES = (
    dict(id="lr_raw_torch_cuda_lbfgs_experimental", learner="torch_lr", storage="dense", native_threads=1,
         device="cuda", experimental=True, gradient_absolute_tolerance=1e-4, max_iter=1000),
)
DATA_NAMES = ("train_x.npy", "train_y.npy", "test_x.npy", "test_y.npy")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def objective_family(candidate):
    if candidate["learner"] == "svm":
        return "train_standardized_l2_squared_hinge_ovr_C2.4_regularized_bias"
    if candidate.get("scale"):
        return "ALTERNATIVE_train_standardized_l2_logistic_ovr_C1_regularized_bias"
    return "reference_raw_l2_logistic_ovr_C1_regularized_bias"


def torch_ovr_objective(x_with_bias, targets, weights):
    """Use float64 externally; the last coordinate is a regularized intercept."""
    import torch
    return (.5 * torch.sum(weights * weights) +
            torch.nn.functional.binary_cross_entropy_with_logits(x_with_bias @ weights, targets, reduction="sum"))


def fit_torch_candidate(data_dir, directory, candidate):
    """Optional GPU experiment: exact batched OVR objective, strict gradient gate.

    CUDA is required; no silent CPU fallback. This is not a production probe.
    T4 float64 throughput can be slower than CPU; measurement decides.
    """
    import numpy as np
    import torch
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    result = dict(candidate=candidate, objective_family=objective_family(candidate), experimental=True,
                  status="initializing", valid=False, accuracy=None, train_accuracy=None, started_at=utc_now(),
                  dtype="float64", torch_version=torch.__version__)
    write_json(directory / "result.json", result)
    if not torch.cuda.is_available():
        result.update(status="unavailable", reason="CUDA unavailable; this candidate never falls back to CPU")
        write_json(directory / "result.json", result)
        return result
    train_x, train_y, test_x, test_y = load_data(data_dir)
    classes = np.unique(train_y)
    if len(classes) < 3:
        target = (train_y == classes[-1]).astype(np.float64)[:, None]
    else:
        target = (train_y[:, None] == classes[None, :]).astype(np.float64)
    torch.manual_seed(0)
    transfer_started = time.perf_counter()
    x = torch.as_tensor(np.ascontiguousarray(train_x), dtype=torch.float64, device="cuda")
    x = torch.cat((x, torch.ones((len(x), 1), dtype=torch.float64, device="cuda")), dim=1)
    y = torch.as_tensor(target, dtype=torch.float64, device="cuda")
    torch.cuda.synchronize()
    result.update(host_to_device_seconds=time.perf_counter() - transfer_started,
                  gpu_name=torch.cuda.get_device_name(), class_order=classes.tolist())
    weights = torch.nn.Parameter(torch.zeros((x.shape[1], y.shape[1]), dtype=torch.float64, device="cuda"))
    optimizer = torch.optim.LBFGS([weights], lr=1.0, max_iter=int(candidate.get("max_iter", 1000)),
        tolerance_grad=float(candidate.get("gradient_absolute_tolerance", 1e-4)), tolerance_change=1e-15,
        history_size=20, line_search_fn="strong_wolfe")
    closure_calls = 0
    def closure():
        nonlocal closure_calls
        optimizer.zero_grad()
        objective = torch_ovr_objective(x, y, weights)
        objective.backward()
        closure_calls += 1
        if closure_calls == 1 or closure_calls % 10 == 0:
            write_json(directory / "progress.json", dict(phase="cuda_lbfgs", closure_calls=closure_calls,
                objective=float(objective.detach().cpu()), measured_at=utc_now()))
        return objective
    result["status"] = "fitting"
    write_json(directory / "result.json", result)
    fit_started = time.perf_counter()
    optimizer.step(closure)
    objective = closure()
    torch.cuda.synchronize()
    gradient_inf = float(weights.grad.detach().abs().max().cpu())
    state = optimizer.state[weights]
    iterations = int(state.get("n_iter", 0))
    limit = int(candidate.get("max_iter", 1000))
    valid = math.isfinite(gradient_inf) and gradient_inf <= float(candidate.get("gradient_absolute_tolerance", 1e-4)) and iterations < limit
    result.update(status="converged" if valid else "nonconverged", valid=valid,
        fit_seconds=time.perf_counter() - fit_started, gradient_infinity_norm=gradient_inf,
        convergence_gate="finite canonical-objective gradient infinity norm <= absolute tolerance and iteration cap not reached",
        gradient_absolute_tolerance=float(candidate.get("gradient_absolute_tolerance", 1e-4)),
        n_iter=[iterations], max_iter=limit, closure_calls=closure_calls,
        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated())
    if valid:
        with torch.no_grad():
            train_scores = (x @ weights).cpu().numpy()
            test_tensor = torch.as_tensor(np.ascontiguousarray(test_x), dtype=torch.float64, device="cuda")
            test_tensor = torch.cat((test_tensor, torch.ones((len(test_tensor), 1), dtype=torch.float64, device="cuda")), dim=1)
            test_scores = (test_tensor @ weights).cpu().numpy()
            if len(classes) == 2:
                train_scores, test_scores = train_scores[:, 0], test_scores[:, 0]
                train_pred = classes[(train_scores > 0).astype(int)]
                test_pred = classes[(test_scores > 0).astype(int)]
            else:
                train_pred, test_pred = classes[np.argmax(train_scores, axis=1)], classes[np.argmax(test_scores, axis=1)]
            penalty = .5 * float(torch.sum(weights * weights).cpu())
        result.update(accuracy=float(np.mean(test_pred == test_y)), train_accuracy=float(np.mean(train_pred == train_y)),
            train_objective=dict(penalty=penalty, loss_sum=float(objective.detach().cpu()) - penalty,
                                 C=1.0, total=float(objective.detach().cpu()), normalization="0.5*sum(coef^2+bias^2)+C*sum(binary_losses)"))
        np.savez_compressed(directory / "predictions.npz", train_predictions=train_pred, test_predictions=test_pred,
                            train_scores=train_scores, test_scores=test_scores)
        torch.save(dict(weights=weights.detach().cpu(), classes=classes.tolist(), candidate=candidate), directory / "model.pt")
    result.update(ended_at=utc_now(), total_worker_seconds=time.perf_counter() - started)
    write_json(directory / "result.json", result)
    return result


def load_data(data_dir):
    import numpy as np
    root = Path(data_dir)
    values = [np.load(root / name, mmap_mode="r", allow_pickle=False) for name in DATA_NAMES]
    train_x, train_y, test_x, test_y = values
    if train_x.ndim < 2 or test_x.shape[1:] != train_x.shape[1:] or len(train_x) < 2:
        raise ValueError("Invalid or inconsistent feature geometry")
    train_x = np.asarray(train_x, dtype=np.float64).reshape(len(train_x), -1)
    test_x = np.asarray(test_x, dtype=np.float64).reshape(len(test_x), -1)
    for features, labels in ((train_x, train_y), (test_x, test_y)):
        if not len(features) or labels.shape != (len(features),) or not np.issubdtype(labels.dtype, np.integer):
            raise ValueError("Invalid feature/label alignment")
        if not np.isfinite(features).all():
            raise ValueError("Non-finite features")
    if len(np.unique(train_y)) < 2 or not set(np.unique(test_y)).issubset(np.unique(train_y)):
        raise ValueError("Invalid training/test classes")
    return train_x, np.asarray(train_y), test_x, np.asarray(test_y)


def feature_statistics(train_x, train_y):
    import numpy as np
    x = np.asarray(train_x, dtype=np.float64).reshape(len(train_x), -1)
    nonzero = np.count_nonzero(x)
    norms = np.linalg.norm(x, axis=1)
    return dict(shape=list(x.shape), dtype=str(x.dtype), nonzero_entries=int(nonzero),
        density=float(nonzero / x.size), zero_columns=int(np.sum(~np.any(x != 0, axis=0))),
        constant_columns=int(np.sum(np.ptp(x, axis=0) == 0)),
        min=float(x.min()), max=float(x.max()), max_abs=float(np.max(np.abs(x))),
        sample_l2_min=float(norms.min()), sample_l2_median=float(np.median(norms)),
        sample_l2_max=float(norms.max()), zero_samples=int(np.sum(norms == 0)),
        classes={str(label): int(np.sum(train_y == label)) for label in np.unique(train_y)})


def prepare_candidate(train_x, test_x, candidate):
    """All transforms are learned only from TRAIN; zero-drop is exact for L2."""
    import numpy as np
    from scipy import sparse
    from sklearn.preprocessing import StandardScaler
    train = np.asarray(train_x, dtype=np.float64)
    test = np.asarray(test_x, dtype=np.float64)
    metadata = {"original_features": train.shape[1], "removed_zero_columns": 0}
    mask, scaler = None, None
    if candidate.get("drop_zero"):
        mask = np.any(train != 0, axis=0)
        if not mask.any():
            # Preserve a zero coordinate so sklearn accepts an inactive input.
            mask[0] = True
        metadata["removed_zero_columns"] = int(np.sum(~mask))
        train, test = train[:, mask], test[:, mask]
    if candidate.get("scale"):
        scaler = StandardScaler().fit(train)
        train, test = scaler.transform(train), scaler.transform(test)
    if candidate.get("explicit_bias"):
        train = np.column_stack((train, np.ones(len(train))))
        test = np.column_stack((test, np.ones(len(test))))
    if candidate.get("storage") == "csr":
        train, test = sparse.csr_matrix(train), sparse.csr_matrix(test)
    else:
        train, test = np.ascontiguousarray(train), np.ascontiguousarray(test)
    metadata.update(fit_features=train.shape[1], storage=candidate.get("storage", "dense"),
                    scaling="train_standardization" if scaler is not None else "none",
                    explicit_regularized_bias=bool(candidate.get("explicit_bias")))
    return train, test, dict(mask=mask, scaler=scaler, explicit_bias=bool(candidate.get("explicit_bias"))), metadata


def make_model(candidate):
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.svm import LinearSVC
    if candidate["learner"] == "svm":
        limit = int(candidate.get("max_iter", 20000))
        return LinearSVC(C=2.4, penalty="l2", loss="squared_hinge", dual=candidate.get("dual", True),
                         tol=1e-4, max_iter=limit, random_state=0, fit_intercept=True), limit
    limit = int(candidate.get("max_iter", 2000))
    return OneVsRestClassifier(LogisticRegression(C=1.0, penalty="l2", solver=candidate.get("solver", "liblinear"),
        dual=candidate.get("dual", False), tol=1e-4, max_iter=limit, random_state=0,
        fit_intercept=not candidate.get("explicit_bias", False)), n_jobs=1), limit


def iteration_counts(model):
    import numpy as np
    if hasattr(model, "estimators_"):
        return [n for estimator in model.estimators_ for n in iteration_counts(estimator)]
    return np.asarray(getattr(model, "n_iter_", []), dtype=int).reshape(-1).tolist()


def penalized_objective(model, x, labels, candidate):
    """Canonical 0.5||w,b||²+C*sum(loss), including liblinear's bias penalty."""
    import numpy as np
    classes = np.asarray(model.classes_)
    scores = np.asarray(model.decision_function(x), dtype=np.float64)
    if scores.ndim == 1:
        scores = scores[:, None]
        targets = (labels == classes[-1]).astype(float)[:, None]
    else:
        targets = (labels[:, None] == classes[None, :]).astype(float)
    if hasattr(model, "estimators_"):
        weights = np.vstack([estimator.coef_.reshape(1, -1) for estimator in model.estimators_])
        bias = np.array([float(estimator.intercept_[0]) for estimator in model.estimators_])
    else:
        weights, bias = np.asarray(model.coef_), np.asarray(model.intercept_)
    penalty = .5 * float(np.sum(weights * weights))
    # Explicit-bias LBFGS has already included its constant coordinate in coef_.
    if not candidate.get("explicit_bias"):
        penalty += .5 * float(np.sum(bias * bias))
    if candidate["learner"] == "svm":
        loss = np.maximum(0, 1 - (2 * targets - 1) * scores) ** 2
        c = 2.4
    else:
        loss = np.logaddexp(0, scores) - targets * scores
        c = 1.0
    return {"penalty": penalty, "loss_sum": float(loss.sum()), "C": c,
            "total": penalty + c * float(loss.sum()), "normalization": "0.5*sum(coef^2+bias^2)+C*sum(binary_losses)"}


def fit_candidate(data_dir, output_dir, candidate):
    """Worker entry point. No retry; parent bounds the complete worker runtime."""
    if candidate["learner"] == "torch_lr":
        return fit_torch_candidate(data_dir, output_dir, candidate)
    import warnings
    import numpy as np
    import joblib
    import sklearn
    from sklearn.exceptions import ConvergenceWarning
    from threadpoolctl import threadpool_info, threadpool_limits
    from contextlib import nullcontext
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    result = dict(candidate=candidate, objective_family=objective_family(candidate),
                  status="initializing", accuracy=None, train_accuracy=None, started_at=utc_now(),
                  sklearn_version=sklearn.__version__, numpy_version=np.__version__)
    write_json(directory / "result.json", result)
    started = time.perf_counter()
    train_x, train_y, test_x, test_y = load_data(data_dir)
    train, test, transforms, preprocessing = prepare_candidate(train_x, test_x, candidate)
    result.update(preprocessing=preprocessing, loading_and_transform_seconds=time.perf_counter() - started,
                  class_order=np.unique(train_y).tolist())
    context = threadpool_limits(limits=candidate["native_threads"]) if candidate.get("native_threads") else nullcontext()
    model, limit = make_model(candidate)
    with context:
        result["threadpools_during_fit"] = threadpool_info()
        result["status"] = "fitting"
        write_json(directory / "result.json", result)
        fit_started, cpu_started = time.perf_counter(), time.process_time()
        subfits = []
        import sklearn.multiclass as multiclass
        original_binary = multiclass._fit_binary
        def observed_binary(*args, **kwargs):
            ordinal = len(subfits) + 1
            binary_started = time.perf_counter()
            write_json(directory / "progress.json", dict(phase="ovr_binary_fit", binary_index=ordinal,
                classes_total=len(np.unique(train_y)), positive_samples=int(np.sum(np.asarray(args[2]) == 1)),
                measured_at=utc_now(), status="fitting"))
            fitted = original_binary(*args, **kwargs)
            item = dict(binary_index=ordinal, fit_seconds=time.perf_counter() - binary_started,
                        n_iter=iteration_counts(fitted))
            subfits.append(item)
            write_json(directory / "progress.json", dict(phase="ovr_binary_fit", **item,
                                                         measured_at=utc_now(), status="finished"))
            return fitted
        if candidate["learner"] == "lr":
            multiclass._fit_binary = observed_binary
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(train, train_y)
        finally:
            multiclass._fit_binary = original_binary
        result.update(fit_seconds=time.perf_counter() - fit_started,
                      process_cpu_seconds=time.process_time() - cpu_started,
                      n_iter=iteration_counts(model), max_iter=limit,
                      convergence_warnings=[str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)])
        result["binary_subfits"] = subfits
        valid = not result["convergence_warnings"] and not any(n >= limit for n in result["n_iter"])
        result.update(status="converged" if valid else "nonconverged", valid=valid)
        # Invalid fits never yield a score. Their iterations/timing remain useful.
        if valid:
            train_predictions, test_predictions = model.predict(train), model.predict(test)
            train_scores = np.asarray(model.decision_function(train), dtype=np.float64)
            test_scores = np.asarray(model.decision_function(test), dtype=np.float64)
            result.update(accuracy=float(np.mean(test_predictions == test_y)),
                          train_accuracy=float(np.mean(train_predictions == train_y)),
                          train_objective=penalized_objective(model, train, train_y, candidate))
            joblib.dump(dict(model=model, transforms=transforms, candidate=candidate), directory / "model.joblib")
            np.savez_compressed(directory / "predictions.npz", train_predictions=train_predictions,
                test_predictions=test_predictions, train_scores=train_scores, test_scores=test_scores)
    result.update(ended_at=utc_now(), total_worker_seconds=time.perf_counter() - started)
    write_json(directory / "result.json", result)
    return result


def compare_results(output_dir, results):
    import numpy as np
    comparisons = []
    valid = [item for item in results if item.get("status") == "converged" and item.get("valid")]
    for index, first in enumerate(valid):
        for second in valid[index + 1:]:
            if first["objective_family"] != second["objective_family"]:
                continue
            a = np.load(Path(output_dir) / first["candidate"]["id"] / "predictions.npz", allow_pickle=False)
            b = np.load(Path(output_dir) / second["candidate"]["id"] / "predictions.npz", allow_pickle=False)
            before, after = first["train_objective"]["total"], second["train_objective"]["total"]
            comparisons.append(dict(first=first["candidate"]["id"], second=second["candidate"]["id"],
                objective_family=first["objective_family"],
                train_prediction_agreement=float(np.mean(a["train_predictions"] == b["train_predictions"])),
                test_prediction_agreement=float(np.mean(a["test_predictions"] == b["test_predictions"])),
                max_abs_train_score_delta=float(np.max(np.abs(a["train_scores"] - b["train_scores"]))),
                objective_relative_delta=float(abs(before - after) / max(1.0, abs(before), abs(after)))))
            a.close()
            b.close()
    return comparisons


def _stop_own_worker(process):
    if process.poll() is not None:
        return
    # Every POSIX worker starts a new process group owned by this benchmark.
    try:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGTERM)
        else:
            process.terminate()
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
        process.wait(timeout=5)


def run_benchmark(data_dir, output_dir, timeout_seconds=60, candidate_ids=None):
    if not isinstance(timeout_seconds, (int, float)) or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("A positive finite worker timeout is required")
    known = {item["id"]: item for item in CANDIDATES + OPTIONAL_CANDIDATES}
    ids = [item["id"] for item in CANDIDATES] if candidate_ids is None else list(candidate_ids)
    if not ids or len(set(ids)) != len(ids) or any(value not in known for value in ids):
        raise ValueError("Unknown, duplicate or empty candidate selection")
    data_dir, output_dir = Path(data_dir).resolve(), Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "benchmark.json").exists():
        raise FileExistsError("Use a new output directory; existing benchmarks are immutable")
    train_x, train_y, test_x, test_y = load_data(data_dir)
    metadata = dict(schema="vision_fit_benchmark_v1", status="running", started_at=utc_now(),
        timeout_seconds=timeout_seconds, feature_statistics=feature_statistics(train_x, train_y),
        files={name: file_hash(data_dir / name) for name in DATA_NAMES},
        train_samples=len(train_y), test_samples=len(test_y), candidate_order=ids, results=[], comparisons=[],
        selection_rule="Convergence and training objective agreement; held-out test scores are diagnostic, never selection data.",
        scope="CPU readout diagnostics on frozen visual features; no SNN training or production evaluation replacement")
    del train_x, train_y, test_x, test_y
    write_json(output_dir / "benchmark.json", metadata)
    try:
        import psutil
    except ImportError:
        psutil = None
    for number, identifier in enumerate(ids, 1):
        candidate = known[identifier]
        directory = output_dir / identifier
        directory.mkdir()
        config_path = directory / "worker.json"
        write_json(config_path, dict(data_dir=str(data_dir), output_dir=str(directory), candidate=candidate))
        environment = os.environ.copy()
        if candidate.get("native_threads"):
            for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                environment[variable] = str(candidate["native_threads"])
        print(f"BENCHMARK START {number}/{len(ids)} {identifier} timeout={timeout_seconds:g}s", flush=True)
        started, samples, last_heartbeat = time.monotonic(), [], -10.0
        with (directory / "worker.log").open("wb") as stream:
            process = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "--worker", str(config_path)],
                stdout=stream, stderr=subprocess.STDOUT, env=environment, start_new_session=os.name == "posix")
            usage = psutil.Process(process.pid) if psutil else None
            if usage:
                usage.cpu_percent()
            try:
                while process.poll() is None:
                    elapsed = time.monotonic() - started
                    if elapsed >= timeout_seconds:
                        _stop_own_worker(process)
                        break
                    if elapsed - last_heartbeat >= 10:
                        sample = dict(measured_at=utc_now(), elapsed_seconds=elapsed,
                                      cpu_percent=None, rss_bytes=None, native_threads=None)
                        if usage:
                            try:
                                sample.update(cpu_percent=usage.cpu_percent(), rss_bytes=usage.memory_info().rss,
                                              native_threads=usage.num_threads())
                            except psutil.Error:
                                pass
                        samples.append(sample)
                        progress = directory / "progress.json"
                        if progress.is_file():
                            try:
                                sample["fit_progress"] = json.loads(progress.read_text())
                            except (OSError, ValueError):
                                pass
                        write_json(directory / "heartbeat.json", sample)
                        print(f"BENCHMARK HEARTBEAT {identifier} {elapsed:.0f}s CPU={sample['cpu_percent']}% RSS={sample['rss_bytes']} progress={sample.get('fit_progress')}", flush=True)
                        last_heartbeat = elapsed
                    time.sleep(min(.25, max(.01, timeout_seconds - elapsed)))
            finally:
                if process.poll() is None:
                    _stop_own_worker(process)
        path = directory / "result.json"
        result = json.loads(path.read_text()) if path.exists() else dict(candidate=candidate, objective_family=objective_family(candidate))
        if result.get("status") not in {"converged", "nonconverged", "error", "unavailable"}:
            result.update(status="timeout" if time.monotonic() - started >= timeout_seconds else "worker_failed",
                          valid=False, accuracy=None, train_accuracy=None)
        result.update(wall_seconds=time.monotonic() - started, exit_code=process.returncode, cpu_samples=samples)
        write_json(path, result)
        metadata["results"].append(result)
        metadata["comparisons"] = compare_results(output_dir, metadata["results"])
        write_json(output_dir / "benchmark.json", metadata)
        print(f"BENCHMARK END {identifier} status={result['status']} wall={result['wall_seconds']:.2f}s accuracy={result.get('accuracy')}", flush=True)
    metadata.update(status="complete", ended_at=utc_now())
    write_json(output_dir / "benchmark.json", metadata)
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--candidates", help="Comma-separated stable candidate IDs")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        config = json.loads(args.worker.read_text())
        try:
            fit_candidate(**config)
        except Exception as exc:
            write_json(Path(config["output_dir"]) / "result.json", dict(candidate=config["candidate"],
                objective_family=objective_family(config["candidate"]), status="error", valid=False,
                accuracy=None, train_accuracy=None, error=f"{type(exc).__name__}: {exc}"))
            raise
        return 0
    if not args.data or not args.output:
        parser.error("--data and --output are required")
    run_benchmark(args.data, args.output, args.timeout, args.candidates.split(",") if args.candidates else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
