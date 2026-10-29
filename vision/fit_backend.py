"""Bounded fresh-process fitting and exact training-only resume identities.

Importing this orchestration module does not import Torch or numeric libraries.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import threading
import time


DEFAULTS = dict(lr_wall_seconds=120, svm_wall_seconds=30, svm_total_seconds=300,
                native_threads=1, svm_workers=2, resume=True, heartbeat_seconds=10,
                storage="auto", svm_dual="auto")


def now():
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


def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def fit_label(kind, context):
    """Keep status/class text visible even in a 260-character Kaggle log tail."""
    context = context or {}
    parts = [str(context.get("probe", kind))[:40]]
    for key, label in (("C", "C"), ("fold", "fold"), ("prefix_bins", "bins"), ("role", "role")):
        if key in context:
            parts.append(label + "=" + str(context[key])[:24])
    return " ".join(parts)


def validate_options(options=None):
    options = dict(options or {})
    unknown = set(options) - set(DEFAULTS)
    if unknown:
        raise ValueError("Unknown fitting settings: " + ", ".join(sorted(unknown)))
    result = {**DEFAULTS, **options}
    for key in ("lr_wall_seconds", "svm_wall_seconds", "svm_total_seconds", "heartbeat_seconds"):
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(key + " must be positive and finite")
    if result["native_threads"] != 1 or isinstance(result["native_threads"], bool):
        raise ValueError("CPU fitting workers require exactly one native thread")
    if result["svm_workers"] not in (1, 2) or isinstance(result["svm_workers"], bool):
        raise ValueError("svm_workers must be one or two")
    if result["storage"] not in ("auto", "dense", "csr") or result["svm_dual"] not in (True, False, "auto"):
        raise ValueError("Invalid storage or SVM solver option")
    if not isinstance(result["resume"], bool):
        raise ValueError("resume must be boolean")
    return result


def _terminate_own_worker(process):
    if process.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGTERM)
        else:
            process.terminate()
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        try:
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
        except ProcessLookupError:
            pass
        process.wait(timeout=3)


class SubprocessFitter:
    def __init__(self, cache_dir, options=None, *, event_counts=False):
        self.root = Path(cache_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.options = validate_options(options)
        self.storage = self.options["storage"]
        if self.storage == "auto":
            self.storage = "csr" if event_counts else "dense"
        self.versions = {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "scikit-learn", "joblib")}
        self.versions["python"] = platform.python_version()
        self.code = {name: file_hash(Path(__file__).parent / name)
                     for name in ("fit_backend.py", "fit_worker.py", "fit_transforms.py")}
        self._data_lock = threading.Lock()
        self._verified_data = {}

    def _array_object(self, array, payload_hash, role):
        """One immutable NPY per exact array, shared across C and retry limits."""
        import numpy as np
        identity = dict(shape=list(array.shape), dtype=str(array.dtype), payload_sha256=payload_hash)
        folder = self.root / "_arrays"
        path = folder / (role + "_" + fingerprint(identity)[:24] + ".npy")
        with self._data_lock:
            folder.mkdir(exist_ok=True)
            if not path.exists():
                temporary = path.with_name(path.name + ".tmp")
                with temporary.open("wb") as stream:
                    np.save(stream, array, allow_pickle=False)
                os.replace(temporary, path)
            stat = path.stat()
            signature = (stat.st_mtime_ns, stat.st_size)
            if self._verified_data.get(path) != signature:
                loaded = np.load(path, mmap_mode="r", allow_pickle=False)
                if (loaded.shape != array.shape or loaded.dtype != array.dtype or
                        hashlib.sha256(memoryview(np.ascontiguousarray(loaded)).cast("B")).hexdigest() != payload_hash):
                    raise ValueError("Shared training array changed")
                self._verified_data[path] = signature
        return path

    def _identity(self, x, y, groups, settings, context):
        import numpy as np
        from .fit_transforms import zero_column_mask
        x = np.ascontiguousarray(x, dtype=np.float64)
        y = np.ascontiguousarray(y, dtype=np.int64)
        if x.ndim != 2 or not len(x) or y.shape != (len(x),) or not np.isfinite(x).all():
            raise ValueError("Invalid training-only fitting arrays")
        groups = np.asarray(groups)
        if groups.shape != y.shape:
            raise ValueError("Fit groups must align with TRAIN rows")
        mask_hash = hashlib.sha256(zero_column_mask(x).tobytes()).hexdigest()
        identity = dict(schema="bounded_cpu_fit_v1", x_shape=list(x.shape),
            x_sha256=hashlib.sha256(memoryview(x).cast("B")).hexdigest(),
            y_sha256=hashlib.sha256(y.tobytes()).hexdigest(), groups_sha256=fingerprint(groups.astype(str).tolist()),
            mask_sha256=mask_hash, settings=settings, context=context, versions=self.versions,
            code_sha256=self.code, fit_options=self.options)
        return x, y, identity

    def fit(self, kind, x, y, groups, iteration_limits, *, seed=0, c=None, context=None, deadline=None):
        """Resume in-flight class checkpoints; retain terminal timeouts as invalid.

        A restart never silently renews a timed-out solve's wall allowance. A
        larger iteration attempt is used only after an actual iteration cap.
        """
        import numpy as np
        import joblib
        if kind not in ("lr", "svm"):
            raise ValueError("Unknown linear probe kind")
        limits = [int(limit) for limit in iteration_limits]
        if not limits or any(limit < 1 for limit in limits):
            raise ValueError("Positive iteration limits required")
        settings = dict(kind=kind, seed=int(seed), storage=self.storage if kind == "lr" else "dense",
            C=1.0 if kind == "lr" else float(c), dual=False if kind == "lr" else self.options["svm_dual"],
            resume=self.options["resume"], iteration_limits=limits, tol=1e-4,
            objective="raw_l2_logistic_regularized_bias" if kind == "lr" else "standardized_l2_squared_hinge_regularized_bias")
        x, y, identity = self._identity(x, y, groups, settings, context or {})
        key = fingerprint(identity)
        folder = self.root / key[:24]
        folder.mkdir(exist_ok=True)
        identity_path = folder / "identity.json"
        if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
            raise ValueError("Fit cache identity collision")
        write_json(identity_path, identity)
        data_paths = None
        attempts = []
        for limit in limits:
            attempt_dir = folder / f"iter_{limit}"
            attempt_dir.mkdir(exist_ok=True)
            path = attempt_dir / "result.json"
            old = json.loads(path.read_text()) if path.exists() and self.options["resume"] else {}
            if old.get("identity_sha256") == key and old.get("max_iter") == limit:
                if (old.get("valid") is True and (attempt_dir / "model.joblib").is_file()
                        and old.get("model_sha256") == file_hash(attempt_dir / "model.joblib")):
                    record = {**old, "cache_reused": True}
                    attempts.append(record)
                    print(f"VISION_FIT cached {fit_label(kind, context)} max_iter={limit}", flush=True)
                    return joblib.load(attempt_dir / "model.joblib"), attempts
                if old.get("status") in ("timeout", "budget_exhausted", "failed", "nonconverged"):
                    attempts.append({**old, "cache_reused": True})
                    if old["status"] != "nonconverged" or not old.get("capped"):
                        break
                    continue
            remaining = float("inf") if deadline is None else deadline - time.monotonic()
            wall = min(self.options["lr_wall_seconds" if kind == "lr" else "svm_wall_seconds"], remaining)
            if wall <= 0:
                record = dict(identity_sha256=key, max_iter=limit, status="budget_exhausted", valid=False,
                              n_iter=[], convergence_warnings=[], capped=False, wall_seconds=0)
                write_json(path, record)
                attempts.append(record)
                break
            # Completed model hits need no materialized data object. If cache
            # payloads were excluded from an archive, they are regenerated only
            # for an actual unfinished solve, not duplicated for each C/fold.
            if data_paths is None:
                data_paths = (self._array_object(x, identity["x_sha256"], "x"),
                              self._array_object(y, identity["y_sha256"], "y"))
            config = dict(identity_sha256=key, settings=settings, max_iter=limit,
                directory=str(attempt_dir), x_path=str(data_paths[0]), y_path=str(data_paths[1]),
                mask_sha256=identity["mask_sha256"], x_sha256=identity["x_sha256"], y_sha256=identity["y_sha256"],
                versions=self.versions, code_sha256=self.code, fit_label=fit_label(kind, context))
            write_json(attempt_dir / "config.json", config)
            record = self._run(attempt_dir, config, wall, budget_limited=wall < self.options["svm_wall_seconds"] if kind == "svm" else False)
            attempts.append(record)
            write_json(folder / "attempts.json", attempts)
            if record.get("valid"):
                return joblib.load(attempt_dir / "model.joblib"), attempts
            if record.get("status") != "nonconverged" or not record.get("capped"):
                break  # Restarting a wall-timed-out solve is not a useful retry.
        return None, attempts

    def _run(self, directory, config, wall, *, budget_limited=False):
        environment = os.environ.copy()
        for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            environment[variable] = "1"
        root = str(Path(__file__).resolve().parents[1])
        environment["PYTHONPATH"] = root + os.pathsep + environment.get("PYTHONPATH", "")
        started, last_heartbeat, previous_progress = time.monotonic(), -self.options["heartbeat_seconds"], None
        print(f"VISION_FIT start {config['fit_label']} max_iter={config['max_iter']} wall_cap={wall:.1f}s", flush=True)
        timeout, samples = False, []
        try:
            import psutil
        except ImportError:
            psutil = None
        with (directory / "worker.log").open("wb") as stream:
            process = subprocess.Popen([sys.executable, "-u", str(Path(__file__).with_name("fit_worker.py")),
                "--config", str(directory / "config.json")], stdout=stream, stderr=subprocess.STDOUT,
                env=environment, start_new_session=os.name == "posix")
            usage = psutil.Process(process.pid) if psutil else None
            if usage is not None:
                usage.cpu_percent()
            resource_elapsed = 0.0
            try:
                while process.poll() is None:
                    elapsed = time.monotonic() - started
                    if elapsed >= wall:
                        timeout = True
                        _terminate_own_worker(process)
                        break
                    progress = {}
                    try:
                        progress = json.loads((directory / "progress.json").read_text())
                    except (OSError, ValueError):
                        pass
                    if elapsed - last_heartbeat >= self.options["heartbeat_seconds"] or progress != previous_progress:
                        event = dict(schema="vision_fit_progress_v1", phase=progress.get("phase", "starting"),
                            fit_label=config["fit_label"], elapsed_seconds=elapsed, wall_cap_seconds=wall,
                            worker_pid=process.pid, measured_at=now(), binary_index=progress.get("binary_index"))
                        event.update(cpu_percent=None, rss_bytes=None, cpu_sample_interval_seconds=None)
                        if usage is not None:
                            try:
                                event["rss_bytes"] = usage.memory_info().rss
                                if elapsed - resource_elapsed >= 1:
                                    event.update(cpu_percent=usage.cpu_percent(),
                                                 cpu_sample_interval_seconds=elapsed - resource_elapsed)
                                    resource_elapsed = elapsed
                            except psutil.Error:
                                pass
                        samples.append(event)
                        write_json(directory / "heartbeat.json", event)
                        print(f"VISION_FIT heartbeat {config['fit_label']} {elapsed:.1f}s/{wall:.1f}s {event['phase']} class={event['binary_index']} CPU={event['cpu_percent']}", flush=True)
                        last_heartbeat, previous_progress = elapsed, progress
                    time.sleep(min(.2, max(.01, wall - elapsed)))
            finally:
                if process.poll() is None:
                    _terminate_own_worker(process)
        result_path = directory / "result.json"
        result = json.loads(result_path.read_text()) if result_path.exists() else {}
        if timeout or result.get("status") not in ("validated", "nonconverged", "failed"):
            result.update(identity_sha256=config["identity_sha256"], max_iter=config["max_iter"], valid=False,
                status="budget_exhausted" if timeout and budget_limited else "timeout" if timeout else "failed",
                n_iter=result.get("n_iter", []), convergence_warnings=result.get("convergence_warnings", []), capped=False)
        if result.get("valid") and (process.returncode != 0 or result.get("identity_sha256") != config["identity_sha256"] or
                not (directory / "model.joblib").is_file() or result.get("model_sha256") != file_hash(directory / "model.joblib")):
            result.update(valid=False, status="failed", error="Model checkpoint identity/hash differs")
        result.update(wall_seconds=time.monotonic() - started, worker_exit_code=process.returncode, cpu_samples=samples,
                      directory=str(directory))
        write_json(result_path, result)
        print(f"VISION_FIT end {config['fit_label']} status={result['status']} wall={result['wall_seconds']:.2f}s", flush=True)
        return result

    def select_svm(self, x, y, groups, c_grid, cv_folds, seed, iteration_limits, report_path):
        import numpy as np
        from sklearn.metrics import balanced_accuracy_score
        from sklearn.model_selection import StratifiedGroupKFold
        grid = sorted(set(float(value) for value in c_grid))
        if not grid or any(not math.isfinite(value) or value <= 0 for value in grid) or cv_folds < 2:
            raise ValueError("Invalid SVM grid or fold count")
        result = dict(selection_metric="mean_validation_balanced_accuracy", seed=seed, cv_folds=cv_folds,
            candidates=[], splits=[], status="running", search_complete=False,
            fit_backend="subprocess", native_threads=1, max_workers=self.options["svm_workers"],
            wall_seconds_per_attempt=self.options["svm_wall_seconds"],
            total_wall_budget_seconds=self.options["svm_total_seconds"],
            solver=self.options["svm_dual"], class_strategy="explicit_sequential_binary_OVR_same_convex_objective")
        try:
            for label in np.unique(y):
                if len(np.unique(groups[y == label])) < cv_folds:
                    raise ValueError(f"Class {label} has fewer than {cv_folds} independent source groups")
            splitter = StratifiedGroupKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
            splits = list(splitter.split(x, y, groups))
            for train, validation in splits:
                if set(groups[train]).intersection(groups[validation]):
                    raise ValueError("Source groups overlap between training and validation")
                if not np.array_equal(np.unique(y[train]), np.unique(y)) or not np.array_equal(np.unique(y[validation]), np.unique(y)):
                    raise ValueError("A training or validation fold is missing a class")
                result["splits"].append(dict(train_indices=train.tolist(), validation_indices=validation.tolist()))
        except ValueError as exc:
            result.update(status="failed", reason=str(exc))
            write_json(report_path, result)
            return None, result
        _, _, identity = self._identity(x, y, groups,
            dict(kind="svm_search", C_grid=grid, seed=seed, cv_folds=cv_folds, iterations=list(iteration_limits)), {})
        search_key = fingerprint(identity)
        used = 0.0
        if self.options["resume"] and Path(report_path).is_file():
            old = json.loads(Path(report_path).read_text())
            if old.get("search_identity_sha256") == search_key:
                used = max(0.0, float(old.get("elapsed_wall_seconds", 0)))
        started = time.monotonic()
        deadline = started + max(0.0, self.options["svm_total_seconds"] - used)
        result["search_identity_sha256"] = search_key
        candidates = [dict(C=c, folds=[], valid=True, considered=False, status="pending") for c in grid]
        result["candidates"] = candidates
        lock = threading.Lock()
        def persist():
            result["elapsed_wall_seconds"] = used + time.monotonic() - started
            result["updated_at"] = now()
            write_json(report_path, result)
        with lock:
            persist()
        def evaluate_candidate(index):
            candidate = candidates[index]
            scores = []
            for fold_index, (train, validation) in enumerate(splits):
                if time.monotonic() >= deadline:
                    with lock:
                        candidate.update(valid=False, status="incomplete", budget_exhausted=True)
                        persist()
                    return
                label = dict(probe="svm", C=candidate["C"], fold=fold_index + 1,
                             train_indices_sha256=fingerprint(train.tolist()),
                             validation_indices_sha256=fingerprint(validation.tolist()))
                model, attempts = self.fit("svm", x[train], y[train], groups[train], iteration_limits,
                    seed=seed, c=candidate["C"], context=label, deadline=deadline)
                fold = dict(fit_attempts=attempts, valid=model is not None, fold=fold_index + 1)
                if model is not None:
                    score = float(balanced_accuracy_score(y[validation], model.predict(x[validation])))
                    scores.append(score)
                    fold["balanced_accuracy"] = score
                with lock:
                    candidate["considered"] = bool(attempts and any(a.get("status") != "budget_exhausted" for a in attempts))
                    candidate["folds"].append(fold)
                    if any(a.get("status") == "budget_exhausted" for a in attempts):
                        candidate.update(valid=False, status="incomplete", budget_exhausted=True)
                    elif model is None:
                        candidate.update(valid=False, status="invalid")
                    persist()
                if model is None:
                    return
            with lock:
                candidate.update(status="validated", mean_balanced_accuracy=float(np.mean(scores)))
                persist()
        # Independent TRAIN-fold chains run concurrently; every native solve
        # remains in its own one-thread process. No TEST arrays enter this code.
        with ThreadPoolExecutor(max_workers=self.options["svm_workers"]) as pool:
            futures = [pool.submit(evaluate_candidate, index) for index in range(len(grid))]
            for future in futures:
                future.result()
        complete = all(candidate["considered"] and candidate["status"] in ("validated", "invalid") for candidate in candidates)
        result["search_complete"] = complete
        if not complete:
            result.update(status="failed", reason="SVM wall budget exhausted; search incomplete; no SVM may be selected")
            persist()
            return None, result
        valid = [candidate for candidate in candidates if candidate["valid"] and candidate["status"] == "validated"]
        if not valid:
            result.update(status="failed", reason="No SVM candidate converged in every training fold")
            persist()
            return None, result
        best = valid[0]
        for candidate in valid[1:]:
            if candidate["mean_balanced_accuracy"] > best["mean_balanced_accuracy"] + 1e-12:
                best = candidate
        result.update(selected_C=best["C"], selected_validation_balanced_accuracy=best["mean_balanced_accuracy"])
        model, attempts = self.fit("svm", x, y, groups, iteration_limits, seed=seed, c=best["C"],
            context=dict(probe="svm", role="final_refit", C=best["C"]), deadline=deadline)
        result.update(final_fit_attempts=attempts, status="validated" if model is not None else "failed")
        if model is None:
            result["reason"] = "Selected SVM did not converge within the final-refit wall/iteration budget"
        persist()
        return model, result
