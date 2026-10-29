"""Optional bounded raw-linear-kernel diagnostic, distinct from reference SVM.

Only TRAIN and source groups enter the fitting subprocess. Clean/noisy TEST
metrics are produced after TRAIN-only C selection and a valid final refit.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


OBJECTIVE = "ALTERNATIVE raw linear-kernel C-SVC; OVO L1 hinge/unregularized intercept, different from standardized squared-hinge reference LinearSVC"
C_GRID = (.03, .1, .3, 1., 2.4, 10.)


def _hash(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for attempt in range(20):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(.01)


def _identity(x, y, groups, wall_seconds):
    root = Path(__file__).resolve().parents[1]
    value = dict(schema="raw_linear_kernel_fit_v1", shape=list(x.shape),
        train_sha256=hashlib.sha256(memoryview(x).cast("B")).hexdigest(),
        labels_sha256=hashlib.sha256(y.tobytes()).hexdigest(),
        groups=groups.tolist(), C_grid=list(C_GRID), folds=5, seed=0, max_iter=20000, tol=1e-3,
        wall_seconds=wall_seconds, python=list(sys.version_info[:3]),
        packages={name: importlib.metadata.version(name) for name in ("numpy", "scipy", "scikit-learn", "joblib")},
        code={name: _hash(root / name) for name in ("vision/kernel_probe.py", "tools/vision_linear_kernel_cv.py",
                                                    "tools/vision_fit_benchmark_core.py")})
    key = hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return key, value


class RawLinearKernelReadout:
    """Importable saved predictor; raw features are mapped against frozen TRAIN."""
    def __init__(self, model, train_basis):
        self.model = model
        self.train_basis = train_basis

    @property
    def classes_(self):
        return self.model.classes_

    def _gram(self, values):
        import numpy as np
        x = np.asarray(values, dtype=np.float64).reshape(len(values), -1)
        if x.shape[1] != self.train_basis.shape[1] or not np.isfinite(x).all():
            raise ValueError("Raw-kernel prediction features differ from TRAIN geometry/values")
        return x @ self.train_basis.T

    def predict(self, values):
        return self.model.predict(self._gram(values))

    def decision_function(self, values):
        return self.model.decision_function(self._gram(values))


def _worker(config):
    # This direct-entry worker sets limits before importing NumPy/sklearn.
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import joblib
    import numpy as np
    from threadpoolctl import threadpool_info, threadpool_limits
    from tools.vision_linear_kernel_cv import _fit, select_c_from_gram
    directory = Path(config["directory"])
    x = np.ascontiguousarray(np.load(directory / "train_x.npy", allow_pickle=False), dtype=np.float64)
    y = np.load(directory / "train_y.npy", allow_pickle=False)
    groups = np.asarray(json.loads((directory / "groups.json").read_text()))
    key, identity = _identity(x, y, groups, config["wall_seconds"])
    if key != config["identity_sha256"] or identity != config["identity"]:
        raise ValueError("Worker TRAIN/package/source identity changed")
    started = time.perf_counter()
    report = dict(identity_sha256=key, valid=False, status="fitting", objective=OBJECTIVE, cv=None,
                  test_data_received=False, torch_imported="torch" in sys.modules)
    _write(directory / "result.json", report)
    with threadpool_limits(limits=1):
        report["threadpools"] = threadpool_info()
        gram_started = time.perf_counter()
        gram = x @ x.T
        report["train_gram_seconds"] = time.perf_counter() - gram_started
        def progress(cv, current):
            report["cv"] = cv
            _write(directory / "progress.json", current)
            _write(directory / "result.json", report)
            print(f"KERNEL_PROBE {current['phase']} C={current['C']:g} fold={current['fold']}/5", flush=True)
        cv = select_c_from_gram(gram, y, groups, progress=progress, max_iter=20000)
        report["cv"] = cv
        if cv["selected_C"] is None:
            report.update(status="no_valid_candidate", reason="No C converged in all five TRAIN folds")
        else:
            print(f"KERNEL_PROBE final_refit C={cv['selected_C']:g}", flush=True)
            model, final = _fit(gram, y, cv["selected_C"], 20000)
            report["final_fit"] = final
            if final["valid"]:
                temporary = directory / "bundle.joblib.tmp"
                joblib.dump(dict(model=model, train_basis=x, identity_sha256=key, valid=True), temporary, compress=3)
                os.replace(temporary, directory / "bundle.joblib")
                report.update(valid=True, status="validated", model_sha256=_hash(directory / "bundle.joblib"))
            else:
                report.update(status="nonconverged_final_fit", reason="Final TRAIN refit failed convergence checks")
    report.update(worker_seconds=time.perf_counter() - started)
    _write(directory / "result.json", report)


def _stop(process):
    if process.poll() is not None:
        return
    try:
        if os.name == "posix": os.killpg(process.pid, signal.SIGTERM)
        else: process.terminate()
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        if os.name == "posix": os.killpg(process.pid, signal.SIGKILL)
        else: process.kill()
        process.wait(timeout=3)


def evaluate_kernel_probe(train_x, train_y, evaluations, class_names, out, groups, wall_seconds=90):
    """Fit the optional alternative under a fresh-process wall cap, then test it."""
    import joblib
    import numpy as np
    from threadpoolctl import threadpool_limits
    from .evaluation import _features, _flatten, _labels, _safe_name, _evaluate_model, _plot_results
    if (isinstance(wall_seconds, bool) or not isinstance(wall_seconds, (int, float))
            or not math.isfinite(wall_seconds) or not 0 < wall_seconds <= 90):
        raise ValueError("Raw-kernel worker cap must be positive and no greater than 90 seconds")
    names = list(class_names)
    if len(names) < 2 or len(set(names)) != len(names):
        raise ValueError("Distinct recorded class names are required")
    raw = _features(train_x, "train_x")
    y = np.ascontiguousarray(_labels(train_y, len(raw), len(names), "train_y"))
    if not np.array_equal(np.unique(y), np.arange(len(names))):
        raise ValueError("TRAIN must contain every recorded class")
    source_groups = np.asarray(groups)
    if source_groups.shape != y.shape:
        raise ValueError("TRAIN groups must align with feature rows")
    source_groups = source_groups.astype(str)
    checked = {}
    for split, (values, labels, noise) in evaluations.items():
        _safe_name(split)
        values = _features(values, split, tuple(raw.shape[1:]))
        labels = _labels(labels, len(values), len(names), split)
        noise = np.asarray(noise, dtype=float)
        if noise.shape != (len(values),) or not np.isfinite(noise).all() or np.any((noise < 0) | (noise > 1)):
            raise ValueError("Invalid clean/noisy evaluation levels")
        checked[split] = values, labels, noise
    if not checked:
        raise ValueError("Clean/noisy evaluation splits are required")
    x = np.ascontiguousarray(_flatten(raw))
    key, identity = _identity(x, y, source_groups, wall_seconds)
    output = Path(out)
    output.mkdir(parents=True, exist_ok=True)
    directory = output / "_fit" / key[:24]
    directory.mkdir(parents=True, exist_ok=True)
    settings = dict(objective=OBJECTIVE, C_grid=list(C_GRID), cv_folds=5, seed=0, kernel="raw_linear",
                    scaling="none", multiclass_training="OVO", hinge="L1", max_iter=20000, tol=1e-3,
                    wall_seconds=wall_seconds, native_threads=1, role="optional_alternative_not_reference_SVM")
    item = dict(status="failed", fit_status="initializing", settings=settings, evaluations={}, cv=None,
                identity_sha256=key, fit_cache=str(directory))
    old = {}
    result_path, model_path = directory / "result.json", directory / "bundle.joblib"
    if result_path.is_file():
        try: old = json.loads(result_path.read_text())
        except (OSError, ValueError): pass
    reusable = (old.get("valid") is True and old.get("identity_sha256") == key
                and model_path.is_file() and old.get("model_sha256") == _hash(model_path))
    if reusable:
        result = {**old, "cache_reused": True}
    else:
        # A previous terminal cap remains explicit; no hidden retry expands it.
        if old.get("identity_sha256") == key and old.get("status") in ("timeout", "worker_failed", "no_valid_candidate", "nonconverged_final_fit"):
            result = {**old, "cache_reused": True}
        else:
            np.save(directory / "train_x.npy", x, allow_pickle=False)
            np.save(directory / "train_y.npy", y, allow_pickle=False)
            _write(directory / "groups.json", source_groups.tolist())
            config = dict(directory=str(directory.resolve()), identity_sha256=key, identity=identity, wall_seconds=wall_seconds)
            _write(directory / "config.json", config)
            environment = os.environ.copy()
            for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                environment[variable] = "1"
            started, last_heartbeat, offset, timed_out = time.monotonic(), -10., 0, False
            log = directory / "worker.log"
            def drain():
                nonlocal offset
                with log.open("r", encoding="utf-8", errors="replace") as stream:
                    stream.seek(offset)
                    text = stream.read()
                    offset = stream.tell()
                if text:
                    print(text, end="" if text.endswith("\n") else "\n", flush=True)
            with log.open("wb") as stream:
                process = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "--worker", str(directory / "config.json")],
                    stdout=stream, stderr=subprocess.STDOUT, env=environment, start_new_session=os.name == "posix")
                try:
                    while process.poll() is None:
                        elapsed = time.monotonic() - started
                        drain()
                        if elapsed >= wall_seconds:
                            timed_out = True
                            _stop(process)
                            break
                        if elapsed - last_heartbeat >= 10:
                            heartbeat = dict(phase="kernel_probe_fit", elapsed_seconds=elapsed, wall_seconds=wall_seconds,
                                             worker_pid=process.pid, identity_sha256=key)
                            _write(output / "heartbeat.json", heartbeat)
                            print(f"KERNEL_PROBE heartbeat {elapsed:.1f}s/{wall_seconds:g}s", flush=True)
                            last_heartbeat = elapsed
                        time.sleep(min(.2, max(.01, wall_seconds - elapsed)))
                finally:
                    if process.poll() is None: _stop(process)
            drain()
            try: result = json.loads(result_path.read_text())
            except (OSError, ValueError): result = {}
            if timed_out or process.returncode != 0 or result.get("identity_sha256") != key:
                result.update(identity_sha256=key, valid=False, status="timeout" if timed_out else "worker_failed")
            result.update(wall_seconds=time.monotonic() - started, worker_exit_code=process.returncode)
            _write(result_path, result)
    item.update(fit_status=result.get("status", "worker_failed"), cv=result.get("cv"), fit=result)
    if not result.get("valid") or not model_path.is_file() or result.get("model_sha256") != _hash(model_path):
        item["reason"] = result.get("reason", "Optional raw-kernel fit did not pass wall/convergence/checkpoint checks")
        _write(output / "probe_report.json", item)
        return item
    bundle = joblib.load(model_path)
    if bundle.get("identity_sha256") != key or bundle.get("valid") is not True:
        item["reason"] = "Optional raw-kernel model identity differs"
        _write(output / "probe_report.json", item)
        return item
    readout = RawLinearKernelReadout(bundle["model"], bundle["train_basis"])
    with threadpool_limits(limits=1):
        temporary = output / "model.joblib.tmp"
        joblib.dump(readout, temporary, compress=3)
        os.replace(temporary, output / "model.joblib")
        metrics = _evaluate_model(readout, checked, names, output)
        _plot_results(metrics, output, "Optional raw linear-kernel SVC (different objective)")
    item.update(status="validated", evaluations=metrics, model_sha256=_hash(output / "model.joblib"))
    _write(output / "probe_report.json", item)
    return item


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=Path, required=True)
    args = parser.parse_args()
    _worker(json.loads(args.worker.read_text()))
