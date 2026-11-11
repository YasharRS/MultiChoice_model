"""Checkpointable unbounded SciPy 1.17.1 L-BFGS-B with an analytic gradient."""
from __future__ import annotations

import math
import time

import numpy as np
import scipy
from scipy.optimize import _lbfgsb, _lbfgsb_py


SCIPY_VERSION = "1.17.1"
MAXCOR = 10
MAXFUN = 15_000
MAXITER = 2_000
MAXLS = 50
FACTR = 1e-14 / np.finfo(np.float64).eps
PGTOL = 1e-7
CHECKPOINT_INTERVAL = 5.0
SCHEMA = "scipy-1.17.1-unbounded-lbfgsb-v1"


def _initialize(x0):
    n = x0.size
    return {
        "schema": np.asarray(SCHEMA),
        "initial_x": x0.copy(),
        "x": x0.copy(),
        "f": np.zeros((), dtype=np.float64),
        "g": np.zeros(n, dtype=np.float64),
        "wa": np.zeros(2 * MAXCOR * n + 5 * n + 11 * MAXCOR**2 + 8 * MAXCOR),
        "iwa": np.zeros(3 * n, dtype=np.int32),
        "task": np.zeros(2, dtype=np.int32),
        "ln_task": np.zeros(2, dtype=np.int32),
        "lsave": np.zeros(4, dtype=np.int32),
        "isave": np.zeros(44, dtype=np.int32),
        "dsave": np.zeros(29, dtype=np.float64),
        "cached_x": np.zeros(n, dtype=np.float64),
        "cached_f": np.zeros((), dtype=np.float64),
        "cached_g": np.zeros(n, dtype=np.float64),
        "nfev": np.zeros((), dtype=np.int64),
        "nit": np.zeros((), dtype=np.int64),
        "finished": np.zeros((), dtype=np.bool_),
        "elapsed_wall_seconds": np.zeros((), dtype=np.float64),
        "elapsed_process_seconds": np.zeros((), dtype=np.float64),
    }


def _restore(x0, source):
    expected = _initialize(x0)
    if set(source) != set(expected):
        raise ValueError("L-BFGS-B checkpoint fields differ from its schema")
    for name, template in expected.items():
        data = np.asarray(source[name])
        if data.shape != template.shape or data.dtype != template.dtype:
            raise ValueError(f"Invalid L-BFGS-B checkpoint array {name}")
        expected[name] = data.copy()
    if expected["schema"].item() != SCHEMA:
        raise ValueError("Incompatible L-BFGS-B checkpoint schema")
    if expected["initial_x"].tobytes() != x0.tobytes():
        raise ValueError("L-BFGS-B checkpoint belongs to a different starting point")
    return expected


def _evaluate(fun, state):
    x = state["x"]
    if state["nfev"] == 0 or not np.array_equal(x, state["cached_x"]):
        value, gradient = fun(x.copy())
        gradient = np.asarray(gradient, dtype=np.float64)
        if gradient.shape != x.shape:
            raise ValueError("L-BFGS-B objective gradient shape must match x")
        state["cached_f"][()] = np.asarray(value).item()
        state["cached_g"][:] = gradient
        state["cached_x"][:] = x
        state["nfev"][()] += 1
    state["f"][()] = state["cached_f"]
    state["g"][:] = state["cached_g"]


def _result(state):
    task, detail = (int(code) for code in state["task"])
    complete = bool(state["finished"])
    nfev = int(state["nfev"])
    nit = int(state["nit"])
    message = f"{_lbfgsb_py.status_messages[task]}: {_lbfgsb_py.task_messages[detail]}"
    if not complete:
        message = "Invocation watchdog reached at a resumable solver boundary"
    return {
        "status": "solver_complete" if complete else "deadline",
        "success": complete and task == 4,
        "task": [task, detail],
        "message": message,
        "nfev": nfev,
        "nit": nit,
        "fun": float(state["f"]) if nfev else None,
        "gradient_inf": float(np.max(np.abs(state["g"]))) if nfev else None,
        "elapsed_wall_seconds": float(state["elapsed_wall_seconds"]),
        "elapsed_process_seconds": float(state["elapsed_process_seconds"]),
    }


def solve(fun, x0, *, state=None, checkpoint=None, seconds=120.0):
    """Run a single watchdog interval and return a result and NPZ-ready state.

    Checkpoints contain full reverse-communication workspaces. The caller must
    bind the objective and input identities before resuming. The watchdog stops
    between solver operations, so an ongoing objective call can finish first.
    """
    if scipy.__version__ != SCIPY_VERSION:
        raise RuntimeError(f"L-BFGS-B checkpoint layout requires SciPy {SCIPY_VERSION}")
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("seconds must be finite and positive")
    x0 = np.asarray(x0, dtype=np.float64)
    if x0.ndim != 1 or x0.size == 0 or not np.all(np.isfinite(x0)):
        raise ValueError("x0 must be a finite, nonempty one-dimensional array")
    state = _initialize(x0) if state is None else _restore(x0, state)
    if state["finished"]:
        return _result(state), state

    n = x0.size
    nbd = np.zeros(n, dtype=np.int32)
    low_bnd = np.zeros(n, dtype=np.float64)
    upper_bnd = np.zeros(n, dtype=np.float64)
    wall_start = time.monotonic()
    process_start = time.process_time()
    previous_wall = float(state["elapsed_wall_seconds"])
    previous_process = float(state["elapsed_process_seconds"])
    last_checkpoint = wall_start

    def publish():
        state["elapsed_wall_seconds"][()] = previous_wall + time.monotonic() - wall_start
        state["elapsed_process_seconds"][()] = (
            previous_process + time.process_time() - process_start
        )
        if checkpoint is not None:
            checkpoint({key: value.copy() for key, value in state.items()})

    # ScalarFunction evaluates the starting point before SciPy enters setulb.
    if state["nfev"] == 0:
        _evaluate(fun, state)
    while time.monotonic() - wall_start < seconds:
        _lbfgsb.setulb(
            MAXCOR, state["x"], low_bnd, upper_bnd, nbd, state["f"], state["g"],
            FACTR, PGTOL, state["wa"], state["iwa"], state["task"], state["lsave"],
            state["isave"], state["dsave"], MAXLS, state["ln_task"],
        )
        task = int(state["task"][0])
        if task == 3:
            _evaluate(fun, state)
        elif task == 1:
            state["nit"][()] += 1
            if state["nit"] >= MAXITER:
                state["task"][:] = (5, 504)
            elif state["nfev"] > MAXFUN:
                state["task"][:] = (5, 502)
        else:
            state["finished"][()] = True
            break

        if checkpoint is not None and time.monotonic() - last_checkpoint >= CHECKPOINT_INTERVAL:
            publish()
            last_checkpoint = time.monotonic()
    publish()
    return _result(state), state
