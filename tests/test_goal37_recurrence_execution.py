"""Execution safety for the finite native optimization loop, with no remote calls."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import threading

import pytest

from tools import run_goal37_recurrence_loop as loop


def instance(tmp_path, monkeypatch):
    monkeypatch.setattr(loop, "registration", lambda path: {})
    monkeypatch.setattr(loop, "WORK", tmp_path)
    run = loop.Loop(tmp_path / "registration.json", tmp_path / "output")
    run.output.mkdir()
    run.state = dict(steps={}, status="running")
    return run


def test_output_cannot_escape_project_work(tmp_path, monkeypatch):
    monkeypatch.setattr(loop, "WORK", tmp_path / "work")
    with pytest.raises(ValueError):
        loop.managed(tmp_path / "outside")


def test_completed_step_reuses_exact_bytes_without_another_child(tmp_path, monkeypatch):
    run = instance(tmp_path, monkeypatch)
    product = run.output / "result.json"
    product.write_text('{"measured":true}')
    run.state["steps"]["ask-01"] = dict(status="complete", outputs=[loop.bind(product)])
    monkeypatch.setattr(loop.subprocess, "Popen", lambda *a, **k: pytest.fail("Duplicate child"))
    run.step("ask-01", "unused", [])
    product.write_text('{"measured":false}')
    with pytest.raises(ValueError, match="Immutable dependency"):
        run.step("ask-01", "unused", [])


@pytest.mark.parametrize("status", ["starting", "running", "watchdog_needs_reconciliation", "needs_cause_review"])
def test_uncertain_prior_attempt_never_restarts(tmp_path, monkeypatch, status):
    run = instance(tmp_path, monkeypatch)
    run.state["steps"]["native-01"] = dict(status=status, pid=12345)
    monkeypatch.setattr(loop.subprocess, "Popen", lambda *a, **k: pytest.fail("Unsafe repeat"))
    with pytest.raises(RuntimeError, match="Reconcile"):
        run.step("native-01", "unused", [])


def test_observation_timeout_keeps_existing_child_and_blocks_duplicate(tmp_path, monkeypatch):
    run = instance(tmp_path, monkeypatch)
    class Child:
        pid = 6789
        def wait(self, timeout):
            raise subprocess.TimeoutExpired("registered-child", timeout)
    monkeypatch.setattr(loop.subprocess, "Popen", lambda *a, **k: Child())
    with pytest.raises(RuntimeError, match="existing child"):
        run.step("native-01", "unused", [], watchdog=1)
    saved = json.loads(run.state_path.read_text())
    prior = saved["steps"]["native-01"]
    assert prior["status"] == "watchdog_needs_reconciliation"
    assert prior["pid"] == 6789 and prior["child_stopped"] is False
    monkeypatch.setattr(loop.subprocess, "Popen", lambda *a, **k: pytest.fail("Duplicate child"))
    with pytest.raises(RuntimeError, match="Reconcile"):
        run.step("native-01", "unused", [])


def test_two_single_thread_workers_preserve_both_receipts(tmp_path, monkeypatch):
    run = instance(tmp_path, monkeypatch)
    barrier = threading.Barrier(2)
    seen = []
    class Child:
        pid = 4567
        def __init__(self, command, **kwargs):
            seen.append(kwargs["env"])
            self.product = Path(command[-1])
        def wait(self, timeout):
            barrier.wait(timeout=5)
            self.product.write_text('{"complete":true}')
            return 0
    monkeypatch.setattr(loop.subprocess, "Popen", Child)
    def execute(index):
        product = run.output / f"result{index}.json"
        run.step(f"score-{index}", "unused", [product], interpreter="numerical", outputs=[product])
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(execute, (0, 1)))
    saved = json.loads(run.state_path.read_text())
    assert set(saved["steps"]) == {"score-0", "score-1"}
    assert all(x["status"] == "complete" for x in saved["steps"].values())
    assert len(seen) == 2
    assert all(x["OMP_NUM_THREADS"] == x["OPENBLAS_NUM_THREADS"] == "1" for x in seen)
