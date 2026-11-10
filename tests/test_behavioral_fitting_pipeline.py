"""Offline lifecycle tests; no neural simulation, fitting or network calls."""
from copy import deepcopy
from pathlib import Path
import subprocess
import sys
import threading
from unittest.mock import Mock

import pytest

from tools import run_behavioral_fitting as runner


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    tools = root / "tools"
    tools.mkdir(parents=True)
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setattr(runner, "ROOT", root)
    monkeypatch.setattr(runner, "WORK", work)
    monkeypatch.setattr(runner, "INTERPRETERS", {"numerical": Path(sys.executable)})
    source = tools / "registered.py"
    source.write_text("# registered offline fixture\n", encoding="utf-8")
    goal = root / "goal.json"
    dependency = root / "contract.json"
    runner.write_json(goal, {"status": "active_unachieved"})
    runner.write_json(dependency, {"fold": "ownTRAIN"})
    def bound(path):
        return dict(path=str(path), sha256=runner.sha(path))
    def step(name, **extra):
        value = dict(id=name, program=bound(source), interpreter="numerical", arguments=["--output", "{output}/" + name + ".json"],
                     timeout_seconds=5, outputs=[dict(path="{output}/" + name + ".json", statuses=["reviewed"])])
        value.update(extra)
        return value
    path = root / "plan.json"
    plan = dict(schema="reproducible_behavioral_fitting_plan_v1", goal=bound(goal), dependencies=[bound(dependency)],
                max_parallel=2, steps=[step("first")])
    def save(value=None):
        runner.write_json(path, value or plan)
        return path
    save()
    return dict(root=root, work=work, output=work / "execution", source=source, goal=goal,
                dependency=dependency, plan=plan, path=path, save=save, step=step, bound=bound)


def fake_execute_factory(calls):
    def execute(step, output, run_stamp):
        calls.append(step["id"])
        report = output / (step["id"] + ".json")
        runner.write_json(report, dict(status="reviewed", eligible=False))
        return dict(status="complete", outputs=runner.output_proofs(step, output, run_stamp))
    return execute


@pytest.mark.parametrize("target", ["source", "goal", "dependency"])
def test_immutable_program_goal_and_contract_bindings(pipeline, target):
    pipeline[target].write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        runner.validate_plan(pipeline["path"])


@pytest.mark.parametrize("mutation", ["duplicate", "bad_dependency", "workers", "argv", "watchdog"])
def test_invalid_plan_fails_before_any_child(pipeline, mutation):
    plan = deepcopy(pipeline["plan"])
    if mutation == "duplicate": plan["steps"].append(deepcopy(plan["steps"][0]))
    elif mutation == "bad_dependency": plan["steps"][0]["requires"] = ["later"]
    elif mutation == "workers": plan["max_parallel"] = 3
    elif mutation == "argv": plan["steps"][0]["arguments"] = "unsafe shell string"
    else: plan["steps"][0]["timeout_seconds"] = 0
    with pytest.raises(ValueError):
        runner.validate_plan(pipeline["save"](plan))


def test_completed_resume_never_repeats_step_or_claims_goal_success(pipeline, monkeypatch):
    calls = []
    monkeypatch.setattr(runner, "_execute", fake_execute_factory(calls))
    assert runner.run(pipeline["path"], pipeline["output"]) == 0
    assert runner.run(pipeline["path"], pipeline["output"]) == 0
    assert calls == ["first"]
    state = runner.read(pipeline["output"] / "pipeline.json")
    assert state["status"] == "registered_stages_finished"
    assert state["goal_complete"] is False


def test_resume_rejects_mutated_completed_output(pipeline, monkeypatch):
    monkeypatch.setattr(runner, "_execute", fake_execute_factory([]))
    runner.run(pipeline["path"], pipeline["output"])
    (pipeline["output"] / "first.json").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        runner.run(pipeline["path"], pipeline["output"])


def test_byte_different_plan_cannot_resume(pipeline, monkeypatch):
    monkeypatch.setattr(runner, "_execute", fake_execute_factory([]))
    runner.run(pipeline["path"], pipeline["output"])
    pipeline["save"](dict(pipeline["plan"], note="new plan identity"))
    with pytest.raises(ValueError, match="byte-identical"):
        runner.run(pipeline["path"], pipeline["output"])


def test_partial_unknown_attempt_cannot_be_duplicated(pipeline, monkeypatch):
    calls = []
    monkeypatch.setattr(runner, "_execute", fake_execute_factory(calls))
    output = pipeline["output"]
    output.mkdir()
    runner.write_json(output / "pipeline.json", dict(plan=pipeline["bound"](pipeline["path"]),
                      run_stamp="fixed", steps={"first": dict(status="running", pid=123)}, goal_complete=False))
    assert runner.run(pipeline["path"], output) == 2
    assert calls == []
    assert runner.read(output / "pipeline.json")["status"] == "needs_prior_attempt_reconciliation"


def test_child_completed_receipt_recovers_parent_crash_without_rerun(pipeline, monkeypatch):
    output = pipeline["output"]
    (output / "first").mkdir(parents=True)
    runner.write_json(output / "first.json", dict(status="reviewed"))
    receipt = dict(status="complete", outputs=runner.output_proofs(pipeline["plan"]["steps"][0], output, "fixed"))
    runner.write_json(output / "first/attempt.json", receipt)
    runner.write_json(output / "pipeline.json", dict(plan=pipeline["bound"](pipeline["path"]), run_stamp="fixed",
                      steps={"first": dict(status="running")}, goal_complete=False))
    execute = Mock(side_effect=AssertionError("must not repeat completed child"))
    monkeypatch.setattr(runner, "_execute", execute)
    assert runner.run(pipeline["path"], output) == 0
    execute.assert_not_called()


def test_false_registered_gate_propagates_to_descendants(pipeline, monkeypatch):
    steps = [pipeline["step"]("first"), pipeline["step"]("native", requires=["first"],
             when=dict(path="{output}/first.json", pointer="/eligible", equals=True)),
             pipeline["step"]("observer", requires=["native"])]
    pipeline["save"](dict(pipeline["plan"], steps=steps))
    calls = []
    monkeypatch.setattr(runner, "_execute", fake_execute_factory(calls))
    assert runner.run(pipeline["path"], pipeline["output"]) == 0
    assert calls == ["first"]
    state = runner.read(pipeline["output"] / "pipeline.json")
    assert state["steps"]["native"]["status"] == state["steps"]["observer"]["status"] == "skipped_by_registered_gate"


def test_outputs_cannot_borrow_another_execution(pipeline):
    old = pipeline["work"] / "old.json"
    runner.write_json(old, dict(status="reviewed"))
    step = pipeline["step"]("first", outputs=[dict(path=str(old))])
    with pytest.raises(ValueError, match="another execution"):
        runner.output_proofs(step, pipeline["output"], "fixed")
    with pytest.raises(ValueError, match="inside"):
        runner.managed(pipeline["root"] / "outside.json")


@pytest.mark.parametrize("exit_code,status,expected", [(0, "reviewed", "complete"),
    (2, "reviewed", "needs_cause_review"), (0, "invalid", "needs_cause_review")])
def test_explicit_argv_single_thread_and_exit_status_guards(pipeline, monkeypatch, exit_code, status, expected):
    output = pipeline["output"]
    output.mkdir()
    runner.write_json(output / "first.json", dict(status=status))
    launched = []
    class Process:
        pid = 456
        def wait(self, timeout):
            assert timeout == 5
            return exit_code
    def popen(command, **kwargs):
        launched.append((command, kwargs))
        return Process()
    monkeypatch.setattr(runner.subprocess, "Popen", popen)
    result = runner._execute(pipeline["plan"]["steps"][0], output, "fixed")
    assert result["status"] == expected
    assert result["scientific_acceptance"] is False
    command, options = launched[0]
    assert isinstance(command, list) and options["shell"] is False
    assert all(options["env"][name] == "1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"))


def test_watchdog_preserves_live_child_and_requires_reconciliation(pipeline, monkeypatch):
    output = pipeline["output"]
    output.mkdir()
    process = Mock(pid=456)
    process.wait.side_effect = subprocess.TimeoutExpired("fixture", 5)
    monkeypatch.setattr(runner.subprocess, "Popen", Mock(return_value=process))
    result = runner._execute(pipeline["plan"]["steps"][0], output, "fixed")
    assert result["status"] == "watchdog_needs_reconciliation"
    assert result["child_stopped"] is False
    process.kill.assert_not_called()
    process.terminate.assert_not_called()


def test_parallel_registered_workers_never_exceed_two(pipeline, monkeypatch):
    pipeline["save"](dict(pipeline["plan"], steps=[pipeline["step"](f"step{i}") for i in range(4)]))
    lock = threading.Lock()
    both_started = threading.Event()
    active = 0
    maximum = 0
    def execute(step, output, run_stamp):
        nonlocal active, maximum
        with lock:
            active += 1
            maximum = max(maximum, active)
            if active == 2: both_started.set()
        assert both_started.wait(timeout=5)
        result = fake_execute_factory([])(step, output, run_stamp)
        with lock: active -= 1
        return result
    monkeypatch.setattr(runner, "_execute", execute)
    assert runner.run(pipeline["path"], pipeline["output"]) == 0
    assert maximum == 2


def test_existing_unrecorded_directory_is_preserved(pipeline, monkeypatch):
    pipeline["output"].mkdir()
    (pipeline["output"] / "partial.log").write_text("preserve", encoding="utf-8")
    execute = Mock()
    monkeypatch.setattr(runner, "_execute", execute)
    with pytest.raises(FileExistsError, match="partial"):
        runner.run(pipeline["path"], pipeline["output"])
    execute.assert_not_called()
