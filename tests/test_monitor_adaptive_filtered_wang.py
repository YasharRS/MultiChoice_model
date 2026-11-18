"""Mock future-only orchestration; never starts a real observer or remote job."""
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import tools


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent/"Multichoice_goal38_approved_c119e37"
_spec = importlib.util.spec_from_file_location("future_monitor", ROOT/"tools/monitor_adaptive_filtered_wang.py")
monitor = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(monitor)
RETAINED_SIGNALS = monitor.retained_signals


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return monitor.pin(path)


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    prepared = put(tmp_path/"prepared.json", dict(tasks={task:{} for task in ("3class", "4class")}))
    entries = []
    for task in ("3class", "4class"):
        native = dict(task=task, phase="all")
        expected = put(tmp_path/task/"expected.json", dict(schema="filtered_wang_next_native_request_v1", task=task,
            target_sha256="t"*64, native_request=native, actual_native_measurements_required=True, accepted=False,
            final_identity_locked=False, remote_submissions=0))
        history = put(tmp_path/task/"history.json", dict(schema="filtered_wang_actual_native_history_v1", task=task,
            prepared_run=prepared, next_request=expected, target_sha256="t"*64, accepted=False))
        notebook = put(tmp_path/task/"notebook.json", {"fixture":True})
        plan = put(tmp_path/task/"paired_plan.json", {"fixture":True})
        ref = "owner/"+task
        deployment = put(tmp_path/task/"deployment.json", dict(schema="wang_accuracy_dt_private_deployment_v1", task=task,
            status="exact_private_v1", adaptive_next_request=expected, request=native, source_fingerprint="s"*64,
            job=dict(kernel_slug=ref, account="owner", expected_version_number=1), notebook=notebook, plan=plan,
            submission=dict(version_number=1, ref=ref, machine_shape="NvidiaTeslaT4", source_fingerprint="s"*64)))
        put(tmp_path/task/"official_start_attestation.json", dict(ref=ref, version_number=1,
            is_private=True, machine_shape="NvidiaTeslaT4", source_fingerprint="s"*64))
        entries.append(dict(deployment=deployment, prior_history=history, expected_request=expected))
    plan_pin = put(tmp_path/"mock_plan.json", entries)
    args = SimpleNamespace(plan=Path(plan_pin["path"]), prepared=Path(prepared["path"]), base_repo=BASE,
        output=tmp_path/"controller", api_python=Path("C:/isolated/python313.exe"), numerical_python=Path("C:/numeric/python.exe"),
        poll_seconds=30, max_polls=3, max_seconds=600., observe_timeout=240., gp_max_seconds=5.)
    source = tmp_path/"mock_source.py"
    source.write_text("# stable fixture source", encoding="utf-8")
    monkeypatch.setattr(monitor, "source_paths", lambda _: [source])
    monkeypatch.setattr(monitor.time, "sleep", lambda _: None)
    monkeypatch.setattr(monitor, "retained_signals", lambda *_: dict(gpu_fresh=False))
    events, locks, active = [], [], set()
    @contextmanager
    def lock(path):
        path = Path(path)
        if path in active:
            raise RuntimeError("Another process is using this deployment state")
        active.add(path)
        locks.append(path)
        try:
            yield
        finally:
            active.remove(path)
    api = SimpleNamespace(state_lock=lock)
    monkeypatch.setitem(sys.modules, "tools.kaggle_parallel_vision", api)
    monkeypatch.setattr(tools, "kaggle_parallel_vision", api, raising=False)
    observations = {task:[("COMPLETE", True)] for task in ("3class", "4class")}
    failures = set()
    def execute(command, cwd, log, *, timeout):
        command = [str(x) for x in command]
        assert "submit" not in command
        if "observe" in command:
            assert command[1:4] == ["-B", "-m", "tools.deploy_wang_accuracy_dt"]
            deployment = Path(command[-1])
            task = monitor.read(deployment)["task"]
            status, complete = observations[task].pop(0)
            put(deployment.parent/"watch.json", dict(ref="owner/"+task, version=1, status=status,
                checked_at="2026-11-18T00:00:00Z", available_files=10, downloaded_files=10 if complete else 0,
                backup_complete=complete, inventory=str(deployment.parent/"inventory.json")))
            events.append((task, "observe"))
        elif "--collect" in command:
            assert command[2].endswith("adaptive_filtered_wang_gpu.py")
            task = monitor.read(Path(command[command.index("--collect")+1]))["task"]
            output = Path(command[command.index("--output")+1])
            if (task, "collect") in failures:
                put(output/"failure.json", dict(cause="preserve this failed review"))
                raise monitor.LocalStageError("Mock independent review failed")
            put(output/"verified_bank.json", dict(fixture=True))
            events.append((task, "collect"))
        elif command[2].endswith("advance_filtered_native_wang.py"):
            assert "--bank" in command and "--history" in command and "--expected-request" in command
            history = Path(command[command.index("--history")+1])
            expected = Path(command[command.index("--expected-request")+1])
            task = monitor.read(history)["task"]
            assert monitor.read(expected)["task"] == task
            output = Path(command[command.index("--output")+1])
            put(output/"advance.json", dict(task=task, fixture=True))
            events.append((task, "advance"))
        else:
            assert command[2].endswith("route_filtered_wang_bayesian.py") and "--advance" in command
            advance = Path(command[command.index("--advance")+1])
            task = monitor.read(advance)["task"]
            output = Path(command[command.index("--output")+1])
            history = put(output/"history.json", dict(fixture=True))
            put(output/"route.json", dict(schema="filtered_wang_authenticated_Bayesian_route_v1", task=task,
                source_advance=monitor.pin(advance), actual_history=history, next_request=None,
                decision=dict(status="await_more_actual_measurements"), remote_submissions=0, accepted=False))
            events.append((task, "route"))
    monkeypatch.setattr(monitor, "execute", execute)
    return args, entries, observations, events, locks, failures, execute, source


def test_two_exact_jobs_pipeline_and_per_job_long_locks(fixture):
    args, _, _, events, locks, *_ = fixture
    result = monitor.run(args)
    assert result["status"] == "adaptive_round_routed" and result["submissions_performed"] == 0
    assert [x[1] for x in events] == ["observe", "collect", "advance", "route"]*2
    assert len(locks) == 3
    assert sum(x.name == "adaptive_observer_controller" for x in locks) == 2
    assert all(row["stage"] == "policy_routed" and row["next_request"] is None for row in result["tasks"].values())
    assert any(path.endswith("mock_plan.json") for path in result["bindings"])


def test_one_task_can_progress_without_waiting_for_the_other(fixture):
    args, entries, _, events, locks, *_ = fixture
    put(args.plan, entries[:1])
    result = monitor.run(args)
    assert set(result["tasks"]) == {"3class"}
    assert [x[1] for x in events] == ["observe", "collect", "advance", "route"]
    assert len(locks) == 2


def test_terminal_failed_outputs_preserved_while_other_job_routes(fixture):
    args, _, observations, events, *_ = fixture
    observations["3class"] = [("ERROR", False), ("ERROR", True)]
    result = monitor.run(args)
    assert result["status"] == "action_required"
    assert result["tasks"]["3class"]["stage"] == "terminal_failure_preserved_requires_cause_review"
    assert result["tasks"]["4class"]["stage"] == "policy_routed"
    assert [x[1] for x in events if x[0] == "3class"] == ["observe", "observe"]


def test_failed_independent_review_is_preserved_and_other_task_continues(fixture):
    args, _, _, events, _, failures, *_ = fixture
    failures.add(("3class", "collect"))
    result = monitor.run(args)
    assert result["status"] == "action_required"
    assert result["tasks"]["3class"]["failed_stage"] == "native_review"
    assert monitor.read(args.output/"3class/native_review_01/failure.json")["cause"] == "preserve this failed review"
    assert result["tasks"]["4class"]["stage"] == "policy_routed"


def test_partial_review_never_overwritten(fixture):
    args, _, _, events, *_ = fixture
    partial = args.output/"3class/native_review_01"
    put(partial/"failure.json", dict(cause="kept"))
    result = monitor.run(args)
    assert monitor.read(partial/"failure.json")["cause"] == "kept"
    assert not (partial/"verified_bank.json").exists()
    assert result["tasks"]["3class"]["stage"] == "local_stage_failure_preserved_requires_review"
    assert result["tasks"]["4class"]["stage"] == "policy_routed"


def test_changed_bound_source_stops_before_second_poll(fixture, monkeypatch):
    args, _, observations, events, _, _, _, source = fixture
    observations.update({task:[("RUNNING", False)] for task in observations})
    monkeypatch.setattr(monitor.time, "sleep", lambda _: source.write_text("# changed", encoding="utf-8"))
    with pytest.raises(monitor.SourceChanged):
        monitor.run(args)
    assert len(events) == 2


def test_watchdog_does_not_claim_scientific_completion(fixture):
    args, _, observations, events, *_ = fixture
    args.max_polls = 1
    observations.update({task:[("QUEUED", False)] for task in observations})
    result = monitor.run(args)
    assert result["status"] == "operational_watchdog_reached_not_scientific_stop"
    assert result["accepted"] is False
    assert all(row["gpu_fresh"] is False for row in result["tasks"].values())


def test_plan_rejects_mutated_expected_request_before_observation(fixture):
    args, entries, _, events, *_ = fixture
    expected = Path(entries[0]["expected_request"]["path"])
    put(expected, dict(changed=True))
    with pytest.raises(ValueError, match="Pinned"):
        monitor.run(args)
    assert events == []


def test_resume_keeps_completed_outputs_and_rejects_changed_runtime(fixture):
    args, _, _, events, *_ = fixture
    result = monitor.run(args)
    count = len(events)
    assert monitor.run(args)["status"] == "adaptive_round_routed" and len(events) == count
    args.api_python = Path("C:/another/python.exe")
    with pytest.raises(ValueError, match="same bound"):
        monitor.run(args)


def test_local_children_single_threaded_and_failure_log_redacts_credentials(tmp_path, monkeypatch):
    captured = {}
    def subprocess_run(command, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(returncode=1, stdout="partial evidence", stderr="Bearer SECRET https://signed.invalid/?token=SECRET")
    monkeypatch.setattr(monitor.subprocess, "run", subprocess_run)
    with pytest.raises(monitor.LocalStageError):
        monitor.execute(["python", "-B", "some_file.py"], tmp_path, tmp_path/"failure.log", timeout=10)
    assert all(captured["env"][name] == "1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "TORCH_NUM_THREADS"))
    assert "SECRET" not in (tmp_path/"failure.log").read_text()
    assert "partial evidence" in (tmp_path/"failure.log").read_text()


def test_source_inventory_includes_numeric_review_router_and_gp_sources():
    paths = monitor.source_paths(BASE)
    assert all(path.is_file() for path in paths)
    names = {path.name for path in paths}
    assert {"filtered_wang_bayesian.py", "route_filtered_wang_bayesian.py", "adaptive_filtered_wang_gpu.py",
            "review_sized_wang_hosted.py", "synaptic_precision_graph.py", "vision_gpu_telemetry.py"} <= names


def test_second_controller_cannot_observe_same_future_job_under_another_output(fixture, monkeypatch):
    args, _, _, events, _, _, execute, _ = fixture
    attempted = []
    def nested(command, cwd, log, *, timeout):
        if "observe" in [str(x) for x in command] and not attempted:
            attempted.append(True)
            duplicate = SimpleNamespace(**{k:v for k, v in vars(args).items() if k != "_deadline"})
            duplicate.output = args.output.with_name("duplicate_controller")
            with pytest.raises(RuntimeError, match="Another process"):
                monitor.run(duplicate)
        execute(command, cwd, log, timeout=timeout)
    monkeypatch.setattr(monitor, "execute", nested)
    assert monitor.run(args)["status"] == "adaptive_round_routed"
    assert sum(stage == "observe" for _, stage in events) == 2


def test_retained_timestamped_gpu_signal_is_fresh_only_for_running_exact_version(fixture, monkeypatch):
    monkeypatch.setitem(sys.modules, "tools.vision_artifacts", SimpleNamespace(_io_path=lambda path: path))
    args, entries, *_ = fixture
    deployment = Path(entries[0]["deployment"]["path"])
    stamp = datetime.now(timezone.utc).isoformat()
    sample = dict(schema="vision_gpu_telemetry_v1", ref="owner/3class", version_number=1, measured_at=stamp,
        source="notebook_nvidia_smi", gpus=[dict(index=0, name="T4", utilization_percent=15, memory_used_bytes=100)])
    progress = dict(ref="owner/3class", version_number=1, task="3class", measured_at=stamp,
        phase="native_measurement", batches_done=1, batches_total=27, cached_data_batches=0, fresh_data_batches_done=1)
    log = put(deployment.parent/"logs/stream.json", dict(schema="vision_live_log_backup_v1", source="kaggle_exact_version_log_stream",
        ref="owner/3class", version_number=1, events=[dict(data="VISION_GPU "+json.dumps(sample)+"\nWANG_PROGRESS "+json.dumps(progress))]))
    inventory = put(deployment.parent/"inventory.json", dict(ref="owner/3class", version_number=1,
        live_log_backup=dict(manifest_path=log["path"], events=1)))
    watch = dict(ref="owner/3class", version=1, status="RUNNING", inventory=inventory["path"])
    actual = RETAINED_SIGNALS(watch, deployment)
    assert actual["gpu_fresh"] is True and actual["native_progress"]["fresh_data_batches_done"] == 1
    assert RETAINED_SIGNALS(dict(watch, status="QUEUED"), deployment)["gpu_fresh"] is False
    # Poll/receipt time must not turn an old measurement into a fresh one.
    sample["measured_at"] = (datetime.now(timezone.utc)-timedelta(seconds=120)).isoformat()
    put(Path(log["path"]), dict(schema="vision_live_log_backup_v1", source="kaggle_exact_version_log_stream",
        ref="owner/3class", version_number=1, events=[dict(data="VISION_GPU "+json.dumps(sample))]))
    assert RETAINED_SIGNALS(watch, deployment)["gpu_fresh"] is False


def test_local_child_timeout_is_clamped_to_operational_watchdog(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(monitor, "execute", lambda *_, **kw: seen.append(kw["timeout"]))
    clock = monitor.time.monotonic()
    monitor.bounded_child(["python"], tmp_path, tmp_path/"log", timeout=600, deadline=clock+2.)
    assert 0 < seen[0] <= 2.
    with pytest.raises(monitor.OperationalWatchdog):
        monitor.bounded_child(["python"], tmp_path, tmp_path/"log", timeout=600, deadline=clock-1.)
