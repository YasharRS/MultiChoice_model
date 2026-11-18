"""RAM-only orchestration mocks. No APIs, subprocesses, fits or packet actions."""
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import tools

from tools import monitor_intrinsic_filtered_wang as monitor


class RAM:
    def __init__(self):
        self.files, self.directories = {}, set()

    def key(self, path):
        return str(Path(path).resolve())

    def mkdir(self, path):
        path = Path(path).resolve()
        self.directories.add(str(path))
        self.directories.update(str(parent) for parent in path.parents)

    def text(self, path, value):
        self.mkdir(Path(path).parent)
        self.files[self.key(path)] = str(value).encode()

    def put(self, path, value):
        self.text(path, json.dumps(value, sort_keys=True, allow_nan=False))
        return self.pin(path)

    def read_bytes(self, path):
        return self.files[self.key(path)]

    def read(self, path):
        return json.loads(self.read_bytes(path))

    def sha(self, path):
        return hashlib.sha256(self.read_bytes(path)).hexdigest()

    def pin(self, path):
        return dict(path=self.key(path), sha256=self.sha(path))

    def exists(self, path):
        return self.key(path) in self.files or self.key(path) in self.directories

    def new_bytes(self, path, value):
        if self.exists(path):
            if self.read_bytes(path) != value:
                raise ValueError("Preserved bytes differ")
        else:
            self.mkdir(Path(path).parent)
            self.files[self.key(path)] = value


@pytest.fixture
def scenario(monkeypatch):
    ram = RAM()
    for name in ("read", "sha", "pin", "read_bytes", "exists", "mkdir", "write_text", "write_bytes_new", "save"):
        replacement = {"write_text": ram.text, "write_bytes_new": ram.new_bytes, "save": ram.put}.get(name, getattr(ram, name, None))
        monkeypatch.setattr(monitor, name, replacement)
    root = Path("C:/RAM_intrinsic_monitor")
    base = root/"approved"
    common = ram.put(root/"registration.json", {})
    paired = ram.put(root/"paired_plan.json", {})
    prepared_doc = dict(schema="filtered_DT3_C1_native_fitting_run_v1", scope=monitor.SCOPE,
                        accepted=False, raw_human_upload_allowed=False, tasks={})
    locks, histories, expected, docs = {}, {}, {}, {}
    for task, owner in (("3class", "hmohammadi03"), ("4class", "barekati77")):
        folder = root/task
        target = ram.put(folder/"target.json", dict(target_sha256="t"*64))
        geometry = dict(total_neurons=1000*int(task[0]), geometry_sha256="g"*64)
        protocol = dict(stimulus_duration_ms=500., threshold_hz=25., protocol_sha256="p"*64)
        original = ram.put(folder/"original_lock.json", dict(DT_slope=1., DT_offset_s=.4,
            offset_frozen_for_all_candidates=True, fitted_DT_regression=False, fitted_probabilistic_choice_readout=False,
            geometry=geometry, native_protocol=protocol))
        prepared_doc["tasks"][task] = dict(target=target, reference_lock=original)
        center = dict(excitatory_tau_ms=20., inhibitory_tau_ms=10., w_plus=1.6, inhibition_scale=1.)
        registry = ram.put(folder/"registry.json", dict(phase="intrinsic", registry_sha256="r"*64,
            parameters=[dict(name=name, center=center[name], step=1.) for name in monitor.PRIMARY]))
        spec = dict(unit_fixture=True, coordinates=[0.]*(int(task[0])-1))
        lock = dict(schema="filtered_wang_intrinsic_bridge_lock_v1", task=task, scope=monitor.SCOPE,
            prepared_run=None, qualified_for_intrinsic_search=True, final_fit_accepted=False,
            DT_slope=1., DT_offset_s=.4, geometry=geometry, native_protocol=protocol, parameter_registry=registry,
            base_bridge_sha256="b"*64, base_evidence_sha256="e"*64, selected_class_gain_spec=spec,
            selected_head_sha256=monitor._digest(dict(base_bridge_sha256="b"*64, class_gain_spec=spec)),
            current_intrinsic_parameters=center, selected_reference_bank=common, original_baseline_bank=common,
            registration=common, paired_plan=paired)
        locks[task] = lock
        docs[task] = dict(folder=folder, owner=owner, registry=registry, target=target)
    prepared = ram.put(root/"prepared.json", prepared_doc)
    entries = []
    for task, lock in locks.items():
        folder, owner = docs[task]["folder"], docs[task]["owner"]
        lock["prepared_run"] = prepared
        lock_pin = ram.put(folder/"bridge_lock.json", lock)
        changed = dict(lock["current_intrinsic_parameters"], excitatory_tau_ms=21.)
        trials = [dict(id="reference-selected-head", parameters=lock["current_intrinsic_parameters"], repeat_ids=[0],
            threshold_hz=25., thresholds_hz=[25.], class_gain_spec=lock["selected_class_gain_spec"]),
            dict(id="tauE-plus", parameters=changed, repeat_ids=[0], threshold_hz=25., thresholds_hz=[25.], class_gain_spec=lock["selected_class_gain_spec"])]
        native = dict(schema="filtered_wang_intrinsic_native_requests_v1", task=task, phase="all", scope=monitor.SCOPE,
            bridge_lock_sha256=lock_pin["sha256"], selected_head_sha256=lock["selected_head_sha256"],
            selected_reference_bank_sha256=common["sha256"], filtered_target_sha256="t"*64,
            filtered_target_file_sha256=docs[task]["target"]["sha256"], base_bridge_sha256="b"*64,
            base_evidence_sha256="e"*64, baseline_bank_sha256=common["sha256"], paired_plan_sha256=paired["sha256"],
            registration=common, trials=trials)
        envelope = dict(schema="filtered_wang_intrinsic_next_native_request_v1", task=task, scope=monitor.SCOPE,
            bridge_lock=lock_pin, selected_head_sha256=lock["selected_head_sha256"], target_sha256="t"*64,
            registry=docs[task]["registry"], native_request=native, actual_native_measurements_required=True,
            accepted=False, final_identity_locked=False, remote_submissions=0)
        request_pin = expected[task] = ram.put(folder/"next_request.json", envelope)
        history = dict(schema="filtered_wang_intrinsic_actual_history_v1", task=task, scope=monitor.SCOPE,
            accepted=False, bridge_lock=lock_pin, next_request=request_pin, registry_sha256="r"*64,
            selected_head_sha256=lock["selected_head_sha256"], target_sha256="t"*64, records=[dict(actual_fixture=True)])
        history_pin = histories[task] = ram.put(folder/"history.json", history)
        notebook = dict(cells=[dict(cell_type="code", source=["# No real API or neural code\n", "fixture=True\n"])])
        book_pin = ram.put(folder/"notebook.ipynb", notebook)
        fingerprint = monitor.notebook_fingerprint(notebook)
        ref = owner+"/intrinsic-"+task
        doc = dict(schema="wang_accuracy_dt_private_deployment_v1", task=task, status="exact_private_v1",
            intrinsic_next_request=request_pin, request=native, source_fingerprint=fingerprint,
            request_content_sha256=monitor._digest(native), notebook=book_pin, plan=paired,
            job=dict(kernel_slug=ref, account=owner, expected_version_number=1, notebook_sha256=book_pin["sha256"]),
            submission=dict(version_number=1, ref=ref, machine_shape="NvidiaTeslaT4", source_fingerprint=fingerprint))
        deployment = ram.put(folder/"deployment.json", doc)
        ram.put(folder/"official_start_attestation.json", dict(ref=ref, version_number=1,
            is_private=True, machine_shape="NvidiaTeslaT4", source_fingerprint=fingerprint))
        ram.put(folder/"local_preparation.json", dict(schema="intrinsic_filtered_wang_local_preparation_v1",
            prepared_run=prepared, bridge_lock=lock_pin, history=history_pin, next_request=request_pin,
            execution_binding=dict(selected_head_sha256=lock["selected_head_sha256"])))
        entries.append(dict(bridge_lock=lock_pin, deployment=deployment, prior_history=history_pin, expected_request=request_pin))
    plan = ram.put(root/"monitor_plan.json", dict(schema=monitor.PLAN_SCHEMA, prepared=prepared, jobs=entries))
    source = root/"bound_mock_source.py"
    ram.text(source, "# stable mock dependency\n")
    monkeypatch.setattr(monitor, "source_paths", lambda _: [source])
    monkeypatch.setattr(monitor.time, "sleep", lambda _: None)
    monkeypatch.setattr(monitor, "retained_signals", lambda *_: dict(gpu_fresh=False))
    args = SimpleNamespace(plan=Path(plan["path"]), prepared=Path(prepared["path"]), base_repo=base,
        output=root/"controller", api_python=root/"api_python.exe", numerical_python=root/"numerical_python.exe",
        coordination_root=root/"global_coordination", poll_seconds=30, max_polls=3, max_seconds=600.,
        observe_timeout=240., collect_timeout=1800., local_timeout=600.)
    active, acquisitions, events, failures = set(), [], [], set()
    @contextmanager
    def lock(path):
        key = ram.key(path)
        if key in active:
            raise RuntimeError("Another process is using this deployment state")
        active.add(key)
        acquisitions.append(Path(path))
        try:
            yield
        finally:
            active.remove(key)
    api = SimpleNamespace(state_lock=lock, __file__=str(base/"tools/kaggle_parallel_vision.py"))
    monkeypatch.setitem(sys.modules, "tools.kaggle_parallel_vision", api)
    monkeypatch.setattr(tools, "kaggle_parallel_vision", api, raising=False)
    observations = {task: [("COMPLETE", True)] for task in locks}
    def execute(command, cwd, log, *, timeout):
        command = [str(value) for value in command]
        assert not any(value in command for value in ("submit", "--prepare", "prepare"))
        if "-c" in command:
            lock_pin, history_pin, expected_pin = (ram.pin(command[i]) for i in (4, 5, 6))
            body = ram.read(lock_pin["path"])
            task = body["task"]
            if (task, "admission") in failures:
                raise monitor.LocalStageError("Mock actual qualification failed")
            ram.put(command[8], dict(schema="intrinsic_monitor_local_admission_v1", task=task, prepared=prepared,
                bridge_lock=lock_pin, prior_history=history_pin, expected_request=expected_pin,
                selected_head_sha256=body["selected_head_sha256"], qualification_recomputed=True,
                actual_history_recomputed=True, native_request_sha256=monitor._digest(ram.read(expected_pin["path"])["native_request"]),
                remote_submissions=0, accepted=False))
            events.append((task, "admission"))
        elif "observe" in command:
            deployment = Path(command[-1])
            doc = ram.read(deployment)
            task = doc["task"]
            status, complete = observations[task].pop(0)
            inventory = ram.put(deployment.parent/"inventory.json", dict(ref=doc["job"]["kernel_slug"], version_number=1,
                session_status=status, status="backed_up", backup_complete=complete, listing_stale=False,
                available_files=10, downloaded_files=10 if complete else 0))
            ram.put(deployment.parent/"watch.json", dict(ref=doc["job"]["kernel_slug"], version=1, status=status,
                checked_at="2026-11-18T00:00:00Z", inventory=inventory["path"], backup_complete=complete,
                available_files=10, downloaded_files=10 if complete else 0))
            events.append((task, "observe"))
        elif "--collect" in command:
            assert command[2].endswith("intrinsic_filtered_wang_gpu.py")
            deployment = ram.pin(command[command.index("--collect")+1])
            inventory = ram.pin(command[command.index("--inventory")+1])
            assert "terminal_inventory" in inventory["path"]
            doc = ram.read(deployment["path"])
            task = doc["task"]
            output = Path(command[command.index("--output")+1])
            if (task, "collect") in failures:
                ram.put(output/"failure.json", dict(cause="Keep failed independent review"))
                raise monitor.LocalStageError("Mock intrinsic collector failed")
            cost = ram.put(output/"cost_ledger.json", dict(inventory=inventory,
                remote=dict(ref=doc["job"]["kernel_slug"], version=1), synthetic=False, fantasy=False,
                authoritative_job_wall_seconds=None))
            envelope = ram.read(doc["intrinsic_next_request"]["path"])
            ram.put(output/"verified_bank.json", dict(schema="filtered_wang_verified_intrinsic_bank_v1",
                status="independently_verified_native_bank", bridge_lock=envelope["bridge_lock"],
                selected_head_sha256=envelope["selected_head_sha256"], deployment=deployment, inventory=inventory,
                baseline_selected_replay_passed=True, raw_human_outcomes_used=False, cost_ledger=cost))
            events.append((task, "collect"))
        else:
            assert command[2].endswith("advance_intrinsic_filtered_wang.py") and command[3] == "ingest"
            assert "--history" in command and "--expected-request" in command and "--bridge-lock" in command
            history_pin = ram.pin(command[command.index("--history")+1])
            expected_pin = ram.pin(command[command.index("--expected-request")+1])
            lock_pin = ram.pin(command[command.index("--bridge-lock")+1])
            history = ram.read(history_pin["path"])
            task = history["task"]
            assert history["next_request"] == expected_pin
            output = Path(command[command.index("--output")+1])
            new_history = ram.put(output/"history.json", dict(history, next_request=None))
            ram.put(output/"advance.json", dict(schema="filtered_wang_intrinsic_local_advance_v1", task=task,
                bridge_lock=lock_pin, selected_head_sha256=history["selected_head_sha256"],
                parent_history=history_pin, native_bank=ram.pin(command[command.index("--bank")+1]),
                actual_history=new_history, next_request=None, remote_submissions=0, accepted=False,
                final_identity_locked=False, decision=dict(status="needs_independent_final_R10_review")))
            events.append((task, "ingest"))
        ram.text(log, "mock child log only")
        return "{}"
    monkeypatch.setattr(monitor, "execute", execute)
    return SimpleNamespace(ram=ram, args=args, entries=entries, prepared=prepared, source=source, events=events,
        active=active, acquisitions=acquisitions, observations=observations, failures=failures, execute=execute)


def test_two_unique_jobs_admission_backup_freeze_intrinsic_collect_ingest_without_submission(scenario):
    s = scenario
    result = monitor.run(s.args)
    assert result["status"] == "intrinsic_round_ingested" and result["submissions_performed"] == 0
    assert [event[1] for event in s.events] == ["admission", "observe", "collect", "ingest"]*2
    assert sum(path.name == "adaptive_observer_controller" for path in s.acquisitions) == 2
    assert sum(path.name.startswith("exact_job_") for path in s.acquisitions) == 2
    assert sum(path.name.startswith("single_thread_CPU_slot_") for path in s.acquisitions) == 6
    assert result["maximum_single_thread_numerical_workers"] == 2
    for row in result["tasks"].values():
        assert row["stage"] == "intrinsic_round_ingested" and row["next_request"] is None
        assert s.ram.read(row["terminal_inventory"]["path"])["session_status"] == "COMPLETE"
        assert row["actual_cost_ledger"]["path"] in result["bindings"]
    assert not s.active


def test_one_job_can_run_and_resume_does_not_repeat_observe_download_or_fit(scenario):
    s = scenario
    plan = s.ram.read(s.args.plan)
    plan["jobs"] = plan["jobs"][:1]
    s.ram.put(s.args.plan, plan)
    first = monitor.run(s.args)
    count = len(s.events)
    assert set(first["tasks"]) == {"3class"}
    assert monitor.run(s.args)["status"] == "intrinsic_round_ingested" and len(s.events) == count
    s.args.numerical_python = Path("C:/another_runtime/python.exe")
    with pytest.raises(ValueError, match="exact intrinsic plan/runtime"):
        monitor.run(s.args)


def test_terminal_failure_waits_for_backup_preserves_pending_cost_and_other_job_ingests(scenario):
    s = scenario
    s.observations["3class"] = [("ERROR", False), ("ERROR", True)]
    result = monitor.run(s.args)
    assert result["status"] == "action_required"
    row = result["tasks"]["3class"]
    assert row["stage"] == "terminal_failure_preserved_requires_cause_review"
    cost = s.ram.read(row["failure_cost_record"]["path"])
    assert cost["authoritative_cost_pending"] and cost["authoritative_job_wall_seconds"] is None
    assert cost["unchanged_retry_authorized"] is False
    assert result["tasks"]["4class"]["stage"] == "intrinsic_round_ingested"
    assert [name for task, name in s.events if task == "3class"] == ["admission", "observe", "observe"]


@pytest.mark.parametrize("status", ["ERROR", "CANCELLED", "COMPLETE"])
def test_empty_complete_terminal_listing_preserves_failure_but_cannot_supply_success_bank(scenario, monkeypatch, status):
    s = scenario
    s.observations["3class"] = [(status, True)]
    original_execute = s.execute
    def empty_failed_listing(command, cwd, log, *, timeout):
        result = original_execute(command, cwd, log, timeout=timeout)
        if "observe" in [str(value) for value in command]:
            deployment = Path(command[-1])
            if s.ram.read(deployment)["task"] == "3class":
                watch_path = deployment.parent/"watch.json"
                watch = s.ram.read(watch_path)
                inventory = s.ram.read(watch["inventory"])
                s.ram.put(watch["inventory"], dict(inventory, available_files=0, downloaded_files=0))
                s.ram.put(watch_path, dict(watch, available_files=0, downloaded_files=0))
        return result
    monkeypatch.setattr(monitor, "execute", empty_failed_listing)
    result = monitor.run(s.args)
    row = result["tasks"]["3class"]
    assert result["tasks"]["4class"]["stage"] == "intrinsic_round_ingested"
    assert not any(task == "3class" and name in ("collect", "ingest") for task, name in s.events)
    if status == "COMPLETE":
        assert row["stage"] == "local_stage_failure_preserved_requires_review"
        assert "terminal_inventory" not in row
    else:
        assert row["stage"] == "terminal_failure_preserved_requires_cause_review"
        inventory = s.ram.read(row["terminal_inventory"]["path"])
        assert inventory["available_files"] == inventory["downloaded_files"] == 0
        assert s.ram.read(row["terminal_watch"]["path"])["status"] == status
        cost = s.ram.read(row["failure_cost_record"]["path"])
        assert cost["authoritative_cost_pending"] and cost["native_device_seconds"] is None
        assert row["failure_cost_record"]["path"] in result["bindings"]


def test_admission_failure_happens_before_any_remote_observation_of_that_job(scenario):
    s = scenario
    s.failures.add(("3class", "admission"))
    result = monitor.run(s.args)
    assert result["tasks"]["3class"]["failed_stage"] == "actual_lock_history_admission"
    assert not any(task == "3class" for task, _ in s.events)
    assert result["tasks"]["4class"]["stage"] == "intrinsic_round_ingested"


def test_partial_collector_output_is_preserved_and_never_overwritten(scenario):
    s = scenario
    partial = s.args.output/"3class/intrinsic_native_review_01/failure.json"
    s.ram.put(partial, dict(cause="retained"))
    result = monitor.run(s.args)
    assert s.ram.read(partial)["cause"] == "retained"
    assert result["tasks"]["3class"]["failed_stage"] == "intrinsic_native_review"
    assert result["tasks"]["4class"]["stage"] == "intrinsic_round_ingested"


def test_uncheckpointed_success_marker_cannot_skip_independent_verification(scenario):
    s = scenario
    marker = s.args.output/"3class/admission_01/admission.json"
    s.ram.put(marker, dict(forged=True))
    result = monitor.run(s.args)
    assert result["tasks"]["3class"]["stage"] == "local_stage_failure_preserved_requires_review"
    assert "Uncheckpointed" in result["tasks"]["3class"]["error"]
    assert not any(task == "3class" for task, _ in s.events)


@pytest.mark.parametrize("change", ["head", "request", "history", "clock", "attestation", "wrapped_attestation", "notebook", "notebook_cells"])
def test_wrong_head_physical_request_clock_source_or_history_is_rejected_before_api(scenario, change):
    s = scenario
    entry = deepcopy(s.entries[0])
    plan = s.ram.read(s.args.plan)
    if change == "head":
        value = s.ram.read(entry["bridge_lock"]["path"])
        value["selected_head_sha256"] = "x"*64
        entry["bridge_lock"] = s.ram.put(Path(entry["bridge_lock"]["path"]), value)
    elif change in ("request", "history"):
        field = "expected_request" if change == "request" else "prior_history"
        value = s.ram.read(entry[field]["path"])
        value["target_sha256"] = "x"*64
        s.ram.put(entry[field]["path"], value)
    elif change == "clock":
        value = s.ram.read(entry["bridge_lock"]["path"])
        value["DT_slope"] = 2.
        entry["bridge_lock"] = s.ram.put(entry["bridge_lock"]["path"], value)
    elif change in ("attestation", "wrapped_attestation"):
        path = Path(entry["deployment"]["path"]).with_name("official_start_attestation.json")
        value = s.ram.read(path)
        if change == "attestation":
            value["source_fingerprint"] = "x"*64
        else:
            value = dict(proof=value)
        s.ram.put(path, value)
    else:
        doc = s.ram.read(entry["deployment"]["path"])
        notebook = s.ram.read(doc["notebook"]["path"])
        notebook["cells"][0]["source"] = ["different actual source"]
        receipt = s.ram.put(doc["notebook"]["path"], notebook)
        if change == "notebook_cells":
            doc["notebook"] = receipt
            doc["job"]["notebook_sha256"] = receipt["sha256"]
            entry["deployment"] = s.ram.put(entry["deployment"]["path"], doc)
    plan["jobs"][0] = entry
    s.ram.put(s.args.plan, plan)
    with pytest.raises(ValueError):
        monitor.run(s.args)
    assert s.events == []


def test_exact_global_remote_lock_prevents_duplicate_observer_from_another_output(scenario):
    s = scenario
    doc = s.ram.read(s.entries[0]["deployment"]["path"])
    identity = monitor._digest(dict(ref=doc["job"]["kernel_slug"], version=1))
    s.active.add(s.ram.key(s.args.coordination_root/("exact_job_"+identity)))
    with pytest.raises(RuntimeError, match="Another process"):
        monitor.run(s.args)
    assert s.events == []


def test_plan_cannot_change_between_verified_intake_and_source_binding(scenario, monkeypatch):
    s = scenario
    original_bindings = monitor.bindings
    def changed_plan(args, jobs):
        plan = s.ram.read(args.plan)
        s.ram.put(args.plan, dict(plan, changed_after_intake=True))
        return original_bindings(args, jobs)
    monkeypatch.setattr(monitor, "bindings", changed_plan)
    with pytest.raises(ValueError, match="between intake"):
        monitor.run(s.args)
    assert s.events == []


def test_global_two_slot_cpu_limit_waits_without_child_or_api_and_uses_second_free_slot(scenario):
    s = scenario
    slots = [s.ram.key(s.args.coordination_root/f"single_thread_CPU_slot_{i}") for i in (0, 1)]
    s.active.update(slots)
    s.args.max_polls = 1
    result = monitor.run(s.args)
    assert s.events == [] and result["status"] == "operational_watchdog_reached_not_scientific_stop"
    assert all(row["stage"] == "waiting_for_global_single_thread_CPU_slot" for row in result["tasks"].values())
    s.active.remove(slots[1])
    s.args.max_polls = 3
    resumed = monitor.run(s.args)
    assert resumed["status"] == "intrinsic_round_ingested"
    assert any(path.name == "single_thread_CPU_slot_1" for path in s.acquisitions)


def test_changed_bound_source_stops_before_another_poll_without_scientific_stop(scenario, monkeypatch):
    s = scenario
    s.observations = None
    # The closure still owns its original observation table; supply through the
    # first test object before replacing only the sleep hook.
    scenario.observations = {task: [("RUNNING", False)] for task in ("3class", "4class")}
    original_execute = s.execute
    def running(command, cwd, log, *, timeout):
        if "observe" in [str(value) for value in command]:
            deployment = Path(str(command[-1]))
            doc = s.ram.read(deployment)
            s.ram.put(deployment.parent/"watch.json", dict(ref=doc["job"]["kernel_slug"], version=1,
                status="RUNNING", checked_at="now", inventory="unused", backup_complete=False))
            s.events.append((doc["task"], "observe"))
        else:
            return original_execute(command, cwd, log, timeout=timeout)
    monkeypatch.setattr(monitor, "execute", running)
    monkeypatch.setattr(monitor.time, "sleep", lambda _: s.ram.text(s.source, "# changed bound source"))
    with pytest.raises(monitor.SourceChanged):
        monitor.run(s.args)
    assert sum(name == "observe" for _, name in s.events) == 2


def test_queued_and_running_watchdog_remain_unaccepted_without_frozen_inventory(scenario):
    s = scenario
    s.args.max_polls = 1
    s.observations.update({"3class": [("QUEUED", False)], "4class": [("RUNNING", False)]})
    result = monitor.run(s.args)
    assert result["status"] == "operational_watchdog_reached_not_scientific_stop" and not result["accepted"]
    assert all("terminal_inventory" not in row for row in result["tasks"].values())
    assert not any(name in ("collect", "ingest") for _, name in s.events)


def test_local_children_are_single_threaded_clamped_and_failure_logs_redacted(scenario, monkeypatch):
    s = scenario
    captured = {}
    actual_execute = monitor.__dict__["execute"]
    # Recover the implementation rather than the pipeline mock from its source.
    import importlib.util
    spec = importlib.util.spec_from_file_location("intrinsic_monitor_execute_test", Path(monitor.__file__))
    real = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(real)
    monkeypatch.setattr(real, "write_text", s.ram.text)
    def fake_run(command, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(returncode=1, stdout="partial output", stderr="Bearer SECRET https://signed.invalid?token=SECRET")
    monkeypatch.setattr(real.subprocess, "run", fake_run)
    with pytest.raises(real.LocalStageError):
        real.execute(["fake_python", "-B", "no_actual_execution.py"], s.args.base_repo, "C:/RAM_intrinsic_monitor/failure.log", timeout=7.)
    assert captured["env"]["PYTHONDONTWRITEBYTECODE"] == "1"
    assert all(captured["env"][name] == "1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"))
    log = s.ram.read_bytes("C:/RAM_intrinsic_monitor/failure.log").decode()
    assert "SECRET" not in log and "signed.invalid" not in log and "partial output" in log
    seen = []
    monkeypatch.setattr(monitor, "execute", lambda *args, **kwargs: seen.append(kwargs["timeout"]))
    start = monitor.time.monotonic()
    monitor.bounded_child(["fake"], s.args.base_repo, "none", timeout=600., deadline=start+2.)
    assert 0 < seen[0] <= 2.
    with pytest.raises(monitor.OperationalWatchdog):
        monitor.bounded_child(["fake"], s.args.base_repo, "none", timeout=600., deadline=start-1.)
