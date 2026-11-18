"""RAM orchestration only; real API/collection/fit/packet calls are replaced."""
from copy import deepcopy
import inspect
from pathlib import Path

import pytest

from tools import monitor_exploratory_intrinsic_wang as monitor
import test_monitor_intrinsic_filtered_wang as contracts

REAL_BINDINGS = monitor.bindings


@pytest.fixture
def scenario(monkeypatch):
    # Reuse the reviewed RAM transport fixture in a NEW test namespace. These
    # transformations concern fabricated test metadata, never actual artifacts.
    namespace = dict(vars(contracts), monitor=monitor)
    source = inspect.getsource(contracts.scenario)
    for before, after in sorted(monitor.TOKENS.items(), key=lambda item:-len(item[0])):
        source = source.replace(before, after)
    source = source.replace('ram = RAM()', 'ram = RAM()\n    flags = dict(mode=monitor.MODE, head_noninferiority_qualified=False, admitted_for_exploration_only=True)')
    source = source.replace('qualified_for_intrinsic_search=True, ', '')
    for schema in ("filtered_wang_exploratory_working_reference_v1", "filtered_wang_exploratory_native_requests_v1",
                   "filtered_wang_exploratory_next_native_request_v1", "filtered_wang_exploratory_intrinsic_actual_history_v1",
                   "exploratory_intrinsic_monitor_local_admission_v1", "filtered_wang_verified_exploratory_intrinsic_bank_v1",
                   "filtered_wang_exploratory_intrinsic_local_advance_v1"):
        source = source.replace('dict(schema="'+schema+'",', 'dict(schema="'+schema+'", **flags,')
    source = source.replace('prepared_run=None,', 'prepared_run=None, exploratory_registration=common,')
    source = source.replace('working_reference_sha256=lock_pin["sha256"],',
                            'working_reference_sha256=lock_pin["sha256"], exploratory_registration_sha256=common["sha256"],')
    exec(compile(source, __file__+"::fabricated_RAM_contract", "exec"), namespace)
    value = namespace["scenario"].__wrapped__(monkeypatch)
    plan = value.ram.read(value.args.plan)
    plan["jobs"] = plan["jobs"][:1]
    value.ram.put(value.args.plan, plan)
    value.entries = plan["jobs"]
    reference = value.ram.read(value.entries[0]["working_reference"]["path"])
    monkeypatch.setattr(monitor, "REGISTERED_SHA256", reference["exploratory_registration"]["sha256"])
    # Numerical/API actions and filesystem are RAM mocks. Pin resolver itself
    # is separately reviewed; use an all-absolute in-memory binding mock here.
    binding_namespace = dict(vars(monitor))
    source = inspect.getsource(monitor._sealed.bindings).replace('"bridge_lock"', '"working_reference"')
    exec(compile(source, __file__+"::RAM_bindings_mock", "exec"), binding_namespace)
    monkeypatch.setattr(monitor, "bindings", binding_namespace["bindings"])
    return value


def test_explicit_exploratory_pipeline_uses_only_new_collector_and_planner_and_never_submits(scenario):
    s = scenario
    result = monitor.run(s.args)
    assert result["schema"] == monitor.SCHEMA and result["status"] == "intrinsic_round_ingested"
    assert result["submissions_performed"] == 0 and not result["accepted"]
    assert s.events == [("3class",stage) for stage in ("admission","observe","collect","ingest")]
    row = result["tasks"]["3class"]
    assert row["next_request"] is None and row["actual_cost_ledger"]["path"] in result["bindings"]
    assert not s.active
    count = len(s.events)
    assert monitor.run(s.args)["status"] == "intrinsic_round_ingested" and len(s.events) == count


@pytest.mark.parametrize("field,value", [("mode","qualified_R3_selected_bridge"),("head_noninferiority_qualified",True),
    ("admitted_for_exploration_only",False),("qualified_for_intrinsic_search",True),
    ("bridge_stage_qualified",True),("accepted",True),("final_fit_accepted",True)])
def test_qualified_relabel_or_unregistered_mode_stops_before_any_api_or_fit(scenario, field, value):
    s = scenario
    flags = dict(mode=monitor.MODE, head_noninferiority_qualified=False, admitted_for_exploration_only=True)
    flags[field] = value
    with pytest.raises(ValueError, match="cannot promote"):
        monitor._exploratory(flags)
    reference_pin = s.entries[0]["working_reference"]
    body = s.ram.read(reference_pin["path"])
    s.ram.put(reference_pin["path"], dict(body, **{field:value}))
    with pytest.raises(ValueError):
        monitor.run(s.args)
    assert s.events == []


def test_admission_must_authenticate_failed_screen_and_actual_history_before_observer(scenario):
    s = scenario
    s.failures.add(("3class","admission"))
    result = monitor.run(s.args)
    assert result["status"] == "action_required" and s.events == []
    assert result["tasks"]["3class"]["failed_stage"] == "actual_lock_history_admission"


def test_pending_global_cpu_slots_and_exact_remote_lock_prevent_duplicate_work(scenario):
    s = scenario
    slots = [s.ram.key(s.args.coordination_root/f"single_thread_CPU_slot_{i}") for i in (0,1)]
    s.active.update(slots)
    s.args.max_polls = 1
    result = monitor.run(s.args)
    assert result["status"] == "operational_watchdog_reached_not_scientific_stop" and not s.events
    s.active.remove(slots[1])
    assert monitor.run(s.args)["status"] == "intrinsic_round_ingested"


def test_partial_collector_failure_and_actual_pending_cost_are_preserved(scenario):
    s = scenario
    s.failures.add(("3class","collect"))
    result = monitor.run(s.args)
    assert result["status"] == "action_required"
    row = result["tasks"]["3class"]
    assert row["stage"] == "local_stage_failure_preserved_requires_review"
    assert "terminal_inventory" in row and "terminal_watch" in row
    assert s.ram.exists(s.args.output/"3class/intrinsic_native_review_01/failure.json")
    before = len(s.events)
    monitor.run(s.args)
    assert len(s.events) == before


def test_source_mutation_stops_before_next_observation(scenario, monkeypatch):
    s = scenario
    s.observations["3class"] = [("RUNNING",False)]
    monkeypatch.setattr(monitor.time,"sleep",lambda _:s.ram.text(s.source,"# changed sealed source"))
    with pytest.raises(monitor.SourceChanged):
        monitor.run(s.args)
    assert s.events == [("3class","admission"),("3class","observe")]


def test_windows_runtime_resolver_is_reused_without_old_run_or_scientific_coercion(monkeypatch):
    captured = {}
    def source_paths(_):
        return [Path("C:/RAM/new_exploratory_source.py")]
    monkeypatch.setattr(monitor,"sha",lambda _:monitor.RUNTIME_SHA256)
    monkeypatch.setattr(monitor,"source_paths",source_paths)
    class Resolver:
        def __call__(self,args,jobs):
            captured.update(jobs=jobs,args=args)
            self.last_resolution = {"transport_only":True}
            return {"bound": "exact_sha"}
    def clone(code, namespace, name):
        assert code is monitor._runtime.bindings.__code__
        assert namespace["source_paths"] is source_paths
        captured["namespace"] = namespace
        return Resolver()
    monkeypatch.setattr(monitor,"FunctionType",clone)
    from types import SimpleNamespace
    args = SimpleNamespace()
    reference = dict(path="C:/RAM/working.json",sha256="a"*64)
    result = REAL_BINDINGS(args,[dict(working_reference=reference)])
    assert result == {"bound":"exact_sha"}
    assert captured["jobs"][0]["bridge_lock"] is reference
    assert args.pin_roots == monitor.CONFIGURED_PIN_ROOTS


def test_distinct_admission_script_and_source_dependencies_preserve_exploratory_mode():
    script = monitor.ADMISSION_SCRIPT
    assert "from tools import exploratory_intrinsic_wang" in script
    assert "from tools import exploratory_filtered_wang_native" in script
    assert "head_noninferiority_qualified=False" in script
    assert "qualified_R3_selected_bridge" not in script
    assert "working_reference_and_failed_screen_recomputed=True" in script
    assert monitor._sealed.sha(monitor._sealed.__file__) == monitor.SEALED_SHA256
    assert monitor._sealed.sha(monitor._runtime.__file__) == monitor.RUNTIME_SHA256
