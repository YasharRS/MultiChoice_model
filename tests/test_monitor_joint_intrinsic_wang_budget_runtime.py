"""RAM-only witness-boundary regressions; never run a controller or an API."""
from copy import deepcopy
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import monitor_joint_intrinsic_wang_budget_runtime as monitor
import test_monitor_intrinsic_filtered_wang_budget_runtime as prior


@pytest.fixture
def memory(monkeypatch):
    namespace = dict(vars(prior), monitor=monitor._budget)
    exec(compile(inspect.getsource(prior.memory), __file__+"::RAM_fixture", "exec"), namespace)
    state = namespace["memory"].__wrapped__(monkeypatch)
    state.jobs[0]["task"] = "4class"
    monkeypatch.setattr(monitor, "source_paths", lambda base: [state.source])
    monkeypatch.setattr(monitor, "sha", state.ram.sha)
    state.ram.text(Path(monitor.__file__).resolve(), "# new observer source RAM fixture")
    return state


def reconcile(state, *, schema=monitor.RECONCILIATION_SCHEMA, positive=None, witness=None):
    root = Path(state.args.plan).parent
    witness = witness or state.ram.put(root/"negative/deployment.json", {
        "expected_request": dict(path=str(root/"negative/missing_or_mutated.json"), sha256="a"*64)})
    value = dict(schema=schema, execution_scan=dict(files=[witness], roots=[str(root)], patterns=["deployment.json"]))
    if positive is not None:
        value["positive_scientific_ancestry"] = positive
    receipt = state.ram.put(root/"reconciliation.json", value)
    prepared = state.ram.read(state.args.prepared)
    prepared["registration_reconciliation"] = receipt
    prepared_pin = state.ram.put(state.args.prepared, prepared)
    plan = state.ram.read(state.args.plan)
    plan["prepared"] = prepared_pin
    state.ram.put(state.args.plan, plan)
    return receipt, witness


def test_negative_witness_bytes_bound_but_its_invalid_inner_pin_is_not_ancestry(memory):
    s = memory
    reconciliation, witness = reconcile(s)
    result = monitor.bindings(s.args, s.jobs)
    assert result[witness["path"]] == witness["sha256"]
    assert result[reconciliation["path"]] == reconciliation["sha256"]
    assert all(p["path"] in result for p in s.scientific.values())
    boundary = [b for b in monitor.bindings.last_resolution["non_numerical_ancestry_boundaries"]
                if b.get("field") == "execution_scan.files"]
    assert len(boundary) == 1 and boundary[0]["witness_bytes_frozen"]


def test_witness_raw_mutation_is_rejected(memory):
    s = memory
    _, witness = reconcile(s)
    s.ram.text(witness["path"], "changed witness bytes")
    with pytest.raises(ValueError, match="Pinned dependency changed"):
        monitor.bindings(s.args, s.jobs)


def test_same_witness_reached_as_positive_ancestry_still_recurses(memory):
    s = memory
    root = Path(s.args.plan).parent
    witness = s.ram.put(root/"negative/deployment.json", {
        "expected_request": dict(path=str(root/"negative/missing.json"), sha256="a"*64)})
    reconcile(s, positive=witness, witness=witness)
    with pytest.raises((ValueError, KeyError)):
        monitor.bindings(s.args, s.jobs)


def test_wrong_schema_does_not_receive_witness_opacity(memory):
    s = memory
    reconcile(s, schema="arbitrary_terminal_reconciliation_v1")
    with pytest.raises((ValueError, KeyError)):
        monitor.bindings(s.args, s.jobs)


@pytest.mark.parametrize("name", ["target", "raw_validation", "raw_endpoints", "source", "cache", "cost"])
def test_direct_numerical_ancestry_still_strict(memory, name):
    s = memory
    reconcile(s)
    s.ram.text(s.scientific[name]["path"], "changed actual scientific payload")
    with pytest.raises(ValueError, match="Pinned dependency changed"):
        monitor.bindings(s.args, s.jobs)


@pytest.mark.parametrize("bad", [None, {}, {"files": {}}, {"files": [dict(path="x", sha256="a"*64, extra="not a pin")] }])
def test_malformed_witness_boundary_rejects(memory, bad):
    s = memory
    receipt, _ = reconcile(s)
    value = s.ram.read(receipt["path"])
    value["execution_scan"] = bad
    replacement = s.ram.put(receipt["path"], value)
    prepared = s.ram.read(s.args.prepared)
    prepared["registration_reconciliation"] = replacement
    prepared_pin = s.ram.put(s.args.prepared, prepared)
    plan = s.ram.read(s.args.plan)
    plan["prepared"] = prepared_pin
    s.ram.put(s.args.plan, plan)
    with pytest.raises(ValueError, match="witness"):
        monitor.bindings(s.args, s.jobs)


def test_K3_transport_alias_preserves_mode_and_original_jobs(memory):
    s = memory
    s.jobs[0]["task"] = "3class"
    s.jobs[0]["working_reference"] = s.jobs[0].pop("bridge_lock")
    original = deepcopy(s.jobs)
    reconcile(s)
    result = monitor.bindings(s.args, s.jobs)
    assert s.jobs == original
    assert s.jobs[0]["working_reference"]["path"] in result


def test_source_transform_is_one_additive_boundary_and_rejects_changed_marker():
    source = inspect.getsource(monitor._runtime.bindings)
    changed = monitor.runtime_bindings_source(source)
    assert changed.replace(monitor.BOUNDARY, "", 1) == source
    assert changed.count(monitor.BOUNDARY) == 1
    with pytest.raises(ValueError, match="boundary changed"):
        monitor.runtime_bindings_source(source.replace("        def walk(item):\n", "        def changed(item):\n"))


def test_resolver_function_and_reviewed_sources_not_mutated(memory):
    s = memory
    original = monitor._runtime.bindings
    reconcile(s)
    monitor.bindings(s.args, s.jobs)
    assert monitor._runtime.bindings is original
    monitor.verify_sources()


def test_source_closure_contains_both_sealed_pipelines_and_new_adapter():
    paths = monitor.source_paths(monitor.ROOT.parent/"Multichoice_goal38_approved_c119e37")
    assert Path(monitor.__file__).resolve() in paths
    assert all((monitor.ROOT/"tools"/name) in paths for name in monitor.FROZEN)
    assert all(p.is_file() for p in paths)


@pytest.mark.parametrize("fails", [False, True])
def test_main_restores_selected_pipeline_argv_and_roots_on_success_or_failure(monkeypatch, fails):
    original = object()
    pipeline = SimpleNamespace(bindings=original)
    argv = ["new_runtime.py", "--family", "K3", "--pin-root", "C:/RAM", "--plan", "plan.json"]
    roots = (Path("C:/previous"),)
    monkeypatch.setattr(monitor, "_pipeline", lambda family: pipeline)
    monkeypatch.setattr(monitor.sys, "argv", argv)
    monkeypatch.setattr(monitor, "CONFIGURED_PIN_ROOTS", roots)
    def invoke():
        assert pipeline.bindings is monitor.bindings
        assert monitor.sys.argv == ["new_runtime.py", "--plan", "plan.json"]
        assert monitor.CONFIGURED_PIN_ROOTS == (Path("C:/RAM"),)
        if fails:
            raise ValueError("mock pipeline failure")
    pipeline.main = invoke
    if fails:
        with pytest.raises(ValueError, match="mock pipeline failure"):
            monitor.main()
    else:
        monitor.main()
    assert pipeline.bindings is original and monitor.sys.argv is argv
    assert monitor.CONFIGURED_PIN_ROOTS is roots
