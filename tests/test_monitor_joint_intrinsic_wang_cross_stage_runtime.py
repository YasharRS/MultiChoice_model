"""RAM-only cross-stage storage guard; no observation, API or numerical work."""
from copy import deepcopy
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import monitor_joint_intrinsic_wang_cross_stage_runtime as monitor
import test_monitor_joint_intrinsic_wang_budget_runtime as prior


def deployed(ref):
    owner, slug = ref.split("/")
    return dict(schema="wang_accuracy_dt_private_deployment_v1", status="exact_private_v1",
        job=dict(account=owner, job=slug, kernel_slug=ref, expected_version_number=1),
        submission=dict(ref=ref, version_number=1), request_content_sha256="f"*64)


@pytest.fixture
def memory(monkeypatch):
    namespace = dict(vars(prior), monitor=monitor.base)
    exec(compile(inspect.getsource(prior.memory), __file__+"::RAM_fixture", "exec"), namespace)
    s = namespace["memory"].__wrapped__(monkeypatch)
    monkeypatch.setattr(monitor, "read_bytes", s.ram.read_bytes)
    monkeypatch.setattr(monitor, "sha", s.ram.sha)
    monkeypatch.setattr(monitor, "source_paths", lambda base: [s.source])
    s.ram.text(Path(monitor.__file__).resolve(), "# new runtime source RAM fixture")
    root = Path(s.args.plan).parent
    other = deployed("other_owner/other-live")
    s.active_deployment = s.ram.put(s.active_deployment["path"], other)
    s.ram.put(s.inventory["path"], dict(schema="vision_artifact_inventory_v1", account="other_owner",
        ref="other_owner/other-live", version_number=1, session_status="COMPLETE"))
    owner = deployed("new_owner/adaptive-parent")
    parent = root/"ADAPTIVE_PARENT"
    s.owner_pin = s.ram.put(parent/"deployment.json", owner)
    s.adaptive = dict(schema=monitor.ADAPTIVE_SCHEMA, source=s.scientific["source"], target=s.scientific["target"],
        cost=s.scientific["cost"], execution_binding=dict(schema="adaptive_filtered_wang_execution_binding_v1",
        ref=owner["job"]["kernel_slug"], version_number=1, native_request_sha256="f"*64),
        storage=dict(active_inventory_receipts=[s.inventory], reserve_bytes=512*2**20))
    s.adaptive_pin = s.ram.put(parent/"local_preparation.json", s.adaptive)
    s.prep["historical_adaptive_preparation"] = s.adaptive_pin
    s.prep["storage"]["active_jobs"][0]["deployment"] = s.active_deployment
    repin(s)
    return s


def repin(s):
    s.jobs[0]["local_preparation"] = s.ram.put(s.prep_pin["path"], s.prep)
    plan = s.ram.read(s.args.plan)
    plan["jobs"] = s.jobs
    s.ram.put(s.args.plan, plan)


def adaptive_repin(s):
    s.adaptive_pin = s.ram.put(s.adaptive_pin["path"], s.adaptive)
    s.prep["historical_adaptive_preparation"] = s.adaptive_pin
    repin(s)


def test_only_old_OTHER_operational_snapshot_is_not_reparsed(memory):
    s = memory
    result = monitor.bindings(s.args, s.jobs)
    assert result[s.adaptive_pin["path"]] == s.adaptive_pin["sha256"]
    assert s.inventory["path"] not in result
    assert result[s.active_deployment["path"]] == s.active_deployment["sha256"]
    assert result[s.owner_pin["path"]] == s.owner_pin["sha256"]
    assert all(x["path"] in result for x in s.scientific.values())
    boundaries = monitor.bindings.last_resolution["operational_storage_snapshot_boundaries"]
    assert any(x.get("field") == "storage.active_inventory_receipts" for x in boundaries)


@pytest.mark.parametrize("name", ["target", "raw_validation", "raw_endpoints", "source", "cache", "cost"])
def test_actual_scientific_dependencies_remain_strict(memory, name):
    s = memory
    s.ram.text(s.scientific[name]["path"], "changed actual scientific bytes")
    with pytest.raises(ValueError, match="Pinned dependency changed"):
        monitor.bindings(s.args, s.jobs)


def test_same_receipt_as_positive_scientific_pin_elsewhere_still_rejects(memory):
    s = memory
    s.adaptive["raw_validation"] = s.inventory
    adaptive_repin(s)
    with pytest.raises(ValueError, match="Pinned dependency changed"):
        monitor.bindings(s.args, s.jobs)


def test_own_current_inventory_cannot_get_snapshot_boundary(memory):
    s = memory
    with pytest.raises(ValueError, match="Current observed"):
        monitor._adaptive_preparation_view(s.adaptive_pin["path"], s.ram.read_bytes(s.adaptive_pin["path"]),
            s.adaptive_pin, {Path(s.active_deployment["path"]).resolve()})
    with pytest.raises(ValueError, match="Current observed"):
        monitor._adaptive_preparation_view(s.adaptive_pin["path"], s.ram.read_bytes(s.adaptive_pin["path"]),
            s.adaptive_pin, {Path(s.owner_pin["path"]).resolve()})


@pytest.mark.parametrize("change", ["wrong_schema", "wrong_shape", "science_pin", "wrong_ref", "wrong_version", "wrong_owner", "changed_binding"])
def test_boundary_is_exact_and_fail_closed(memory, change):
    s = memory
    if change == "wrong_schema": s.adaptive["schema"] = "arbitrary_local_preparation_v1"
    if change == "wrong_shape": s.adaptive["storage"]["active_inventory_receipts"] = {}
    if change == "science_pin": s.adaptive["storage"]["active_inventory_receipts"] = [s.scientific["target"]]
    if change in ("wrong_ref", "wrong_version", "wrong_owner"):
        inv = s.ram.read(s.inventory["path"])
        inv[{"wrong_ref":"ref", "wrong_version":"version_number", "wrong_owner":"account"}[change]] = 2 if change=="wrong_version" else "foreign"
        s.ram.put(s.inventory["path"], inv)
    if change == "changed_binding": s.adaptive["execution_binding"]["native_request_sha256"] = "0"*64
    adaptive_repin(s)
    with pytest.raises((ValueError, monitor.base._budget.StorageSnapshotAdmissionError)):
        monitor.bindings(s.args, s.jobs)


def test_whole_original_adaptive_preparation_bytes_cannot_change(memory):
    s = memory
    s.ram.text(s.adaptive_pin["path"], "replacement administrative body")
    with pytest.raises(ValueError, match="Pinned dependency changed"):
        monitor.bindings(s.args, s.jobs)


def test_transform_is_exactly_one_additive_boundary_and_old_functions_unchanged(memory):
    s = memory
    original = monitor.base._budget.bindings
    source = inspect.getsource(original)
    assert monitor.budget_bindings_source(source).replace(monitor.INSERTION, "", 1) == source
    monitor.bindings(s.args, s.jobs)
    assert monitor.base._budget.bindings is original
    with pytest.raises(ValueError, match="parse boundary changed"):
        monitor.budget_bindings_source("no registered marker")


@pytest.mark.parametrize("fails", [False, True])
def test_main_restores_functions_argv_and_roots(monkeypatch, fails):
    previous = object()
    pipeline = SimpleNamespace(bindings=previous)
    argv = ["new.py", "--family", "K3", "--plan", "exact.json"]
    roots = (Path("C:/old"),)
    monkeypatch.setattr(monitor.base, "_pipeline", lambda family: pipeline)
    monkeypatch.setattr(monitor.sys, "argv", argv)
    monkeypatch.setattr(monitor, "CONFIGURED_PIN_ROOTS", roots)
    def invoke():
        assert pipeline.bindings is monitor.bindings
        if fails: raise ValueError("mock main")
    pipeline.main = invoke
    if fails:
        with pytest.raises(ValueError, match="mock main"): monitor.main()
    else: monitor.main()
    assert pipeline.bindings is previous and monitor.sys.argv is argv and monitor.CONFIGURED_PIN_ROOTS is roots
