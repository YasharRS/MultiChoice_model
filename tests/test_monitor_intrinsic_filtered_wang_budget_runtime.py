"""RAM-only recursive typed-budget boundary; no observer/API/model actions."""
from copy import deepcopy
import inspect
from pathlib import Path

import pytest

from tools import monitor_intrinsic_filtered_wang_budget_runtime as monitor
import test_monitor_exploratory_intrinsic_wang_runtime as prior


@pytest.fixture
def memory(monkeypatch):
    namespace=dict(vars(prior),monitor=monitor)
    source=inspect.getsource(prior.memory).replace("working_reference=common","bridge_lock=common")
    exec(compile(source,__file__+"::RAM_contract","exec"),namespace)
    result=namespace["memory"].__wrapped__(monkeypatch)
    result.ram.text(monitor.BUDGET_SOURCE,"# reviewed typed budget helper RAM fixture")
    monkeypatch.setattr(monitor,"BUDGET_SHA256",result.ram.sha(monitor.BUDGET_SOURCE))
    return result


def _repin(s,preparation):
    s.jobs[0]["local_preparation"]=s.ram.put(s.prep_pin["path"],preparation)
    plan=s.ram.read(s.args.plan)
    plan["jobs"]=s.jobs
    s.ram.put(s.args.plan,plan)


def test_current_intrinsic_preparation_budget_snapshot_remains_historical(memory):
    s=memory
    result=monitor.bindings(s.args,s.jobs)
    assert result[s.prep_pin["path"]]==s.prep_pin["sha256"]
    assert s.inventory["path"] not in result
    assert all(receipt["path"] in result for receipt in s.scientific.values())
    assert monitor.bindings.last_resolution["operational_storage_snapshot_boundaries"][0]["original_snapshot_pins"]==[s.inventory]


def test_historical_K3_preparation_reached_recursively_gets_only_same_typed_boundary(memory):
    s=memory
    historical=deepcopy(s.prep)
    historical["schema"]="exploratory_filtered_wang_local_preparation_v1"
    path=Path(s.prep_pin["path"]).parents[1]/"HISTORICAL_K3/local_preparation.json"
    old_pin=s.ram.put(path,historical)
    current=deepcopy(s.prep)
    current["storage"]["active_jobs"][0]["preparation"]=old_pin
    current["storage"]["active_jobs"][0]["inventories"]=[]
    _repin(s,current)
    result=monitor.bindings(s.args,s.jobs)
    assert result[old_pin["path"]]==old_pin["sha256"]
    assert result[s.jobs[0]["local_preparation"]["path"]]==s.jobs[0]["local_preparation"]["sha256"]
    boundaries=monitor.bindings.last_resolution["operational_storage_snapshot_boundaries"]
    assert len(boundaries)==1 and boundaries[0]["preparation"]==old_pin
    assert boundaries[0]["original_snapshot_pins"]==[s.inventory]
    s.ram.put(s.inventory["path"],dict(status="COMPLETE",downloaded_files=999))
    assert monitor.bindings(s.args,s.jobs)==result


@pytest.mark.parametrize("name",["target","raw_validation","raw_endpoints","source","cache","cost"])
def test_all_scientific_pins_stay_strict(memory,name):
    s=memory
    s.ram.text(s.scientific[name]["path"],"changed numeric payload")
    with pytest.raises(ValueError,match="Pinned dependency changed"):
        monitor.bindings(s.args,s.jobs)


def test_original_preparation_bytes_cannot_be_replaced_by_walk_view(memory):
    s=memory
    value=deepcopy(s.prep)
    value["storage"]["reserve_bytes"]=0
    s.ram.put(s.prep_pin["path"],value)
    with pytest.raises(ValueError,match="Pinned dependency changed"):
        monitor.bindings(s.args,s.jobs)


def test_non_registered_schema_is_not_given_a_boundary(memory):
    s=memory
    wrong=dict(s.prep,schema="arbitrary_local_preparation_v1")
    _repin(s,wrong)
    with pytest.raises(ValueError,match="Pinned dependency changed"):
        monitor.bindings(s.args,s.jobs)


def test_invalid_inventory_view_cannot_be_swallowed_as_opaque_non_JSON(memory):
    s=memory
    value=deepcopy(s.prep)
    value["storage"]["active_jobs"][0]["inventories"]=[s.scientific["target"]]
    _repin(s,value)
    with pytest.raises(monitor.StorageSnapshotAdmissionError,match="exact OTHER-job"):
        monitor.bindings(s.args,s.jobs)


def test_same_inventory_if_a_scientific_pin_elsewhere_is_not_skipped(memory):
    s=memory
    value=deepcopy(s.prep)
    value["raw_validation"]=s.inventory
    _repin(s,value)
    with pytest.raises(ValueError,match="Pinned dependency changed"):
        monitor.bindings(s.args,s.jobs)


def test_current_job_inventory_and_changed_active_deployment_are_not_excused(memory):
    s=memory
    with pytest.raises(ValueError,match="Current observed job inventories"):
        monitor._preparation_view(s.prep_pin["path"],s.ram.read_bytes(s.prep_pin["path"]),s.prep_pin,{Path(s.active_deployment["path"]).resolve()})
    s.ram.put(s.active_deployment["path"],dict(changed=True))
    with pytest.raises(monitor.StorageSnapshotAdmissionError,match="Historical active deployment identity changed"):
        monitor.bindings(s.args,s.jobs)


def test_source_closure_includes_new_wrapper_and_unchanged_typed_helper():
    # Static sources only; no actual prepared artifacts are opened.
    paths=monitor.source_paths(monitor.ROOT.parent/"Multichoice_goal38_approved_c119e37")
    assert Path(monitor.__file__).resolve() in paths and monitor.BUDGET_SOURCE in paths and monitor.LEGACY_SOURCE in paths
    assert all(path.is_file() for path in paths)
