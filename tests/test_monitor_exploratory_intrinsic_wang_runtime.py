"""RAM-only distinction between operational snapshots and scientific pins."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import monitor_exploratory_intrinsic_wang_runtime as monitor
from test_monitor_intrinsic_filtered_wang import RAM


@pytest.fixture
def memory(monkeypatch):
    ram, root = RAM(), Path("C:/RAM_exploratory_storage")
    monkeypatch.setattr(monitor,"read_bytes",ram.read_bytes)
    monkeypatch.setattr(monitor,"sha",ram.sha)
    monkeypatch.setattr(monitor._runtime,"sha",ram.sha)
    monkeypatch.setattr(monitor._runtime,"declared_roots",lambda args:())
    def resolve(receipt, containing, roots):
        path = Path(receipt["path"]).resolve()
        if ram.sha(path) != receipt["sha256"]:
            raise ValueError("Pinned dependency changed: "+str(path))
        return (path,)
    monkeypatch.setattr(monitor._runtime,"resolve_pin",resolve)
    for path in (monitor.LEGACY_SOURCE, monitor.ROOT/"tools/monitor_intrinsic_filtered_wang_runtime.py", Path(monitor.__file__)):
        ram.text(path,"# RAM source contract")
    monkeypatch.setattr(monitor,"LEGACY_SHA256",ram.sha(monitor.LEGACY_SOURCE))
    monkeypatch.setattr(monitor,"RUNTIME_SHA256",ram.sha(monitor.ROOT/"tools/monitor_intrinsic_filtered_wang_runtime.py"))
    source = root/"numerical_source.py"
    ram.text(source,"# unchanged numerical source")
    monkeypatch.setattr(monitor,"source_paths",lambda base:[source])
    scientific = {name:ram.put(root/(name+".json"),dict(kind=name,actual_contract_fixture=True))
                  for name in ("target","raw_validation","raw_endpoints","cache","cost")}
    scientific["source"] = ram.pin(source)
    foreign = root/"OTHER_live"
    active_deployment = ram.put(foreign/"deployment.json",dict(schema="wang_accuracy_dt_private_deployment_v1",
        job=dict(kernel_slug="other_owner/other-live")))
    active_preparation = ram.put(foreign/"local_preparation.json",dict(retain_this_pin=scientific["cache"]))
    inventory_path = foreign/"artifact_inventory/other-live.json"
    inventory = ram.put(inventory_path,dict(status="RUNNING",downloaded_files=0))
    current = root/"CURRENT_K3"
    current_deployment = ram.put(current/"deployment.json",dict(scientific=scientific))
    prep = dict(schema=monitor.PREPARATION_SCHEMA, **scientific,
        storage=dict(active_jobs=[dict(deployment=active_deployment,preparation=active_preparation,
            inventories=[inventory], other_scientific_field=scientific["cost"])], reserve_bytes=512*1024*1024))
    prep_pin = ram.put(current/"local_preparation.json",prep)
    common = ram.put(root/"common.json",{})
    job = dict(working_reference=common,deployment=current_deployment,prior_history=common,expected_request=common,
        attestation=common,local_preparation=prep_pin,notebook=common,paired_plan=common)
    prepared = ram.put(root/"prepared.json",dict(scientific=scientific))
    plan = ram.put(root/"plan.json",dict(prepared=prepared,jobs=[job]))
    args = SimpleNamespace(plan=Path(plan["path"]),prepared=Path(prepared["path"]),base_repo=root/"approved",pin_roots=[])
    # The OTHER observer legitimately advances only its mutable inventory.
    ram.put(inventory_path,dict(status="RUNNING",downloaded_files=9))
    return SimpleNamespace(ram=ram,args=args,jobs=[job],prep=prep,prep_pin=prep_pin,
        scientific=scientific,inventory=inventory,active_deployment=active_deployment,source=source)


def test_updated_other_job_inventory_is_historical_but_whole_preparation_and_all_science_stay_bound(memory):
    s = memory
    bound = monitor.bindings(s.args,s.jobs)
    assert bound[s.prep_pin["path"]] == s.prep_pin["sha256"]
    assert s.inventory["path"] not in bound
    assert s.active_deployment["path"] in bound
    assert all(receipt["path"] in bound for receipt in s.scientific.values())
    provenance = monitor.bindings.last_resolution["operational_storage_snapshot_boundaries"]
    assert len(provenance) == 1 and provenance[0]["original_snapshot_pins"] == [s.inventory]
    assert provenance[0]["field"] == "storage.active_jobs[0].inventories"
    assert provenance[0]["immutable_preparation_bytes_still_bound"]
    s.ram.put(s.inventory["path"],dict(status="COMPLETE",downloaded_files=999))
    assert monitor.bindings(s.args,s.jobs) == bound


@pytest.mark.parametrize("name", ["target","raw_validation","raw_endpoints","source","cache","cost"])
def test_changed_scientific_dependency_remains_rejected(memory,name):
    s = memory
    receipt = s.scientific[name]
    s.ram.text(receipt["path"],"changed actual scientific payload")
    with pytest.raises(ValueError,match="Pinned dependency changed"):
        monitor.bindings(s.args,s.jobs)


def test_preparation_bytes_are_not_replaced_by_filtered_view_hash(memory):
    s = memory
    changed = deepcopy(s.prep)
    changed["storage"]["reserve_bytes"] = 0
    s.ram.put(s.prep_pin["path"],changed)
    with pytest.raises(ValueError,match="Pinned dependency changed"):
        monitor.bindings(s.args,s.jobs)


def test_snapshot_exception_is_not_applied_to_any_other_schema(memory):
    s = memory
    wrong = dict(s.prep,schema="intrinsic_filtered_wang_local_preparation_v1")
    data = s.ram.put("C:/RAM_exploratory_storage/wrong.json",wrong)
    with pytest.raises(ValueError,match="exploratory-preparation-only"):
        monitor._preparation_view(data["path"],s.ram.read_bytes(data["path"]),data,set())


def test_target_cannot_be_smuggled_into_operational_snapshot_inventory_list(memory):
    s = memory
    wrong = deepcopy(s.prep)
    wrong["storage"]["active_jobs"][0]["inventories"] = [s.scientific["target"]]
    receipt = s.ram.put("C:/RAM_exploratory_storage/wrong.json",wrong)
    with pytest.raises(ValueError,match="exact OTHER-job operational"):
        monitor._preparation_view(receipt["path"],s.ram.read_bytes(receipt["path"]),receipt,set())


def test_current_observed_job_inventory_cannot_be_excluded(memory):
    s = memory
    active = Path(s.active_deployment["path"]).resolve()
    with pytest.raises(ValueError,match="Current observed job inventories"):
        monitor._preparation_view(s.prep_pin["path"],s.ram.read_bytes(s.prep_pin["path"]),s.prep_pin,{active})


def test_changed_active_deployment_is_not_excused_as_mutable_inventory(memory):
    s = memory
    s.ram.put(s.active_deployment["path"],dict(changed_input=True))
    with pytest.raises(monitor.StorageSnapshotAdmissionError,match="Historical active deployment identity changed"):
        monitor.bindings(s.args,s.jobs)


def test_invalid_view_cannot_fall_back_to_opaque_file_and_drop_scientific_pins(memory):
    s = memory
    wrong = deepcopy(s.prep)
    wrong["storage"]["active_jobs"][0]["inventories"] = [s.scientific["target"]]
    s.jobs[0]["local_preparation"] = s.ram.put(s.prep_pin["path"],wrong)
    plan = s.ram.read(s.args.plan)
    plan["jobs"] = s.jobs
    s.ram.put(s.args.plan,plan)
    with pytest.raises(monitor.StorageSnapshotAdmissionError,match="exact OTHER-job operational"):
        monitor.bindings(s.args,s.jobs)


def test_same_inventory_if_pinned_as_scientific_elsewhere_is_still_strict(memory):
    s = memory
    replacement = deepcopy(s.prep)
    replacement["raw_validation"] = s.inventory
    s.jobs[0]["local_preparation"] = s.ram.put(s.prep_pin["path"],replacement)
    # Match the plan's immutable preparation receipt to this separate fixture.
    plan = s.ram.read(s.args.plan)
    plan["jobs"] = s.jobs
    s.ram.put(s.args.plan,plan)
    with pytest.raises(ValueError,match="Pinned dependency changed"):
        monitor.bindings(s.args,s.jobs)


def test_other_storage_receipt_fields_are_not_globally_skipped(memory):
    s = memory
    replacement = deepcopy(s.prep)
    replacement["storage"]["active_inventory_receipts"] = [s.inventory]
    s.jobs[0]["local_preparation"] = s.ram.put(s.prep_pin["path"],replacement)
    plan = s.ram.read(s.args.plan)
    plan["jobs"] = s.jobs
    s.ram.put(s.args.plan,plan)
    with pytest.raises(ValueError,match="Pinned dependency changed"):
        monitor.bindings(s.args,s.jobs)
