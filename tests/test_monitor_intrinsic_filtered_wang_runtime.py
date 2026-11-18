"""Small local pin-resolution regressions; no APIs, neural runs or fits."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import monitor_intrinsic_filtered_wang_runtime as runtime


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = data if isinstance(data, bytes) else json.dumps(data, sort_keys=True).encode()
    path.write_bytes(data)
    return dict(path=str(path), sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))


def relative(pin, path):
    return dict(pin, path=path)


def test_actual_historical_relative_path_uses_legacy_workspace(tmp_path):
    legacy = tmp_path/"legacy"
    repo = legacy/"checkout"
    repo.mkdir(parents=True)
    ref = put(legacy/"work/pooled_human_fit_20261101/current_full_fit_01/result.json", {})
    containing = legacy/"work/pooled_human_fit_20261101/plan.json"
    assert runtime.resolve_pin(relative(ref, "../work/pooled_human_fit_20261101/current_full_fit_01/result.json"),
        containing, (repo, legacy)) == (Path(ref["path"]),)


def test_absolute_pin_keeps_exact_content_and_path(tmp_path):
    ref = put(tmp_path/"absolute.json", {"fixed": True})
    assert runtime.resolve_pin(ref, tmp_path/"irrelevant/report.json", ()) == (Path(ref["path"]),)


def test_containing_directory_relative_pin_preserved(tmp_path):
    ref = put(tmp_path/"local/data.json", {"fixed": True})
    assert runtime.resolve_pin(relative(ref, "data.json"), tmp_path/"local/report.json", (tmp_path,)) == (Path(ref["path"]),)


def test_multiple_byte_identical_candidates_are_all_frozen(tmp_path):
    first = put(tmp_path/"a/data.json", {"same": True})
    second = put(tmp_path/"b/data.json", {"same": True})
    result = runtime.resolve_pin(relative(first, "data.json"), tmp_path/"unused/report.json", (tmp_path/"a", tmp_path/"b"))
    assert set(result) == {Path(first["path"]), Path(second["path"])}


def test_different_existing_candidates_rejected_even_when_one_matches(tmp_path):
    first = put(tmp_path/"a/data.json", b"first")
    put(tmp_path/"b/data.json", b"other")
    with pytest.raises(ValueError, match="Ambiguous different-content"):
        runtime.resolve_pin(relative({k:v for k,v in first.items() if k!="bytes"}, "data.json"),
            tmp_path/"unused/report.json", (tmp_path/"a", tmp_path/"b"))


def test_changed_only_candidate_rejected(tmp_path):
    ref = put(tmp_path/"data.json", {"fixed": True})
    changed = dict(ref, sha256="0"*64)
    with pytest.raises(ValueError, match="dependency changed"):
        runtime.resolve_pin(changed, tmp_path/"report.json", (tmp_path,))


def test_no_candidate_rejected(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        runtime.resolve_pin(dict(path="absent.json", sha256="a"*64), tmp_path/"report.json", (tmp_path,))


def test_escape_outside_all_declared_roots_is_rejected(tmp_path):
    outside = put(tmp_path/"outside.json", {})
    workspace = tmp_path/"workspace"
    workspace.mkdir()
    with pytest.raises(ValueError, match="escaped every declared"):
        runtime.resolve_pin(relative(outside, "../outside.json"), workspace/"report.json", (workspace,))


def test_relative_drive_or_stream_rejected(tmp_path):
    with pytest.raises(ValueError, match="Unsafe relative pin drive"):
        runtime.resolve_pin(dict(path="C:relative.json", sha256="a"*64), tmp_path/"report.json", (tmp_path,))


def test_declared_byte_count_is_checked(tmp_path):
    ref = put(tmp_path/"data.json", {})
    with pytest.raises(ValueError, match="byte count changed"):
        runtime.resolve_pin(dict(ref, bytes=ref["bytes"]+1), tmp_path/"report.json", (tmp_path,))


def test_binding_freezes_frontier_bytes_and_all_current_numerical_pins(tmp_path, monkeypatch):
    raw = put(tmp_path/"native_rows.json", {"actual": True})
    native = put(tmp_path/"bank.json", dict(endpoints=raw))
    old = put(tmp_path/"old_model.json", dict(schema="wang500_full_corpus_readout_release_v1",
        obsolete_observer=dict(path="missing_historical_observer.py", sha256="a"*64)))
    plan = put(tmp_path/"plan.json", dict(current_bank=native, historical_readout=old))
    prepared = put(tmp_path/"prepared.json", {})
    args = SimpleNamespace(plan=plan["path"], prepared=prepared["path"], base_repo=tmp_path)
    monkeypatch.setattr(runtime, "declared_roots", lambda _: (tmp_path,))
    monkeypatch.setattr(runtime, "source_paths", lambda _: [Path(runtime.__file__)])
    bound = runtime.bindings(args, [])
    for ref in (raw, native, old, plan, prepared):
        assert bound[str(Path(ref["path"]).resolve())] == ref["sha256"]
    assert len(runtime.bindings.last_resolution["non_numerical_ancestry_boundaries"]) == 1
    # A current endpoint is never silently treated as historical provenance.
    Path(raw["path"]).write_text("changed")
    with pytest.raises(ValueError):
        runtime.bindings(args, [])


def test_study_registration_expands_task_capsule_but_catalogs_old_build_source(tmp_path, monkeypatch):
    capsule = put(tmp_path/"capsule.bin", b"frozen actual input")
    registration = put(tmp_path/"registration.json", dict(schema="wang_accuracy_dt_study_preparation_v1",
        source=dict(path="old_changed_builder.py", sha256="0"*64), tasks={"4class":dict(capsule=capsule)}))
    plan = put(tmp_path/"plan.json", dict(registration=registration))
    prepared = put(tmp_path/"prepared.json", {})
    args = SimpleNamespace(plan=plan["path"], prepared=prepared["path"], base_repo=tmp_path)
    monkeypatch.setattr(runtime, "declared_roots", lambda _: (tmp_path,))
    monkeypatch.setattr(runtime, "source_paths", lambda _: [])
    bound = runtime.bindings(args, [])
    assert bound[str(Path(capsule["path"]).resolve())] == capsule["sha256"]
    boundary = runtime.bindings.last_resolution["non_numerical_ancestry_boundaries"][0]
    assert boundary["expanded_fields"] == ["tasks"] and "source" in boundary["provenance_only_fields"]


def test_sealed_observer_and_adapter_both_in_runtime_source_freeze():
    paths = runtime.source_paths(runtime.ROOT.parent/"Multichoice_goal38_approved_c119e37")
    assert runtime.LEGACY_SOURCE in paths and Path(runtime.__file__).resolve() in paths
    assert runtime.sha(runtime.LEGACY_SOURCE) == runtime.LEGACY_SOURCE_SHA256


def test_existing_runtime_source_change_guard_is_preserved(tmp_path):
    source = put(tmp_path/"bound_source.py", b"unchanged")
    state = dict(bindings={source["path"]:source["sha256"]})
    runtime.assert_bound(state)
    Path(source["path"]).write_bytes(b"changed")
    with pytest.raises(runtime.SourceChanged):
        runtime.assert_bound(state)


def test_run_uses_sealed_control_flow_with_only_new_binding_resolver(monkeypatch):
    token = object()
    args = object()
    monkeypatch.setattr(runtime._legacy, "bindings", None)
    monkeypatch.setattr(runtime._legacy, "run", lambda received: token if received is args else None)
    assert runtime.run(args) is token
    assert runtime._legacy.bindings is runtime.bindings
