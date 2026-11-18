"""RAM-only observer snapshot recovery; no API, fit or monitor invocation."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from tools import monitor_joint_intrinsic_wang_throttled_snapshot_runtime as monitor


@pytest.fixture
def ram(monkeypatch):
    root = Path("snapshot_ram").resolve()
    deployment = root/"deployment.json"
    inventory = root/"artifact_inventory"/"job.json"
    manifest = root/"artifact_backups"/"job"/"v1"/"live-log.json"
    text = manifest.with_name("live-kernel.log")
    events = [dict(data="first", stream_name="stdout"), dict(data="second", stream_name="stderr")]
    old = ("first"+os.linesep).encode()
    doc = dict(status="exact_private_v1", task="4class", job=dict(kernel_slug="owner/job",job="job",account="owner"),
               submission=dict(ref="owner/job",version_number=1))
    error = dict(type="ReadTimeout",http=None,message="read timeout")
    entry = dict(source="kaggle_exact_version_log_stream",status="captured",manifest_path=str(manifest),
        local_path=str(text),events=1,bytes=len(old),sha256=hashlib.sha256(old).hexdigest(),max_events=10000)
    inv = dict(schema="vision_artifact_inventory_v1",ref="owner/job",account="owner",version_number=1,
        status="read_error",backup_complete=False,listing_stale=True,session_status="RUNNING",error=error,live_log_backup=entry)
    logs = dict(schema="vision_live_log_backup_v1",source="kaggle_exact_version_log_stream",ref="owner/job",
        version_number=1,status="captured",max_events=10000,events=events)
    watch = dict(ref="owner/job",version=1,status="RUNNING",backup_complete=False,inventory_status="read_error",
        inventory=str(inventory),backup_error=error)
    files = {}
    def sync():
        for path,value in [(deployment,doc),(inventory,inv),(manifest,logs)]:
            files[str(path)] = json.dumps(value).encode()
        files[str(text)] = (os.linesep.join(("[stderr] " if e["stream_name"]=="stderr" else "")+e["data"] for e in events)+os.linesep).encode()
    def read(path):
        return files[str(Path(path).resolve())]
    def failure(*args):
        raise ValueError(monitor.IDENTITY_ERROR)
    monkeypatch.setattr(monitor,"read_bytes",read)
    monkeypatch.setattr(monitor,"sha",lambda p:hashlib.sha256(read(p)).hexdigest())
    monkeypatch.setattr(monitor,"_ORIGINAL_RETAINED_SIGNALS",failure)
    sync()
    return SimpleNamespace(**locals())


def test_append_only_transient_snapshot_has_no_telemetry_or_credit(ram):
    result = monitor.retained_signals(ram.watch,ram.deployment)
    assert result["gpu_fresh"] is False and result["gpu_telemetry"] is None and result["native_progress"] is None
    assert result["telemetry_unavailable"]["old_log_prefix_verified"] is True
    assert result["telemetry_unavailable"]["no_data_or_technical_eligibility_or_cost_credit"] is True


@pytest.mark.parametrize("case",["foreign_watch","foreign_inventory","foreign_manifest","wrong_version","terminal",
    "complete_backup","successful_inventory","unstale","auth_error","unknown_error","wrong_prefix","truncated",
    "changed_text","escaped_manifest","other_inventory"])
def test_downgrade_rejects_every_other_identity_or_failure(ram,case):
    if case=="foreign_watch": ram.watch["ref"]="other/job"
    elif case=="foreign_inventory": ram.inv["ref"]="other/job"
    elif case=="foreign_manifest": ram.logs["ref"]="other/job"
    elif case=="wrong_version": ram.logs["version_number"]=2
    elif case=="terminal": ram.watch["status"]="COMPLETE"
    elif case=="complete_backup": ram.watch["backup_complete"]=True
    elif case=="successful_inventory": ram.inv["status"]="awaiting_publication"
    elif case=="unstale": ram.inv["listing_stale"]=False
    elif case=="auth_error": ram.error.update(type="HTTPError",http=403)
    elif case=="unknown_error": ram.error.update(type="RuntimeError")
    elif case=="wrong_prefix": ram.events[0]["data"]="mutated"
    elif case=="truncated": ram.events.pop()
    elif case=="escaped_manifest": ram.entry["manifest_path"]=str(ram.root.parent/"live-log.json")
    elif case=="other_inventory": ram.watch["inventory"]=str(ram.root/"other.json")
    ram.sync()
    if case=="changed_text": ram.files[str(ram.text)]=b"bad"
    with pytest.raises((ValueError,KeyError)):
        monitor.retained_signals(ram.watch,ram.deployment)


def test_successful_original_signals_are_unchanged(ram,monkeypatch):
    sentinel={"gpu_fresh":True,"native_progress":{"phase":"actual"}}
    monkeypatch.setattr(monitor,"_ORIGINAL_RETAINED_SIGNALS",lambda *args:sentinel)
    assert monitor.retained_signals(ram.watch,ram.deployment) is sentinel


def test_other_original_error_is_never_swallowed(ram,monkeypatch):
    def fail(*args): raise ValueError("foreign telemetry inventory")
    monkeypatch.setattr(monitor,"_ORIGINAL_RETAINED_SIGNALS",fail)
    with pytest.raises(ValueError,match="foreign telemetry inventory"):
        monitor.retained_signals(ram.watch,ram.deployment)


@pytest.mark.parametrize("raises",[False,True])
def test_main_restores_all_runtime_hooks(monkeypatch,raises):
    old_bind,old_signals=object(),object()
    pipeline=SimpleNamespace(bindings=old_bind,retained_signals=old_signals)
    def main():
        assert pipeline.retained_signals is monitor.retained_signals
        assert pipeline.bindings is monitor.bindings
        if raises: raise RuntimeError("test return")
        return 7
    pipeline.main=main
    monkeypatch.setattr(monitor.base.base,"_pipeline",lambda family:pipeline)
    monkeypatch.setattr(sys,"argv",["wrapper","--family","W0","--plan","unchanged"])
    argv=sys.argv
    if raises:
        with pytest.raises(RuntimeError,match="test return"):monitor.main()
    else: assert monitor.main()==7
    assert pipeline.bindings is old_bind and pipeline.retained_signals is old_signals and sys.argv is argv


def test_source_pin_and_new_source_closure():
    monitor.verify_source()
    source=Path(monitor.__file__).resolve()
    paths=monitor.source_paths(monitor.ROOT)
    assert source in paths and monitor.BASE_SOURCE in paths


def test_tampered_base_runtime_rejected(monkeypatch):
    monkeypatch.setattr(monitor,"BASE_SHA256","0"*64)
    with pytest.raises(ValueError,match="Reviewed cross-stage"):
        monitor.verify_source()


def test_proven_http429_snapshot_preserves_no_credit(ram):
    ram.error.update(type="HTTPError",http=429,retry_after_seconds=55)
    ram.sync()
    result=monitor.retained_signals(ram.watch,ram.deployment)
    assert result["gpu_fresh"] is False
    assert result["telemetry_unavailable"]["no_data_or_technical_eligibility_or_cost_credit"] is True


@pytest.mark.parametrize("retry",[None,-1,3601,2.5,True])
def test_http429_requires_a_bounded_server_cooldown(ram,retry):
    ram.error.update(type="HTTPError",http=429,retry_after_seconds=retry)
    ram.sync()
    with pytest.raises(ValueError):monitor.retained_signals(ram.watch,ram.deployment)
