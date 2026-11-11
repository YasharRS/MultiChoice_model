from threading import Event
import time

from tools import kaggle_live_sources as sources


def test_slow_cli_inventory_does_not_block_snapshot_or_spawn_duplicate_reads(monkeypatch):
    entered, release = Event(), Event()
    calls = []
    def inventory(account, profile):
        calls.append(account);entered.set()
        assert release.wait(3)
        return dict(status="available", checked_at="2026-11-11T12:00:00+00:00", kernels=[])
    monkeypatch.setattr(sources, "read_inventory", inventory)
    monkeypatch.setattr(sources, "read_quota", lambda *a: dict(status="available"))
    reader = sources.OfficialSources()
    try:
        result = reader.snapshot({"owner":"profile"}, [])
        assert result["inventory"] == {} and entered.wait(1)
        for _ in range(3):reader.snapshot({"owner":"profile"}, [])
        assert calls == ["owner"]
        release.set()
        deadline=time.monotonic()+2
        while time.monotonic()<deadline:
            result=reader.snapshot({"owner":"profile"}, [])
            if result["inventory"]:break
            time.sleep(.01)
        assert result["inventory"]["owner"]["status"] == "available"
        assert calls == ["owner"]
    finally:
        release.set();reader.close()


def test_current_manifest_versions_do_not_download_notebook_source_repeatedly(monkeypatch):
    monkeypatch.setattr(sources, "read_inventory", lambda *a: dict(status="available",kernels=[]))
    monkeypatch.setattr(sources, "read_quota", lambda *a: dict(status="available"))
    monkeypatch.setattr(sources, "read_status", lambda *a: dict(status="available",latest_status="RUNNING"))
    resolved=[]
    monkeypatch.setattr(sources, "resolve_version", lambda job: resolved.append(job) or {})
    reader=sources.OfficialSources();job=dict(account="owner",profile="profile",kernel_slug="owner/current")
    try:
        reader.values["status"][job["kernel_slug"]]=dict(status="available",latest_status="RUNNING")
        reader.snapshot({"owner":"profile"},[job])
        assert not resolved
        assert ("version",job["kernel_slug"]) not in reader.pending
    finally:reader.close()
