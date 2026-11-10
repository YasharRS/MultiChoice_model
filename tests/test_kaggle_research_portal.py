"""Offline regression checks for the local read-only research portal."""

from datetime import datetime, timedelta, timezone
from email.message import Message
from io import BytesIO
import json
import threading
from types import SimpleNamespace

import pytest

from tools import kaggle_research_portal as portal


NOW = datetime(2026, 11, 11, 0, 0, tzinfo=timezone.utc)
COMPUTE_ACCOUNTS = {
    "yasharrs", "yasharrshahir", "yshahir", "aahm18766", "ibrainbytes", "barekati77",
}
SECRET = "KGAT_portal_test_credential_should_never_leave_the_server"


def snapshot_input(status="RUNNING", *, version=1, measured_at=NOW):
    """Representative internal rows contain data the browser must never receive."""
    ref = "yasharrs/wang-portal-test"
    row = dict(
        account="yasharrs", job="wang-portal-test", version=version,
        status=status, url="https://www.kaggle.com/code/" + ref,
        role="Three-choice input repair", stage_line="Measured native batches",
        job_spec=dict(kernel_slug=ref, account="yasharrs", tasks=["3class"],
                      bundle_path="C:/private/source_bundle.zip", credential=SECRET),
        gpu=dict(ref=ref, version_number=version, measured_at=measured_at.isoformat(),
                 gpus=[dict(index=0, name="Tesla T4", utilization_percent=86.,
                            memory_used_bytes=512 * 1024**2,
                            memory_total_bytes=16 * 1024**3)]),
        progress=dict(batches_done=3, batches_total=10),
        gpu_fresh=True,
        all_lines=["Bearer " + SECRET], deployment={"token": SECRET},
        source_path="C:/private/subjects.csv",
    )
    return dict(round_id="portal-offline-test", updated_at=NOW, rows=[row], local=[],
                goal36=True, context={"private_source": SECRET})


def project(value, *, quotas=None, cli=None):
    return portal.public_snapshot(value, quotas or {}, cli or {}, NOW)


def all_keys(value):
    if isinstance(value, dict):
        return set(value).union(*(all_keys(child) for child in value.values()))
    if isinstance(value, list):
        return set().union(*(all_keys(child) for child in value))
    return set()


def test_projection_keeps_all_compute_accounts_and_serializes_only_public_fields():
    value = snapshot_input()
    quotas = {"yasharrs": dict(remaining_hours=12.5, checked_at=NOW.isoformat(),
                                status="available", token=SECRET)}
    result = project(value, quotas=quotas)
    assert {account["account"] for account in result["accounts"]} == COMPUTE_ACCOUNTS
    encoded = json.dumps(result)
    assert SECRET not in encoded
    assert "C:/private" not in encoded
    assert not {"job_spec", "deployment", "credential", "token", "all_lines", "source_path"} & all_keys(result)


def test_untrusted_reference_or_external_link_is_never_exported_as_a_notebook_link():
    value = snapshot_input()
    row = value["rows"][0]
    row["job_spec"]["kernel_slug"] = "yasharrs/unsafe<script>alert(1)</script>"
    row["url"] = "https://example.invalid/code/run?token=" + SECRET
    row["gpu"]["ref"] = row["job_spec"]["kernel_slug"]
    encoded = json.dumps(project(value))
    assert "example.invalid" not in encoded
    assert "<script>" not in encoded
    assert SECRET not in encoded


def only_job(result):
    return next(row for account in result["accounts"] for row in account["jobs"])


@pytest.mark.parametrize("status", ["COMPLETE", "ERROR", "QUEUED"])
def test_ended_or_queued_job_cannot_claim_live_gpu_even_with_recent_sample(status):
    value = snapshot_input(status)
    job = only_job(project(value))
    assert job["gpu"]["fresh"] is False


@pytest.mark.parametrize("measurement", [NOW - timedelta(seconds=91), NOW + timedelta(seconds=1)])
def test_stale_or_future_gpu_sample_is_not_live(measurement):
    assert only_job(project(snapshot_input(measured_at=measurement)))["gpu"]["fresh"] is False


@pytest.mark.parametrize("identity", [
    {"ref": "yasharrs/another-notebook", "version_number": 1},
    {"ref": "yasharrs/wang-portal-test", "version_number": 2},
    {"ref": "yasharrs/wang-portal-test", "version_number": "1"},
])
def test_explicit_gpu_identity_mismatch_overrides_parser_freshness(identity):
    value = snapshot_input()
    gpu = value["rows"][0]["gpu"]
    gpu.pop("ref")
    gpu.pop("version_number")
    gpu.update(identity)
    assert only_job(project(value))["gpu"]["fresh"] is False


def test_parser_authenticated_gpu_still_requires_its_fresh_flag():
    value = snapshot_input()
    gpu = value["rows"][0]["gpu"]
    gpu.pop("ref")
    gpu.pop("version_number")
    assert only_job(project(value))["gpu"]["fresh"] is True
    value["rows"][0]["gpu_fresh"] = False
    assert only_job(project(value))["gpu"]["fresh"] is False


def test_latest_cli_status_does_not_replace_exact_version_api_status():
    value = snapshot_input("COMPLETE")
    cli = {"yasharrs/wang-portal-test": dict(latest_status="RUNNING", status="available",
                                             checked_at=NOW.isoformat())}
    job = only_job(project(value, cli=cli))
    assert job["status"] == "COMPLETE"
    assert job["cli"]["status"] == "RUNNING" and job["cli"]["scope"] == "latest"
    assert job["gpu"]["fresh"] is False


def test_prepared_notebooks_do_not_trigger_cli_status_reads(tmp_path, monkeypatch):
    from tools import kaggle_portal_cli as cli

    value = snapshot_input("PREPARED_NOT_SUBMITTED", version=None)
    monkeypatch.setattr(portal.watch_research, "snapshot", lambda *args, **kwargs: value)
    monkeypatch.setattr(portal.watch_research, "dashboard_context", lambda result, root: result)
    monkeypatch.setattr(portal, "utcnow", lambda: NOW)
    calls = []
    monkeypatch.setattr(cli, "read_status", lambda job: calls.append(job) or {})
    monkeypatch.setattr(cli, "read_quota", lambda *args: dict(
        status="available", checked_at=NOW.isoformat(), remaining_hours=15.))
    reader = portal.SnapshotReader(tmp_path, "test-round", tmp_path / "public_status.json")
    result = reader()
    assert calls == []
    job = only_job(result)
    assert job["status"] == "PREPARED_NOT_SUBMITTED"
    assert job["version"] is None and job["url"] is None and job["cli"] is None
    assert job["gpu"]["fresh"] is False


def test_manual_refresh_requests_coalesce_and_obey_cooldown(monkeypatch):
    seconds = [100.]
    monkeypatch.setattr(portal.time, "monotonic", lambda: seconds[0])
    calls = []
    state = portal.PortalState(lambda: calls.append(1) or {"accounts": []}, interval=30)
    assert state.request_refresh() is True
    assert state.request_refresh() is False
    assert calls == []
    assert state.refresh_once() is True
    assert calls == [1]
    seconds[0] = 109.9
    assert state.request_refresh() is False
    seconds[0] = 110.
    assert state.request_refresh() is True


def test_inflight_refresh_cannot_be_duplicated():
    entered, release = threading.Event(), threading.Event()
    calls = []

    def refresh():
        calls.append(1)
        entered.set()
        assert release.wait(3)
        return {"accounts": [], "updated_at": NOW.isoformat()}

    state = portal.PortalState(refresh)
    worker = threading.Thread(target=state.refresh_once)
    worker.start()
    try:
        assert entered.wait(3)
        assert state.snapshot()["refreshing"] is True
        assert state.request_refresh() is False
        assert state.refresh_once() is False
        assert calls == [1]
    finally:
        release.set()
        worker.join(3)
    assert not worker.is_alive()
    assert state.snapshot()["refreshing"] is False


def test_failed_refresh_keeps_previous_status_and_sanitizes_error():
    calls = []
    good = project(snapshot_input("COMPLETE"))

    def refresh():
        calls.append(1)
        if len(calls) == 1:
            return good
        raise RuntimeError("Bearer " + SECRET + " https://example.invalid/signed")

    state = portal.PortalState(refresh)
    state.refresh_once()
    state.refresh_once()
    saved = state.snapshot()
    assert saved["accounts"] == good["accounts"]
    assert saved["updated_at"] == good["updated_at"]
    assert saved["error"]
    assert SECRET not in saved["error"] and "example.invalid" not in saved["error"]
    saved["accounts"].clear()
    assert state.snapshot()["accounts"] == good["accounts"]


def handler_response(tmp_path, path, *, method="GET", origin=None,
                     site=None, host="127.0.0.1:8766", state=None):
    """Exercise routing and origin checks using buffers, with no socket."""
    handler = portal.PortalHandler.__new__(portal.PortalHandler)
    handler.path = path
    handler.headers = Message()
    handler.headers["Host"] = host
    if origin is not None:
        handler.headers["Origin"] = origin
    if site is not None:
        handler.headers["Sec-Fetch-Site"] = site
    handler.server = SimpleNamespace(
        server_port=8766, static_root=tmp_path.resolve(),
        portal_state=state or portal.PortalState(lambda: {}))
    handler.wfile = BytesIO()
    response = {"headers": {}}
    handler.send_response = lambda code: response.update(code=code)
    handler.send_header = lambda key, value: response["headers"].update({key.lower(): value})
    handler.end_headers = lambda: None
    getattr(handler, "do_" + method)()
    response["body"] = handler.wfile.getvalue()
    return response


def test_status_endpoint_returns_cached_data_with_browser_security_headers(tmp_path):
    state = portal.PortalState(lambda: project(snapshot_input("COMPLETE")))
    state.refresh_once()
    response = handler_response(tmp_path, "/api/status", state=state)
    assert response["code"] == 200
    assert len(json.loads(response["body"])["accounts"]) == 6
    assert response["headers"]["cache-control"] == "no-store"
    assert response["headers"]["x-content-type-options"] == "nosniff"
    assert "frame-ancestors 'none'" in response["headers"]["content-security-policy"]
    assert "access-control-allow-origin" not in response["headers"]


@pytest.mark.parametrize("route", [
    "/../research/private.json", "/%2e%2e/private.json", "/%252e%252e/private.json",
    "/subdir/index.html", "/private.json", "/private.txt", "/private.svg", "/.env",
])
def test_asset_routes_reject_traversal_and_private_files(tmp_path, route):
    (tmp_path / "private.svg").write_text(SECRET)
    (tmp_path / "private.json").write_text(SECRET)
    response = handler_response(tmp_path, route)
    assert response["code"] == 404
    assert SECRET.encode() not in response["body"]


def test_only_declared_direct_assets_are_served(tmp_path):
    (tmp_path / "index.html").write_text("<p>local portal</p>", encoding="utf-8")
    (tmp_path / "live.js").write_text("window.portalReady=true;", encoding="utf-8")
    assert handler_response(tmp_path, "/")["body"] == b"<p>local portal</p>"
    assert handler_response(tmp_path, "/live.js?v=1")["code"] == 200


@pytest.mark.parametrize("origin,site,host", [
    ("https://example.invalid", "cross-site", "127.0.0.1:8766"),
    (None, "cross-site", "127.0.0.1:8766"),
    ("null", None, "127.0.0.1:8766"),
    ("http://127.0.0.1:9999", "same-origin", "127.0.0.1:8766"),
    ("http://127.0.0.1:8766", "same-origin", "example.invalid:8766"),
])
def test_refresh_rejects_foreign_origins_or_rebinding_hosts(tmp_path, origin, site, host):
    calls = []
    state = SimpleNamespace(request_refresh=lambda: calls.append(1) or True)
    response = handler_response(tmp_path, "/api/refresh", method="POST", origin=origin,
                                site=site, host=host, state=state)
    assert response["code"] == 403
    assert calls == []


def test_local_refresh_has_one_action_and_unknown_post_has_none(tmp_path):
    calls = []
    state = SimpleNamespace(request_refresh=lambda: calls.append(1) or True)
    response = handler_response(tmp_path, "/api/refresh", method="POST",
                                origin="http://127.0.0.1:8766", site="same-origin", state=state)
    assert response["code"] == 202 and json.loads(response["body"])["accepted"] is True
    assert calls == [1]
    assert handler_response(tmp_path, "/api/cancel", method="POST", state=state)["code"] == 404
    assert calls == [1]
