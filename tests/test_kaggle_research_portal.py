"""Offline regression checks for the local read-only research portal."""

from datetime import datetime, timedelta, timezone
from email.message import Message
from io import BytesIO
import json
from pathlib import Path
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


@pytest.mark.parametrize("source", ["progress", "native_progress"])
def test_batch_breakdown_exports_explicit_counts_and_keeps_total(source):
    value = snapshot_input()
    value["rows"][0][source] = dict(ref="yasharrs/wang-portal-test", version_number=1,
        batches_done=3, batches_total=10, cached_data_batches=3, fresh_data_batches_done=0)
    batches = only_job(project(value))["batches"]
    assert (batches["done"], batches["total"]) == (3, 10)
    assert batches["cached_data_batches"] == 3 and batches["fresh_data_batches_done"] == 0


def test_batch_breakdown_does_not_invent_unknown_counts():
    value = snapshot_input()
    assert "cached_data_batches" not in only_job(project(value))["batches"]
    value["rows"][0]["progress"]["cached_data_batches"] = 1
    batches = only_job(project(value))["batches"]
    assert batches["cached_data_batches"] == 1 and "fresh_data_batches_done" not in batches
    del value["rows"][0]["progress"]["cached_data_batches"]
    value["rows"][0]["progress"]["fresh_data_batches_done"] = 2
    batches = only_job(project(value))["batches"]
    assert batches["fresh_data_batches_done"] == 2 and "cached_data_batches" not in batches


@pytest.mark.parametrize("change", [
    dict(cached_data_batches=True), dict(cached_data_batches=-1), dict(fresh_data_batches_done=4),
    dict(fresh_data_batches_done=1), dict(batches_done=2), dict(batches_total=11),
    dict(ref="yasharrs/another-notebook"), dict(version_number=2), dict(version_number=True),
])
def test_batch_breakdown_omits_inconsistent_or_foreign_samples(change):
    value = snapshot_input()
    value["rows"][0]["native_progress"] = dict(batches_done=3, batches_total=10,
        cached_data_batches=1, fresh_data_batches_done=2)
    value["rows"][0]["native_progress"].update(change)
    batches = only_job(project(value))["batches"]
    assert "cached_data_batches" not in batches and "fresh_data_batches_done" not in batches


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


def test_live_cli_discovers_project_jobs_and_keeps_exact_versions(tmp_path, monkeypatch):
    from tools import kaggle_portal_cli

    account = "yasharrs"
    exact_ref = f"{account}/wang-t11-registered"
    discovered_ref = f"{account}/wang-t11-new"
    registry = {name: {} for name in (account, "personal", "hmohammadi03", "thisisyrs")}
    monkeypatch.setattr(portal, "utcnow", lambda: NOW)
    monkeypatch.setattr(portal, "registered_profiles", lambda: registry)
    scans = {}

    def list_notebooks(owner, profile):
        scans[owner] = profile
        return {
            "status": "unavailable" if owner == "thisisyrs" else "available",
            "checked_at": NOW.isoformat(),
            "runs": [{"ref": ref, "last_run_at": NOW.isoformat()}
                     for ref in (exact_ref, discovered_ref, f"{account}/private-unrelated")]
                    if owner == account else [],
        }

    monkeypatch.setattr(kaggle_portal_cli, "read_recent_runs", list_notebooks)
    value = snapshot_input("COMPLETE")
    value["rows"][0]["job_spec"]["kernel_slug"] = exact_ref
    reader = portal.SnapshotReader(tmp_path, "test-round", tmp_path / "status.json", discover_live=True)
    status_reads = []

    def read_status(job):
        status_reads.append(job["kernel_slug"])
        return {"latest_status": "RUNNING", "checked_at": NOW.isoformat()}

    for _ in range(2):
        result = reader._with_cli(value, read_status, lambda *args: {}, ())
    registry["added_account"] = {}
    result = reader._with_cli(value, read_status, lambda *args: {}, ())
    jobs = {job["ref"]: job for row in result["accounts"] for job in row["jobs"]}
    assert set(jobs) == {discovered_ref, exact_ref}
    assert jobs[exact_ref]["version"] == 1 and jobs[exact_ref]["status"] == "COMPLETE"
    assert jobs[discovered_ref]["version"] is None
    assert jobs[discovered_ref]["latest_only"] and jobs[discovered_ref]["status"] == "RUNNING"
    assert jobs[discovered_ref]["cli"]["scope"] == "latest"
    assert result["feeds"]["kagitch"]["registered"] == 5
    assert scans["yasharrshahir"] == "personal"
    assert {"hmohammadi03", "thisisyrs", "added_account"} <= {row["account"] for row in result["accounts"]}
    assert next(row for row in result["feeds"]["cli"] if row["account"] == "thisisyrs")["status"] == "unavailable"
    assert status_reads == [discovered_ref]


@pytest.mark.parametrize(("header_delay", "pause_seconds"), [(95, 95), (None, 180)])
def test_status_rate_limit_pauses_only_one_account_and_survives_restart(tmp_path, monkeypatch,
                                                                 header_delay, pause_seconds):
    from tools import kaggle_portal_cli as cli, research_portal_live

    owner, other = "yasharrshahir", "yasharrs"
    first, second, unrelated = (f"{owner}/wang-jfit-4c-first", f"{owner}/wang-jfit-4c-second",
                                f"{other}/wang-jfit-3c-other")
    clock = [NOW]
    monkeypatch.setattr(portal, "utcnow", lambda: clock[0])
    monkeypatch.setattr(portal, "registered_profiles", lambda: {"personal": {}, other: {}})
    monkeypatch.setattr(research_portal_live, "local_activity", lambda root: [])
    monkeypatch.setattr(research_portal_live, "registered_activity", lambda root: [])
    monkeypatch.setattr(portal.watch_research, "submitted", lambda root: [])
    monkeypatch.setattr(cli, "read_recent_runs", lambda owner, profile: {
        "status": "available", "runs": [
            {"ref": ref, "last_run_at": NOW.isoformat()}
            for ref in (first, second, unrelated) if ref.startswith(owner + "/")
        ],
    })
    state = tmp_path / "status.json"
    reader = portal.SnapshotReader(tmp_path, "test-round", state, discover_live=True)
    checked = (NOW - timedelta(seconds=61)).isoformat()
    reader.discovery_statuses[first] = dict(latest_status="RUNNING", last_run_at=NOW.isoformat(),
                                            checked_at=checked)
    calls = []

    def read_status(job):
        calls.append(job["kernel_slug"])
        if job["account"] == owner and clock[0] == NOW:
            return dict(status="unavailable", http=429, retry_after_seconds=header_delay)
        return dict(status="available", latest_status="RUNNING", checked_at=clock[0].isoformat())

    def refresh(reader):
        result = reader._with_cli({}, read_status, lambda *args: {}, ())
        return {row["account"]: row for row in result["accounts"]}

    deadline = NOW + timedelta(seconds=pause_seconds)
    accounts = refresh(reader)
    assert len(set(calls) & {first, second}) == 1
    assert unrelated in calls
    assert accounts[owner]["status_retry_at"] == deadline.isoformat()
    assert "status_retry_at" not in accounts[other]
    jobs = {job["ref"]: job for job in accounts[owner]["jobs"]}
    assert (jobs[first]["status"], jobs[first]["checked_at"]) == ("RUNNING", checked)
    assert (jobs[second]["status"], jobs[second]["checked_at"]) == ("UNKNOWN", None)

    calls.clear()
    clock[0] = deadline - timedelta(seconds=1)
    assert refresh(reader)[owner]["status_retry_at"] == deadline.isoformat()
    assert calls == [unrelated]
    restarted = portal.SnapshotReader(tmp_path, "test-round", state, discover_live=True)
    assert refresh(restarted)[owner]["status_retry_at"] == deadline.isoformat()
    assert set(calls) == {unrelated}

    calls.clear()
    clock[0] = deadline
    accounts = refresh(restarted)
    assert {first, second} <= set(calls)
    assert "status_retry_at" not in accounts[owner]
    assert {job["status"] for job in accounts[owner]["jobs"]} == {"RUNNING"}


def test_exact_status_429_keeps_last_observation_and_defers_latest_status(tmp_path, monkeypatch):
    owner = "yasharrshahir"
    ref = owner + "/wang-jfit-4c"
    reader = portal.SnapshotReader(tmp_path, "test-round", tmp_path / "status.json")
    monkeypatch.setattr(portal, "utcnow", lambda: NOW)
    job = dict(account=owner, job="wang-jfit-4c", kernel_slug=ref)
    entry = dict(job=job, saved=dict(ref=ref, version_number=1, status="RUNNING"))
    prior = dict(status="RUNNING", checked_at=NOW.isoformat(), all_lines=["last worker line"])
    reader.exact_receipts[(ref, 1)] = prior
    monkeypatch.setattr(portal.watch_research, "poll_entry", lambda entry: {
        "status": "READ_ERROR", "error": {"http": 429, "retry_after_seconds": 95},
    })
    assert reader._watch_entry(entry) == prior
    assert reader._read_status(owner, lambda: pytest.fail("Latest status must be deferred")) is None
    assert reader._read_status("yasharrs", lambda: {"status": "RUNNING"}) == {"status": "RUNNING"}
    assert reader.status_retry_at == NOW + timedelta(seconds=95)


@pytest.mark.parametrize(("header", "seconds"), [
    (" 95 ", 95), ("Wed, 11 Nov 2026 00:01:35 GMT", 95), ("0", 0),
    ("Tue, 10 Nov 2026 23:59:00 GMT", 0), ("invalid", None), (None, None),
])
def test_retry_after_supports_delta_seconds_and_http_dates(header, seconds):
    from tools.kaggle_parallel_vision import retry_after_seconds

    assert retry_after_seconds(header, NOW) == seconds


@pytest.mark.parametrize(("wire_value", "seconds"), [("95", 95), ("", None)])
def test_cli_preserves_429_retry_after_from_subprocess(monkeypatch, wire_value, seconds):
    from tools import kaggle_portal_cli as cli

    monkeypatch.setattr(cli, "isolated_environment", lambda account, profile: {})
    monkeypatch.setattr(cli.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(
        stdout="", stderr="KAGGLE_PORTAL_STATUS_429=" + wire_value + "\n", returncode=75,
    ))
    result = cli.read_status(dict(account="yasharrshahir", profile="personal",
                                  kernel_slug="yasharrshahir/wang-jfit-4c"))
    assert (result["status"], result["http"], result["retry_after_seconds"]) == ("unavailable", 429, seconds)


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


def test_goal47_preserves_terminal_state_and_backs_off_cli_calls(tmp_path, monkeypatch):
    monkeypatch.setattr(portal, "utcnow", lambda: NOW)
    terminal = snapshot_input("COMPLETE")["rows"][0]
    live = snapshot_input("QUEUED")["rows"][0]
    live["job_spec"]["kernel_slug"] = "yasharrs/wang-live"
    reader = portal.SnapshotReader(tmp_path, "test-round", tmp_path / "status.json")
    calls = []
    quotas = []

    def status(job):
        calls.append(job["kernel_slug"])
        return dict(status="unavailable", error="429 Too Many Requests")

    def quota(account, profile):
        quotas.append(account)
        return dict(status="unavailable", error="429 Too Many Requests")

    entry = dict(job=terminal["job_spec"] | {"job": terminal["job"]},
                 saved=dict(ref=terminal["job_spec"]["kernel_slug"], version_number=1,
                            status="COMPLETE", checked_at=NOW.isoformat()))
    monkeypatch.setattr(portal.watch_research, "poll_entry", lambda entry: pytest.fail("Exact status already recorded"))
    assert reader._goal47_row(entry)["status"] == "COMPLETE"
    entry["saved"].update(status="QUEUED", last_error=dict(message="429 Too Many Requests"))
    pending = reader._goal47_row(entry)
    assert pending["status"] == "READ_ERROR" and "QUEUED" in pending["error"]["message"]
    assert pending["checked_at"] == NOW.isoformat()

    options = dict(status_cache=reader.goal47_cli_statuses)
    base = dict(rows=[terminal, live])
    for _ in range(2):
        reader._with_cli(base, status, quota, ("yasharrs",), **options)
    assert calls == ["yasharrs/wang-live"]
    assert quotas == ["yasharrs"]

    monkeypatch.setattr(portal, "utcnow", lambda: NOW + timedelta(seconds=121))
    reader._with_cli(base, status, quota, ("yasharrs",), **options)
    assert calls == ["yasharrs/wang-live"] * 2
    assert quotas == ["yasharrs"]


def test_goal47_reads_fresh_running_logs_once_and_keeps_saved_exact_status(tmp_path, monkeypatch):
    reader = portal.SnapshotReader(tmp_path, "test-round", tmp_path / "status.json")
    job = {"kernel_slug": "yasharrs/wang-live"}
    entry = {"job": job}
    row = {"status": "RUNNING", "version": 1, "checked_at": NOW.isoformat()}
    reads = []

    def poll(entry):
        reads.append(entry["job"]["kernel_slug"])
        return {"status": "READ_ERROR", "all_lines": ["observed worker event"]}

    monkeypatch.setattr(portal.watch_research, "poll_entry", poll)
    assert reader._goal47_logs(entry, row | {"status": "COMPLETE"}, NOW)["status"] == "COMPLETE"
    assert reader._goal47_logs(entry, row, NOW + timedelta(seconds=91)) == row
    for i in (0, 30):
        value = reader._goal47_logs(entry, row, NOW + timedelta(seconds=i))
        assert value["status"] == "RUNNING" and value["all_lines"] == ["observed worker event"]
    assert reads == [job["kernel_slug"]]
    reader._goal47_logs(entry, row, NOW + timedelta(seconds=61))
    assert reads == [job["kernel_slug"]] * 2


def test_portal_recovers_completed_run_output_from_exact_version_backup(tmp_path, monkeypatch):
    row = snapshot_input("COMPLETE")["rows"][0]
    job = row["job_spec"] | {"job": row["job"]}
    ref = job["kernel_slug"]
    saved = dict(ref=ref, version_number=1, status="COMPLETE", checked_at=NOW.isoformat())
    entry = dict(job=job, saved=saved, state_path=tmp_path / "deployment.json")
    reader = portal.SnapshotReader(tmp_path, "test-round", tmp_path / "status.json")
    monkeypatch.setattr(portal.watch_research, "poll_entry", lambda entry: pytest.fail("Already complete"))
    folder = tmp_path / "artifact_inventory"
    folder.mkdir()
    log_path = tmp_path / "live-log.json"
    inventory = dict(ref=ref, version_number=1, downloaded_files=3, downloaded_bytes=128,
                     live_log_backup={"manifest_path": str(log_path)})
    (folder / (job["job"] + ".json")).write_text(json.dumps(inventory), encoding="utf-8")
    log = dict(ref=ref, version_number=1, schema="vision_live_log_backup_v1",
               source="kaggle_exact_version_log_stream", events=[{"data": "done\nBearer " + SECRET}])
    log_path.write_text(json.dumps(log), encoding="utf-8")

    def completed_job():
        terminal = reader._live_exact_row(entry, NOW)
        terminal = portal.watch_research.enrich(terminal, entry, NOW, include_saved_output=True)
        return only_job(project({"rows": [terminal]}))

    result = completed_job()
    assert result["logs"][0] == "done"
    assert SECRET not in json.dumps(result)
    assert result["artifacts"] == {"verified_files": 3, "bytes": 128}
    log_path.write_text(json.dumps(log | {"version_number": 2}), encoding="utf-8")
    assert completed_job()["logs"] == []


@pytest.mark.parametrize("recorded_terminal", [False, True])
def test_portal_preserves_last_live_output_across_completion(tmp_path, monkeypatch, recorded_terminal):
    row = snapshot_input("RUNNING")["rows"][0]
    job = row["job_spec"] | {"job": row["job"]}
    saved = dict(ref=job["kernel_slug"], version_number=1, status="RUNNING", checked_at=NOW.isoformat())
    entry = dict(job=job, saved=saved)
    reader = portal.SnapshotReader(tmp_path, "test-round", tmp_path / "status.json")
    polls = iter([row | {"all_lines": ["last worker message"]},
                  row | {"status": "COMPLETE", "all_lines": []}])
    monkeypatch.setattr(portal.watch_research, "poll_entry", lambda entry: next(polls))
    assert reader._live_exact_row(entry, NOW)["status"] == "RUNNING"
    if recorded_terminal:
        saved["status"] = "COMPLETE"
    terminal = reader._live_exact_row(entry, NOW)
    assert terminal["status"] == "COMPLETE"
    assert terminal["all_lines"] == ["last worker message"]


def goal38_queue_case(tmp_path):
    from tools.protected_kinetic_api import bind

    root = tmp_path / "repo"
    research = root / "research"
    research.mkdir(parents=True)
    work = tmp_path / "work"
    sequence = work / "sequence"
    sequence.mkdir(parents=True)
    goal = {"path": str(research / "goal.json"), "sha256": "1" * 64}
    packages = {}
    for task in ("4class", "3class"):
        run = work / task
        run.mkdir()
        jobs, state = run / "jobs.json", run / "deployment.json"
        portal.write_json(jobs, {"job": "wang-" + task})
        portal.write_json(state, {"version": 1 if task == "4class" else None})
        prep = run / "preparation.json"
        portal.write_json(prep, {"schema": "goal38_descriptive_native_preparation_v1", "task": task,
                                 "jobs_manifest": bind(jobs), "state": bind(state)})
        packages[task] = bind(prep)
    registration = work / "registration.json"
    order = ["4class", "3class"]
    portal.write_json(registration, {"schema": "goal38_sequential_native_registration_v1", "goal": goal,
                                     "packages": packages, "order": order, "output": str(sequence)})
    journal = sequence / "queue.json"
    execution = {"schema": "goal38_full_corpus_prototype_execution_v1", "goal": goal,
                 "native_preparations": packages, "active_native_preparation": packages["4class"],
                 "native_dispatch_queue": {"registration": bind(registration), "journal_path": str(journal), "order": order},
                 "portal_local_rows": [{"task": "3class", "status": "PREPARED_NOT_SUBMITTED", "stage": "Waiting for K4"}]}
    portal.write_json(research / "GOAL38_EXECUTION_20261111.json", execution)
    portal.write_json(research / "CURRENT_HUMAN_FIT_GOAL.json", {"revision": 38, "goal": goal})
    return root, execution, journal


def test_goal38_snapshot_switches_registered_queue_without_restarting(tmp_path, monkeypatch):
    from tools import kaggle_portal_cli as cli

    root, execution, journal = goal38_queue_case(tmp_path)
    queue = execution["native_dispatch_queue"]
    journal_state = {"schema": "goal38_sequential_native_execution_v1", "registration": queue["registration"],
                     "active_task": "4class"}
    portal.write_json(journal, journal_state)
    cli_reads = []

    def snapshot(*args, jobs_path, state_path, read_entry=None):
        job = portal.dashboard.read_json(jobs_path)["job"]
        version = portal.dashboard.read_json(state_path)["version"]
        status = "RUNNING" if version else "PREPARED_NOT_SUBMITTED"
        return {"rows": [{"account": "yasharrs", "job": job, "version": version,
                          "status": status, "job_spec": {"kernel_slug": "yasharrs/" + job}}]}

    monkeypatch.setattr(portal.watch_research, "snapshot", snapshot)
    monkeypatch.setattr(portal.watch_research, "dashboard_context", lambda result, root: result)
    monkeypatch.setattr(portal, "utcnow", lambda: NOW)
    monkeypatch.setattr(cli, "read_status", lambda job: cli_reads.append(job["kernel_slug"]) or {})
    monkeypatch.setattr(cli, "read_quota", lambda *args: dict(status="available", checked_at=NOW.isoformat()))
    reader = portal.SnapshotReader(root, "test-round", tmp_path / "public_status.json")
    initial = reader()
    assert only_job(initial)["ref"] == "yasharrs/wang-4class"
    assert initial["local"][0]["task"] == "3class"

    portal.write_json(journal, dict(journal_state, active_task="3class",
                                    active_preparation=execution["native_preparations"]["3class"]))
    switched = reader()
    assert only_job(switched)["ref"] == "yasharrs/wang-3class"
    assert only_job(switched)["status"] == "PREPARED_NOT_SUBMITTED"
    assert switched["local"] == []
    assert cli_reads == ["yasharrs/wang-4class"]

    k3_prep = portal.dashboard.read_json(execution["native_preparations"]["3class"]["path"])
    portal.write_json(k3_prep["state"]["path"], {"version": 1})
    submitted = reader()
    assert only_job(submitted)["ref"] == "yasharrs/wang-3class"
    assert only_job(submitted)["version"] == 1
    assert cli_reads == ["yasharrs/wang-4class", "yasharrs/wang-3class"]


@pytest.mark.parametrize("mismatch", ("registration_hash", "journal_binding", "wrong_package", "wrong_journal_path"))
def test_goal38_queue_mismatch_falls_back_to_registered_static_package(tmp_path, mismatch):
    root, execution, journal = goal38_queue_case(tmp_path)
    queue = execution["native_dispatch_queue"]
    state = {"schema": "goal38_sequential_native_execution_v1", "registration": queue["registration"],
             "active_task": "3class", "active_preparation": execution["native_preparations"]["3class"]}
    if mismatch == "registration_hash":
        queue["registration"] = dict(queue["registration"], sha256="0" * 64)
    elif mismatch == "journal_binding":
        state["registration"] = dict(queue["registration"], sha256="0" * 64)
    elif mismatch == "wrong_package":
        state["active_preparation"] = execution["native_preparations"]["4class"]
    elif mismatch == "wrong_journal_path":
        journal = journal.with_name("other.json")
        queue["journal_path"] = str(journal)
    portal.write_json(journal, state)
    assert portal._goal38_active_preparation(root, execution) == (execution["active_native_preparation"], None)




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


@pytest.mark.parametrize(("refresh_seconds", "expected_wait"), [(0, 9), (10, 0)])
def test_refresh_worker_wakes_at_status_retry_deadline(monkeypatch, refresh_seconds, expected_wait):
    clock = [NOW]
    monkeypatch.setattr(portal, "utcnow", lambda: clock[0])
    deadline = NOW + timedelta(seconds=9)
    waits = []

    def refresh():
        clock[0] += timedelta(seconds=refresh_seconds)
        return {}

    state = portal.PortalState(refresh, interval=30, next_status_retry=lambda: deadline)

    def wait(seconds):
        waits.append(seconds)
        clock[0] += timedelta(seconds=seconds)
        if len(waits) == 2:
            state.close()

    monkeypatch.setattr(state._wake, "wait", wait)
    state._run()
    assert waits == [expected_wait, 30]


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
                     site=None, host="127.0.0.1:8766", state=None, payload=None,
                     oauth=None, smoke=None, cookie=None):
    """Exercise routing and origin checks using buffers, with no socket."""
    handler = portal.PortalHandler.__new__(portal.PortalHandler)
    handler.path = path
    handler.headers = Message()
    handler.headers["Host"] = host
    if origin is not None:
        handler.headers["Origin"] = origin
    if site is not None:
        handler.headers["Sec-Fetch-Site"] = site
    if cookie is not None:
        handler.headers["Cookie"] = cookie
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        handler.headers["Content-Type"] = "application/json"
        handler.headers["Content-Length"] = str(len(body))
        handler.rfile = BytesIO(body)
    handler.server = SimpleNamespace(
        server_port=8766, static_root=tmp_path.resolve(),
        portal_state=state or portal.PortalState(lambda: {}),
        portal_oauth=oauth, oauth_smoke=smoke)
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


def test_operator_routes_are_unavailable(tmp_path):
    endpoint = "/api/operator-runs"
    assert handler_response(tmp_path, endpoint)["code"] == 404
    local = dict(method="POST", origin="http://127.0.0.1:8766", payload={"ref": "owner/notebook", "version": 2})
    for suffix in ("", "/check", "/forget"):
        assert handler_response(tmp_path, endpoint + suffix, **local)["code"] == 404


def test_operator_assets_are_unavailable(tmp_path):
    for name in ("operator-handoff.html", "operator-handoff.js", "operator-smoke.json",
                 "operator-smoke-yshahir.zip", "viewer-jobs.json"):
        (tmp_path / name).write_bytes(b"artifact")
        assert handler_response(tmp_path, "/" + name)["code"] == 404


def test_oauth_connect_binds_callback_to_browser_and_does_not_echo_code(tmp_path):
    calls = []
    oauth = SimpleNamespace(redirect_uri="http://localhost:8766/oauth/callback",
                            begin=lambda owner: ("https://www.kaggle.com/api/v1/oauth2/authorize?state=fixture", "fixture"),
                            finish=lambda state, code: calls.append((state, code)))
    connect = "/api/oauth/connect"
    localhost = dict(host="localhost:8766", oauth=oauth)
    post = dict(method="POST", payload={"owner": "yasharrs"}, **localhost)
    assert handler_response(tmp_path, connect, **post)["code"] == 403
    assert handler_response(tmp_path, connect, **post, origin="https://example.invalid")["code"] == 403
    started = handler_response(tmp_path, connect, **post, origin="http://localhost:8766")
    assert started["code"] == 200
    cookie = started["headers"]["set-cookie"]
    assert "HttpOnly" in cookie and "SameSite=Lax" in cookie and "Path=/oauth/callback" in cookie
    callback = "/oauth/callback?code=one-time-code&state=fixture"
    rejected = handler_response(tmp_path, callback, cookie="research_portal_oauth=other", **localhost)
    assert rejected["headers"]["location"] == "/?view=live&oauth=error" and calls == []
    finished = handler_response(tmp_path, callback, cookie=cookie.split(";")[0], **localhost)
    assert finished["code"] == 303 and finished["headers"]["location"] == "/?view=live&oauth=connected"
    assert calls == [("fixture", "one-time-code")]
    assert b"one-time-code" not in finished["body"] and "one-time-code" not in str(finished["headers"])


def test_oauth_smoke_route_requires_all_accounts(tmp_path):
    connected = {portal.ACCOUNTS[0]}
    calls = []
    oauth = SimpleNamespace(redirect_uri="http://localhost:8766/oauth/callback",
                            accounts_snapshot=lambda: [{"owner": owner, "connected": owner in connected}
                                                       for owner in portal.ACCOUNTS])
    smoke = SimpleNamespace(start=lambda: calls.append("start"), snapshot=lambda: None)
    kwargs = dict(method="POST", origin="http://localhost:8766", host="localhost:8766",
                  payload={}, oauth=oauth, smoke=smoke)
    assert handler_response(tmp_path, "/api/oauth/smoke", **kwargs)["code"] == 400
    assert calls == []
    connected.update(portal.ACCOUNTS)
    assert handler_response(tmp_path, "/api/oauth/smoke", **kwargs)["code"] == 200
    assert calls == ["start"]


def test_tree_progress_uses_only_verified_review_and_fixed_figure(tmp_path):
    from tools.protected_kinetic_api import bind

    root, execution, _ = goal38_queue_case(tmp_path)
    review = tmp_path / "work" / "review.json"
    record = dict(schema="goal38_descriptive_native_score_review_v1", status="verified", task="4class",
                  scope="same_cohort_full_corpus_descriptive", held_generalization_established=False,
                  native_paths=720, human_observations=14400, descriptive_accepted=False,
                  joint_score=dict(candidate=.9301, protected_R0=.9218, simple=1.0311, noise_only=3.8843))
    portal.write_json(review, record)
    execution["full_corpus_reviews"] = {"4class": bind(review)}
    projected = portal.public_snapshot({"tree_progress": portal._goal38_tree_progress(root, execution, [])}, {}, {}, NOW)
    assert projected["tree_progress"]["K4"]["status"] == "failed"
    assert "0.9301" in projected["tree_progress"]["K4"]["note"]
    assert projected["tree_progress"]["K4"]["fitFigure"] == "./goal38_k4_class_noise.svg"
    assert projected["tree_progress"]["K4_controls"]["status"] == "control"
    assert str(review) not in json.dumps(projected)
    portal.write_json(review, dict(record, descriptive_accepted=True))
    progress = portal._goal38_tree_progress(root, execution, [])
    assert "K4" not in progress and "K4_controls" not in progress


def test_tree_progress_live_exact_version_and_oracle_preparation(tmp_path):
    from tools.protected_kinetic_api import bind

    root, _, _ = goal38_queue_case(tmp_path)
    def prepared(task, name, schema, version, status):
        work = tmp_path / "work" / name
        work.mkdir()
        manifest = root / "dist" / "kaggle_parallel_vision" / f"{name}.json"
        manifest.parent.mkdir(parents=True, exist_ok=True)
        ref = "yasharrs/" + name
        portal.write_json(manifest, dict(schema="parallel_vision_jobs_v1", run_id=name,
                                        jobs=[dict(job=name, kernel_slug=ref)]))
        state = work / "deployment.json"
        portal.write_json(state, dict(run_id=name, jobs={name: dict(ref=ref, version_number=version, status=status)}))
        prep = work / "preparation.json"
        portal.write_json(prep, dict(schema=schema, task=task, jobs_manifest=bind(manifest), state=bind(state)))
        return bind(prep), state

    k3, state = prepared("3class", "native-k3", "goal38_descriptive_native_preparation_v1", 1, "RUNNING")
    oracle, _ = prepared("3class", "oracle-k3", "goal38_K3_image_oracle_notebook_preparation_v1", None,
                         "PREPARED_NOT_SUBMITTED")
    proof = tmp_path / "work" / "oracle-proof.json"
    portal.write_json(proof, dict(schema="goal38_K3_image_oracle_offline_package_verification_v1",
                                  status="verified_prepared_not_submitted", preparation=oracle, candidate_paths=60))
    execution = {"native_preparations": {"3class": k3},
                 "K3_input_oracle_package": {"preparation": oracle, "independent_package_validation": bind(proof)}}
    rows = [dict(version=2, status="RUNNING", job_spec=dict(kernel_slug="yasharrs/native-k3"),
                 progress=dict(batches_done=31, batches_total=31)),
            dict(version=1, status="RUNNING", job_spec=dict(kernel_slug="yasharrs/native-k3"),
                 progress=dict(batches_done=12, batches_total=31))]
    progress = portal._goal38_tree_progress(root, execution, rows)
    assert progress["K3"]["status"] == "running" and "12" in progress["K3"]["note"] and "31" in progress["K3"]["note"]
    assert progress["K3_oracle"]["status"] == "pending" and "۶۰" in progress["K3_oracle"]["note"]
    portal.write_json(state, dict(run_id="native-k3", jobs={"native-k3": dict(
        ref="yasharrs/native-k3", version_number=1, status="COMPLETE")}))
    progress = portal._goal38_tree_progress(root, execution, [])
    assert progress["K3"]["status"] == "running" and "ذخیره" in progress["K3"]["note"]


def test_tree_progress_projection_blocks_extra_keys_and_arbitrary_figure():
    value = {"tree_progress": {"K4": {"status": "failed", "note": "No promotion", "fitFigure": "../secret.svg",
                                      "token": SECRET}, "private": {"status": "best", "note": SECRET}}}
    result = portal.public_snapshot(value, {}, {}, NOW)
    assert result["tree_progress"] == {"K4": {"status": "failed", "note": "No promotion"}}
    assert SECRET not in json.dumps(result)



def oracle_portal_case(root, execution, task="3class"):
    from tools.protected_kinetic_api import bind

    number = task[0]
    run_id = f"oracle-k{number}"
    run = root.parent / "work" / run_id
    run.mkdir()
    state = run / "deployment.json"
    manifest = root / "dist" / "kaggle_parallel_vision" / (run_id+".json")
    manifest.parent.mkdir(parents=True, exist_ok=True)
    ref = "yasharrs/wang-"+run_id
    fingerprint = "a" * 64
    image = "gcr.io/pinned/image"
    job = dict(job="oracle", run_id=run_id, kernel_slug=ref, account="yasharrs", profile="yasharrs",
               tasks=[task], expected_version_number=1, required_docker_image=image, required_nvcc_version="12.8.93")
    portal.write_json(manifest, dict(schema="parallel_vision_jobs_v1", run_id=run_id, jobs=[job]))
    portal.write_json(state, dict(run_id=run_id, jobs={"oracle": dict(
        ref=ref, version_number=1, status="RUNNING", source_fingerprint=fingerprint)}))
    prep = run / "preparation.json"
    portal.write_json(prep, dict(schema=portal.ORACLE_PREPARATIONS[task], task=task, goal=execution["goal"],
                                 jobs_manifest=bind(manifest), state=bind(state), expected_kernel_ref=ref,
                                 expected_version=1, notebook_source_fingerprint=fingerprint,
                                 native_paths_planned=60 if task=="3class" else 80))
    proof = run / "package_validation_01.json"
    registration = run / "registration.json"
    if task == "3class":
        portal.write_json(proof, dict(schema="goal38_K3_image_oracle_offline_package_verification_v1",
                                      status="verified_prepared_not_submitted", preparation=bind(prep), candidate_paths=60))
        portal.write_json(registration, {"scope": "test"})
    else:
        portal.write_json(proof, dict(schema="goal38_K4_image_oracle_package_validation_v1",
            status="verified_offline_not_submitted", preparation=bind(prep), isolated_zip_import=True,
            raw_human_data_included=False))
        full = run/"full-registration.json"
        portal.write_json(full, dict(goal=execution["goal"]))
        portal.write_json(registration, dict(schema="goal38_K4_image_oracle_score_registration_v1",
            preparation=bind(prep), candidate_outcomes_read=False, full_score_registration=bind(full)))
    execution[f"K{number}_input_oracle_package"] = dict(
        preparation=bind(prep), independent_package_validation=bind(proof), descriptive_score_registration=bind(registration))
    controller = run / "image_oracle_controller.json"
    portal.write_json(controller, dict(
        schema=portal.ORACLE_CONTROLLERS[task], status="monitoring_exact_version", preparation=bind(prep),
        package_review=bind(proof), score_registration=bind(registration), submission_intent=True,
        ref=ref, version=1, exact_status="RUNNING"))
    server = run / "server_submission_validation_01.json"
    portal.write_json(server, dict(
        schema="official_private_GPU_exact_submission_review_v1", status="verified",
        jobs_manifest_sha256=bind(manifest)["sha256"], jobs=[dict(
            ref=ref, version=1, source_fingerprint=fingerprint, is_private=True, enable_gpu=True,
            requested_machine="NvidiaTeslaT4", requested_docker_image=image,
            docker_image_pinning_type="original", required_nvcc_version="12.8.93")]))
    portal.write_json(root / "research" / "GOAL38_EXECUTION_20261111.json", execution)
    return state, manifest, controller, server, job


@pytest.mark.parametrize("task", ("3class", "4class"))
def test_goal38_oracle_live_reuses_one_snapshot_and_one_cli_read(tmp_path, monkeypatch, task):
    from tools import kaggle_portal_cli as cli

    root, execution, _ = goal38_queue_case(tmp_path)
    state, manifest, _, _, job = oracle_portal_case(root, execution, task)
    total = 6 if task == "3class" else 8
    snapshots, cli_reads = [], []

    def snapshot(*args, jobs_path, state_path, read_entry=None):
        snapshots.append((Path(jobs_path), Path(state_path)))
        return {"rows": [dict(account="yasharrs", job="oracle", version=1, status="RUNNING",
                              job_spec=job, progress=dict(batches_done=2, batches_total=total,
                                  phase=f"goal38_K{task[0]}_image_oracle_packed_neutral_anchor")),
                         dict(account="yasharrs", job="old", version=1, status="COMPLETE",
                              job_spec=dict(kernel_slug="yasharrs/old")),
                         dict(account="yasharrs", job="oracle", version=2, status="RUNNING", job_spec=job)]}

    monkeypatch.setattr(portal.watch_research, "snapshot", snapshot)
    monkeypatch.setattr(portal.watch_research, "dashboard_context", lambda value, root: value)
    monkeypatch.setattr(portal, "utcnow", lambda: NOW)
    monkeypatch.setattr(cli, "read_status", lambda value: cli_reads.append(value["kernel_slug"]) or {})
    monkeypatch.setattr(cli, "read_quota", lambda *args: dict(status="available", checked_at=NOW.isoformat()))
    result = portal.SnapshotReader(root, "test-round", tmp_path / "status.json")()
    assert snapshots == [(manifest, state)]
    assert cli_reads == [job["kernel_slug"]]
    assert only_job(result)["ref"] == job["kernel_slug"]
    assert only_job(result)["version"] == 1
    assert only_job(result)["batches"]["done"] == 2
    oracle = result["tree_progress"][f"K{task[0]}_oracle"]
    assert oracle["status"] == "running"
    assert "بازپخش مرجع" in oracle["note"] and f"2 از {total}" in oracle["note"]


@pytest.mark.parametrize("task,count", (("3class", 60), ("4class", 80)))
@pytest.mark.parametrize("mode", ("direct", "adapter", "recovery"))
def test_oracle_tree_switches_only_after_exact_bank_and_score(tmp_path, task, count, mode):
    from tools.protected_kinetic_api import bind

    root, execution, _ = goal38_queue_case(tmp_path)
    state, _, _, _, _ = oracle_portal_case(root, execution, task)
    key = "K"+task[0]
    oracle = execution[f"{key}_input_oracle_package"]
    journal = state.with_name("image_oracle_postprocess_01.json")
    bank, score = (state.with_name(name) for name in ("bank.json", "score.json"))
    source_path = root/"tools/finish_goal38_image_oracle.py"
    source_path.parent.mkdir(exist_ok=True)
    source_path.write_text("# fixed local postprocessor", encoding="utf8")
    source = bind(source_path)
    oracle["local_postprocess"] = dict(journal_path=str(journal), source=source)
    raw_bank = dict(schema=f"verified_goal38_{key}_image_oracle_R0_v1", status="verified",
                    preparation=oracle["preparation"], native_data_paths=count)
    if mode != "direct":
        adapter = source_path.with_name("repair_goal38_oracle_endpoint_metadata.py")
        adapter.write_text("# fixed adapter", encoding="utf8")
        oracle["local_postprocess"]["endpoint_adapter"] = bind(adapter)
        endpoints = {}
        for name in ("candidate", "protected", "repaired"):
            path = state.with_name(name+".jsonl")
            path.write_text("{}\n", encoding="utf8")
            endpoints[name] = bind(path)
        raw_bank.update(candidate_endpoint=endpoints["candidate"], protected_endpoint=endpoints["protected"])
    portal.write_json(bank, raw_bank)
    journal_record = dict(schema="goal38_image_oracle_postprocess_v1", status="scored_diagnostic", task=task,
        source=source, preparation=oracle["preparation"], registration=oracle["descriptive_score_registration"],
        native_bank=bind(bank))
    scoring_bank = bind(bank)
    if mode != "direct":
        provenance = dict(original_bank=bind(bank), source=bind(adapter), task=task,
            original_candidate_endpoint=endpoints["candidate"], protected_endpoint=endpoints["protected"],
            repaired_candidate_endpoint=endpoints["repaired"], fields_added=["task"], rows_repaired=count, new_native_paths=0)
        derived, receipt = (state.with_name(name) for name in ("scoring_bank.json", "repair.json"))
        portal.write_json(derived, dict(raw_bank, candidate_endpoint=endpoints["repaired"],
                                        candidate_endpoint_metadata_repair=provenance))
        scoring_bank = bind(derived)
        portal.write_json(receipt, dict(provenance, status="repaired_metadata_only", repaired_bank=scoring_bank))
        journal_record.update(scoring_bank=scoring_bank, endpoint_metadata_repair=bind(receipt))
    portal.write_json(score, dict(schema=f"goal38_{key}_image_oracle_descriptive_score_v1", status="scored_diagnostic",
        scope=f"same_cohort_target_informed_{key}_R0_diagnostic_only", bank=scoring_bank,
        registration=oracle["descriptive_score_registration"], original_stimuli=count, original_observations=20*count,
        new_observer_fits=0, candidate_eligible_as_final_model=False, protected_R0={"metrics": {"choice_jsd": .1}},
        candidate={"metrics": {"choice_jsd": .09}}))
    journal_record["score"] = bind(score)
    if mode == "recovery":
        portal.write_json(journal, dict(journal_record, status="postprocess_failure_preserved"))
        recovery = state.with_name("score_recovery.json")
        portal.write_json(recovery, dict(journal_record, schema="goal38_image_oracle_score_recovery_v1",
                                         original_postprocess=bind(journal)))
        oracle["local_score_recovery"] = bind(recovery)
    else:
        portal.write_json(journal, journal_record)
    assert "0.1000 → 0.0900" in portal._goal38_tree_progress(root, execution, [])[key+"_oracle"]["note"]
    record = portal.dashboard.read_json(bank)
    portal.write_json(bank, dict(record, native_data_paths=count-1))
    assert portal._goal38_tree_progress(root, execution, [])[key+"_oracle"]["status"] != "control"


def test_direction_screen_tree_requires_locked_result(tmp_path):
    from tools.protected_kinetic_api import bind

    root, execution, _ = goal38_queue_case(tmp_path)
    work = root.parent / "work"
    registration, report = (work / name for name in ("direction_registration.json", "direction_report.json"))
    portal.write_json(registration, {"status": "sealed_before_new_outcomes"})
    record = dict(schema="goal38_K3_direction_radial_ownTRAIN_mechanism_v1", registration=bind(registration),
                  status="input_mechanism_guards_not_passed", ownTRAIN_images=420, held_outcomes_read=False,
                  new_native_paths=0, reports={"300": {"arms": {
                      "identity": {"winner": {"choice_jsd": .0471}},
                      "direction_only": {"winner": {"choice_jsd": .0890}},
                  }}})
    portal.write_json(report, record)
    execution["original_validation_resumption_audit"] = {"K3_direction_radial_ownTRAIN": {
        "registration": bind(registration), "report": bind(report)}}
    result = portal._goal38_tree_progress(root, execution, [])["K3_direction_radial"]
    assert result["status"] == "failed" and "0.0471 → 0.0890" in result["note"]
    portal.write_json(report, dict(record, held_outcomes_read=True))
    assert "K3_direction_radial" not in portal._goal38_tree_progress(root, execution, [])


@pytest.mark.parametrize("tamper", ("server", "controller", "manifest", "deployment_version"))
def test_goal38_oracle_rejects_mismatched_exact_submission(tmp_path, tamper):
    root, execution, _ = goal38_queue_case(tmp_path)
    state, manifest, controller, server, _ = oracle_portal_case(root, execution)
    path = {"server": server, "controller": controller, "manifest": manifest, "deployment_version": state}[tamper]
    record = portal.dashboard.read_json(path)
    if tamper == "server":
        record["jobs"][0]["is_private"] = False
    elif tamper == "controller":
        record["version"] = 2
    elif tamper == "manifest":
        record["jobs"][0]["expected_version_number"] = 2
    else:
        record["jobs"]["oracle"]["version_number"] = 2
    portal.write_json(path, record)
    assert portal._goal38_oracle_submission(root, execution) is None
    assert "K3_oracle" not in portal._goal38_tree_progress(root, execution, [])


def test_k3_verified_tree_figure_requires_same_score_and_exact_svg(tmp_path):
    from tools.protected_kinetic_api import bind

    root, execution, _ = goal38_queue_case(tmp_path)
    work = root.parent / "work"
    score, review, figure = (work / name for name in ("score.json", "review.json", "figure.json"))
    portal.write_json(score, {"example": "scored"})
    portal.write_json(review, dict(schema="goal38_descriptive_native_score_review_v1", status="verified",
                                   task="3class", scope="same_cohort_full_corpus_descriptive",
                                   held_generalization_established=False, native_paths=540,
                                   human_observations=10800, descriptive_accepted=False, score=bind(score)))
    svg = work / "class_noise_curves.svg"
    svg.write_text("<svg/>", encoding="utf-8")
    figure_data = dict(schema="goal38_descriptive_native_figures_v1", task="3class",
                       scope="same_cohort_full_corpus_descriptive", score=bind(score),
                       files={"class_noise_curves.svg": bind(svg)})
    portal.write_json(figure, figure_data)
    execution["full_corpus_reviews"] = {"3class": bind(review)}
    execution["full_corpus_figures"] = {"3class": bind(figure)}
    progress = portal._goal38_tree_progress(root, execution, [])
    assert progress["K3"]["status"] == "failed"
    assert "مرجع حفظ شد" in progress["K3"]["note"]
    result = portal.public_snapshot({"tree_progress": progress}, {}, {}, NOW)
    assert result["tree_progress"]["K3"]["fitFigure"] == "./goal38_k3_class_noise.svg"
    assert "goal38_k3_class_noise.svg" in portal.ASSETS

    portal.write_json(figure, dict(figure_data, score=dict(figure_data["score"], sha256="0" * 64)))
    execution["full_corpus_figures"]["3class"] = bind(figure)
    assert "fitFigure" not in portal._goal38_tree_progress(root, execution, [])["K3"]
    portal.write_json(figure, figure_data)
    execution["full_corpus_figures"]["3class"] = bind(figure)
    svg.write_text("<svg id='changed'/>", encoding="utf-8")
    assert "fitFigure" not in portal._goal38_tree_progress(root, execution, [])["K3"]
