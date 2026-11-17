"""Exact-version backups preserve opaque bytes and never imply valid results."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from tools import vision_artifacts as artifacts


JOB = {"job": "4class-gray", "account": "owner", "profile": "isolated",
       "kernel_slug": "owner/frozen-gray", "expected_checkpoint_sha256": {"4class": "a" * 64}}
DEPLOYMENT = {"ref": "owner/frozen-gray", "version_number": 7, "status": "RUNNING"}
FREE = lambda path: NS(free=10**12)


class Api:
    def __init__(self, files=(), status="RUNNING", metadata=True, log=None):
        self.files = list(files)
        self.status = status
        self.metadata = metadata
        self.log = log
        self.requests = []

    def list_kernel_files(self, request):
        self.requests.append(("metadata", request.version_label))
        files = [NS(name=name, size=len(data), creation_date="2026-10-28")
                 for name, data in self.files] if self.metadata else []
        return NS(files=files, next_page_token=None)

    def list_kernel_session_output(self, request):
        self.requests.append(("outputs", request.version_label))
        files = [NS(file_name=name, url="https://storage.example/opaque?signature=secret" + str(i))
                 for i, (name, _) in enumerate(self.files)]
        return NS(files=files, next_page_token=None, log=self.log)


class Response:
    def __init__(self, chunks, status=200, headers=None):
        self.chunks = chunks
        self.status_code = status
        self.headers = headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError("HTTP failure")

    def iter_content(self, _):
        for chunk in self.chunks:
            if isinstance(chunk, Exception):
                raise chunk
            yield chunk


@pytest.fixture(autouse=True)
def fake_sdk(monkeypatch):
    monkeypatch.setattr(artifacts, "_request", lambda name, job, version:
        NS(user_name=job["account"], kernel_slug=job["kernel_slug"].split("/")[1],
           version_label=f"v{version}", page_token=None))
    monkeypatch.setattr(artifacts, "status_request", lambda client, job, version:
        {"status": client.kernels.kernels_api_client.status, "checked_at": artifacts.utc_now()})


def client(api):
    return NS(kernels=NS(kernels_api_client=api))


def run(tmp_path, api, **kwargs):
    return artifacts.inventory_job(JOB, DEPLOYMENT, tmp_path, client=client(api),
                                   reserve_bytes=0, disk_usage=FREE, **kwargs)


def test_empty_running_listing_means_unpublished_not_no_generated_files(tmp_path):
    api = Api()
    result = run(tmp_path, api, download=True)
    assert result["status"] == "awaiting_publication"
    assert not result["backup_complete"]
    assert result["available_files"] == result["downloaded_files"] == 0
    assert result["input_weights"]["role"] == "frozen_input"
    assert result["input_weights"]["generated"] is False
    assert set(api.requests) == {("metadata", "v7"), ("outputs", "v7")}
    assert "does not mean" in result["note"]


def test_terminal_empty_listing_is_never_complete_backup(tmp_path):
    result = run(tmp_path, Api(status="COMPLETE"), download=True)
    assert result["status"] == "no_outputs"
    assert not result["backup_complete"]


def rate_limited(delay):
    error = RuntimeError("Rate limited")
    error.response = NS(status_code=429, headers={"Retry-After": str(delay)}, json=lambda: {})
    return error


def test_canonical_listing_retries_same_cursor_and_removes_only_unbacked_flat_hints(tmp_path, monkeypatch):
    class OldListing(Api):
        def list_kernel_session_output(self, request):
            return NS(files=[NS(file_name="root.json", url="https://storage.example/root")],
                      next_page_token=None, log=None)

    old = run(tmp_path, OldListing([("root.json", b"{}"), ("old-flat-hint.json", b"hint")], status="COMPLETE"),
              download=True, http_get=lambda *_a, **_kw: Response([b"{}"]))
    assert not old["backup_complete"] and old["downloaded_files"] == 1

    class CanonicalListing(Api):
        def list_kernel_session_output(self, request):
            self.requests.append(("outputs", request.version_label, request.page_token))
            cursor = request.page_token
            if cursor and len(self.requests) == 2:
                raise rate_limited(5)
            name = "wang_fit/optimization/checkpoint.json" if cursor else "root.json"
            return NS(files=[NS(file_name=name, url=f"https://storage.example/{name}")],
                      next_page_token=None if cursor else "page-2", log=None)

    api = CanonicalListing(status="COMPLETE")
    waits, downloads = [], []
    monkeypatch.setattr(artifacts, "sleep", waits.append)

    def get(url, **_):
        downloads.append(url)
        return Response([b"{\"wave\":1}"])

    result = run(tmp_path, api, canonical_outputs_only=True, download=True, http_get=get)
    assert api.requests == [("outputs", "v7", None), ("outputs", "v7", "page-2"), ("outputs", "v7", "page-2")]
    assert waits == [5] and len(downloads) == 1
    assert result["listing_source"] == "exact_version_session_outputs"
    assert result["backup_complete"] and not result["listing_stale"]
    files = {row["name"]: row for row in result["files"]}
    assert set(files) == {"root.json", "wang_fit/optimization/checkpoint.json"}
    assert files["root.json"]["backup_status"] == "verified"
    for row in files.values():
        assert artifacts.sha256_file(row["local_path"]) == row["sha256"]


@pytest.mark.parametrize(("canonical", "delay", "waits"), [
    (False, 5, []), (True, 40, []), (True, 5, [5] * 6),
])
def test_rate_limited_listing_never_marks_partial_archive_complete(tmp_path, monkeypatch, canonical, delay, waits):
    class InterruptedListing(Api):
        def list_kernel_session_output(self, request):
            self.requests.append(("outputs", request.version_label, request.page_token))
            if request.page_token:
                raise rate_limited(delay)
            return NS(files=[NS(file_name="wang_fit/progress.json", url="https://storage.example/progress")],
                      next_page_token="later", log=None)

    api = InterruptedListing(status="COMPLETE")
    actual_waits = []
    monkeypatch.setattr(artifacts, "sleep", actual_waits.append)
    result = run(tmp_path, api, canonical_outputs_only=canonical, download=True,
                 http_get=lambda *_a, **_kw: Response([b"{}"]))
    assert actual_waits == waits
    expected = [("outputs", "v7", None)] + [("outputs", "v7", "later")] * (len(waits) + 1)
    assert api.requests == (expected if canonical else [("metadata", "v7"), *expected])
    assert result["downloaded_files"] == 1 and result["listing_stale"]
    assert not result["backup_complete"] and result["error"]["retry_after_seconds"] == delay


@pytest.mark.parametrize("case", ["complete", "failed", "unpublished", "wrong_plan", "different_archive"])
def test_rate_limited_joint_publication_needs_exact_final_report_and_archive(tmp_path, case):
    job = dict(JOB, native_execution="two_gpu_joint_conv3_wang_v1", native_plan={"plan_sha256": "plan"},
               circuit_variant="fit", new_native_image_paths=120, notebook_sha256="notebook")
    saved = dict(DEPLOYMENT, version_number=1, last_error={"http": 429})
    report = dict(job={key: value for key, value in job.items() if key != "notebook_sha256"},
                  native_execution=job["native_execution"], circuit_variant="fit", status="complete",
                  worker_exit_code=0, gpu_preflight={"status": "passed"}, cpu_fallback=False,
                  scientific_status="native_paths_complete",
                  result=dict(status="complete", full_neurons_per_replica=2000, actual_native_image_paths=120,
                              scientific_nominal_ineligible=False,
                              native_plan_sha256="other" if case == "wrong_plan" else "plan"),
                  artifacts={"result.json": {}, "parallel_execution.json": {}})
    if case == "failed":
        report.update(status="failed", artifacts={"result.json": {}, "failure.txt": {}})
        report["result"].update(status="failed", error="GPU failed")
    data = json.dumps(report).encode()
    files = [("human_outputs/report.json", data)] + [("human_outputs/" + name, b"{}") for name in report["artifacts"]]
    api = Api(files[:1] if case == "unpublished" else files)
    reads = []

    def get(url, **kwargs):
        item = int(url[-1])
        body = files[item][1]
        if case == "different_archive" and item == 0 and 0 in reads:
            body += b" "
        reads.append(item)
        return Response([body], headers={"Content-Length": str(len(body))})

    result = artifacts.inventory_job(job, saved, tmp_path, client=client(api), http_get=get,
                                     download=True, disk_usage=FREE, joint_publication=True)
    assert api.requests == [("outputs", "v1")]
    assert result["backup_complete"] == (case in {"complete", "failed"})
    if case in {"complete", "failed"}:
        assert result["session_status"] == result["completion_evidence"]["status"] == (
            "COMPLETE" if case == "complete" else "ERROR")
        assert result["completion_evidence"]["sha256"] == hashlib.sha256(data).hexdigest()
    else:
        assert result["status"] == {"unpublished": "awaiting_publication", "wrong_plan": "read_error",
                                    "different_archive": "partial"}[case]


def test_all_file_groups_are_backed_up_as_bytes_and_verified_on_repeat(tmp_path):
    files = [("nested/readout.joblib", b"not a valid pickle"), ("cache/potentials.npy", b"feature"),
             ("predictions.npz", b"predictions"), ("reports/report.json", b"{}"),
             ("saved_l3.net", b"opaque checkpoint"), ("kernel.log", b"progress"), ("README.md", b"note")]
    api = Api(files, status="COMPLETE")
    calls = []
    def get(url, **kwargs):
        calls.append(kwargs)
        data = files[int(url[-1])][1]
        return Response([data], headers={"Content-Length": str(len(data))})
    result = run(tmp_path, api, download=True, http_get=get)
    assert result["status"] == "backed_up" and result["backup_complete"]
    assert result["available_files"] == result["downloaded_files"] == 7
    assert result["downloaded_bytes"] == sum(len(data) for _, data in files)
    assert all(group["downloaded_files"] == 1 for group in result["groups"].values())
    assert all(not call["headers"] for call in calls)
    for row in result["files"]:
        assert hashlib.sha256(Path(row["local_path"]).read_bytes()).hexdigest() == row["sha256"]
    assert "signature" not in json.dumps(result) and "storage.example" not in json.dumps(result)
    again = run(tmp_path, api, download=True, http_get=lambda *a, **k: pytest.fail("Must not redownload verified bytes"))
    assert all(row["backup_status"] == "verified" for row in again["files"])


def test_running_published_files_can_be_copied_without_claiming_final_completion(tmp_path):
    result = run(tmp_path, Api([("partial/report.json", b"{}")]), download=True,
                 http_get=lambda *a, **k: Response([b"{}"]))
    assert result["status"] == "backed_up"
    assert not result["backup_complete"]


def test_local_corruption_triggers_safe_redownload(tmp_path):
    api = Api([("weights.joblib", b"model")])
    get = lambda *a, **k: Response([b"model"])
    first = run(tmp_path, api, download=True, http_get=get)
    Path(first["files"][0]["local_path"]).write_bytes(b"wrong")
    second = run(tmp_path, api, download=True, http_get=get)
    assert second["files"][0]["backup_status"] == "downloaded"
    assert Path(second["files"][0]["local_path"]).read_bytes() == b"model"


def test_interrupted_download_resumes_only_verified_partial_of_same_identity(tmp_path):
    api = Api([("features.npy", b"abcdef")])
    first = run(tmp_path, api, download=True, http_get=lambda *a, **k:
                Response([b"abc", OSError("connection lost https://secret.example/signed?key=private")],
                         headers={"Content-Length": "6"}))
    assert first["status"] == "partial"
    assert not Path(first["files"][0]["local_path"]).exists()
    calls = []
    def resumed(url, **kwargs):
        calls.append(kwargs["headers"])
        return Response([b"def"], status=206,
                        headers={"Content-Length": "3", "Content-Range": "bytes 3-5/6"})
    second = run(tmp_path, api, download=True, http_get=resumed)
    assert calls == [{"Range": "bytes=3-"}]
    assert Path(second["files"][0]["local_path"]).read_bytes() == b"abcdef"
    assert "secret.example" not in json.dumps(first)


def test_server_ignoring_range_restarts_instead_of_appending(tmp_path):
    api = Api([("features.npy", b"abcdef")])
    run(tmp_path, api, download=True, http_get=lambda *a, **k:
        Response([b"abc", OSError("lost")]))
    second = run(tmp_path, api, download=True, http_get=lambda *a, **k:
                 Response([b"abcdef"], headers={"Content-Length": "6"}))
    assert Path(second["files"][0]["local_path"]).read_bytes() == b"abcdef"


@pytest.mark.parametrize("name", ["../secret", "/absolute", "folder\\..\\secret", "C:/escape", "a//b", "a/./b"])
def test_unsafe_remote_names_rejected_without_creating_files(tmp_path, name):
    result = run(tmp_path, Api([(name, b"bad")]), download=True,
                 http_get=lambda *a, **k: pytest.fail("Unsafe names must not be downloaded"))
    assert result["status"] == "read_error"
    assert not result["backup_complete"]
    assert not list(tmp_path.rglob("*.part"))


def test_versions_and_refs_have_distinct_backup_folders(tmp_path):
    a, _ = artifacts._job_paths(JOB, DEPLOYMENT, tmp_path)
    b, _ = artifacts._job_paths(JOB, {**DEPLOYMENT, "version_number": 8}, tmp_path)
    other = {**JOB, "kernel_slug": "owner/verified-retry"}
    c, _ = artifacts._job_paths(other, {**DEPLOYMENT, "ref": other["kernel_slug"]}, tmp_path)
    assert len({a, b, c}) == 3


def test_low_disk_space_never_starts_download(tmp_path):
    result = artifacts.inventory_job(JOB, DEPLOYMENT, tmp_path, client=client(Api([("large.npy", b"abc")])),
        download=True, reserve_bytes=100, disk_usage=lambda path: NS(free=102),
        http_get=lambda *a, **k: pytest.fail("Must not start when size exceeds available disk"))
    assert result["status"] == "partial"
    assert result["files"][0]["backup_status"] == "insufficient_space"
    assert not result["backup_complete"]


def test_metadata_without_download_capability_is_reported_incomplete(tmp_path):
    api = Api([("report.json", b"{}")])
    api.list_kernel_session_output = lambda req: NS(files=[], log=None, next_page_token=None)
    result = run(tmp_path, api, download=True)
    assert result["files"][0]["backup_status"] == "not_downloadable"
    assert result["status"] == "partial"


def test_flattened_metadata_aliases_do_not_duplicate_nested_output_files(tmp_path):
    files = [("nested/a/__init__.py", b"one"), ("nested/b/__init__.py", b"two")]
    api = Api(files, status="ERROR")
    api.list_kernel_files = lambda req: NS(files=[NS(name="__init__.py", size=999, creation_date="today")],
                                           next_page_token=None)
    result = run(tmp_path, api, download=True, http_get=lambda url, **kwargs:
                 Response([files[int(url[-1])][1]], headers={"Content-Length": "3"}))
    assert result["available_files"] == result["downloaded_files"] == 2
    assert result["backup_complete"]
    assert {row["name"] for row in result["files"]} == {name for name, _ in files}
    assert all(row["metadata_aliases"] == ["__init__.py"] for row in result["files"])


def test_inaccurate_metadata_size_is_advisory_not_content_integrity(tmp_path):
    data = b'{"status":"failed","real_content":"much longer than metadata hint"}'
    api = Api([("remote_job_manifest.json", data)], status="ERROR")
    api.list_kernel_files = lambda req: NS(files=[NS(name="remote_job_manifest.json", size=7, creation_date="today")],
                                           next_page_token=None)
    result = run(tmp_path, api, download=True, http_get=lambda *args, **kwargs:
                 Response([data], headers={"Content-Length": str(len(data))}))
    assert result["status"] == "backed_up" and result["backup_complete"]
    row = result["files"][0]
    assert row["metadata_reported_size_bytes"] == 7
    assert row["size_bytes"] == row["downloaded_bytes"] == len(data)
    again = run(tmp_path, api, download=True,
                http_get=lambda *args, **kwargs: pytest.fail("Verified content must not be downloaded again"))
    assert again["files"][0]["backup_status"] == "verified"


def test_old_unbacked_flat_alias_is_removed_when_canonical_output_is_published(tmp_path):
    api = Api([("report.json", b"{}")], status="ERROR")
    api.list_kernel_session_output = lambda req: NS(files=[], log=None, next_page_token=None)
    first = run(tmp_path, api, download=True)
    assert first["files"][0]["backup_status"] == "not_downloadable"
    nested = Api([("nested/report.json", b"{}")], status="ERROR")
    nested.list_kernel_files = lambda req: NS(files=[NS(name="report.json", size=999, creation_date="today")],
                                              next_page_token=None)
    result = run(tmp_path, nested, download=True, http_get=lambda *args, **kwargs: Response([b"{}"], headers={"Content-Length": "2"}))
    assert result["available_files"] == result["downloaded_files"] == 1
    assert result["files"][0]["name"] == "nested/report.json"
    assert result["backup_complete"]


def test_real_http_content_length_still_rejects_truncated_body(tmp_path):
    result = run(tmp_path, Api([("report.json", b"longer")]), download=True,
                 http_get=lambda *args, **kwargs: Response([b"short"], headers={"Content-Length": "6"}))
    assert result["status"] == "partial"
    assert result["files"][0]["backup_status"] == "partial"
    assert not Path(result["files"][0]["local_path"]).exists()


def test_published_logs_are_separate_and_secrets_are_redacted(tmp_path):
    result = run(tmp_path, Api(log="hello\nBearer privatevalue\nKGAT_fake123\nhttps://storage.example?sig=hidden"))
    saved = Path(result["log_backup"]["local_path"]).read_text()
    assert "hello" in saved
    assert all(secret not in saved for secret in ("privatevalue", "KGAT_fake123", "storage.example", "hidden"))
    assert result["available_files"] == 0


def test_input_weights_require_manifest_hash_and_do_not_load_checkpoint(tmp_path):
    source = tmp_path / "mirror"
    source.mkdir()
    expected = b"opaque binary model, not a pickle"
    (source / "wrong.net").write_bytes(b"wrong")
    (source / "unrelated_name.net").write_bytes(expected)
    job = {**JOB, "expected_checkpoint_sha256": {"4class": hashlib.sha256(expected).hexdigest()}}
    first = artifacts.backup_input_weights(job, tmp_path / "backup", source, reserve_bytes=0, disk_usage=FREE)
    assert first["backup_complete"] and first["files"][0]["backup_status"] == "downloaded"
    assert artifacts._io_path(first["files"][0]["local_path"]).read_bytes() == expected
    assert first["generated"] is False
    second = artifacts.backup_input_weights(job, tmp_path / "backup", source, reserve_bytes=0, disk_usage=FREE)
    assert second["files"][0]["backup_status"] == "verified"
    missing = artifacts.backup_input_weights(JOB, tmp_path / "backup", source)
    assert not missing["backup_complete"] and missing["files"][0]["backup_status"] == "not_found"


def test_deep_dataset_mirror_path_can_be_read_for_frozen_checkpoint(tmp_path):
    source = tmp_path / "mirror"
    nested = source / ("nested" * 12) / ("checkpoint" * 8) / ("historical" * 8)
    io_folder = artifacts._io_path(nested)
    io_folder.mkdir(parents=True)
    data = b"opaque checkpoint in original long dataset path"
    (io_folder / "saved_l3_robust.net").write_bytes(data)
    job = {**JOB, "expected_checkpoint_sha256": {"3class": hashlib.sha256(data).hexdigest()}}
    result = artifacts.backup_input_weights(job, tmp_path / "backup", source, reserve_bytes=0, disk_usage=FREE)
    assert result["backup_complete"]
    assert artifacts._io_path(result["files"][0]["local_path"]).read_bytes() == data


def test_verified_shared_checkpoint_does_not_require_copy_lock(tmp_path, monkeypatch):
    source = tmp_path / "mirror"
    source.mkdir()
    data = b"immutable shared checkpoint"
    (source / "weights.net").write_bytes(data)
    job = {**JOB, "expected_checkpoint_sha256": {"4class": hashlib.sha256(data).hexdigest()}}
    first = artifacts.backup_input_weights(job, tmp_path / "backup", source, reserve_bytes=0, disk_usage=FREE)
    assert first["backup_complete"]
    monkeypatch.setattr(artifacts, "state_lock", lambda path: pytest.fail("Existing verified weights need no lock"))
    result = artifacts.backup_input_weights(job, tmp_path / "backup", source, reserve_bytes=0, disk_usage=FREE)
    assert result["backup_complete"] and result["files"][0]["backup_status"] == "verified"


def test_peer_publishing_checkpoint_during_lock_race_is_verified(tmp_path, monkeypatch):
    from contextlib import contextmanager
    source = tmp_path / "mirror"
    source.mkdir()
    data = b"immutable concurrently published checkpoint"
    (source / "weights.net").write_bytes(data)
    job = {**JOB, "expected_checkpoint_sha256": {"4class": hashlib.sha256(data).hexdigest()}}
    @contextmanager
    def peer_wins(path):
        Path(path).write_bytes(data)
        raise RuntimeError("Another process is using this deployment state")
        yield  # pragma: no cover
    monkeypatch.setattr(artifacts, "state_lock", peer_wins)
    result = artifacts.backup_input_weights(job, tmp_path / "backup", source, reserve_bytes=0, disk_usage=FREE)
    assert result["backup_complete"]
    assert result["files"][0]["backup_status"] == "verified"
    assert "error" not in result["files"][0]


def test_live_log_capture_deduplicates_by_event_and_keeps_version_provenance(tmp_path):
    first = {"job": JOB["job"], "version": 7, "events": [
        {"time": 1, "data": "start https://storage.example?sig=secret", "stream_name": "stdout"},
        {"time": 2, "data": "fit", "stream_name": "stdout"}]}
    saved = artifacts.retain_live_logs(JOB, DEPLOYMENT, tmp_path, row=first)
    repeated = {**first, "events": first["events"] + [{"time": 3, "data": "Bearer hidden", "stream_name": "stderr"}]}
    again = artifacts.retain_live_logs(JOB, DEPLOYMENT, tmp_path, row=repeated)
    data = json.loads(Path(again["manifest_path"]).read_text())
    assert saved["events"] == 2 and again["events"] == 3
    assert data["version_number"] == 7 and data["ref"] == JOB["kernel_slug"]
    assert data["source"] == "kaggle_exact_version_log_stream" and data["captured_at"]
    assert "storage.example" not in json.dumps(data) and "hidden" not in json.dumps(data)
    assert "[stderr]" in Path(again["local_path"]).read_text()
    with pytest.raises(ValueError, match="another job/version"):
        artifacts.retain_live_logs(JOB, DEPLOYMENT, tmp_path, row={**first, "version": 8})


def test_local_backups_and_log_input_sections_survive_temporarily_empty_listing(tmp_path):
    api = Api([("weights.joblib", b"model")])
    first = run(tmp_path, api, download=True, http_get=lambda *a, **k: Response([b"model"]))
    saved_path = Path(first["inventory_path"])
    first["input_weights"]["backup_complete"] = True
    first["live_log_backup"] = {"status": "captured", "events": 20}
    artifacts.write_json(saved_path, first)
    empty = run(tmp_path, Api())
    assert empty["status"] == "awaiting_publication"
    assert empty["currently_published_files"] == 0
    assert empty["downloaded_files"] == 1
    assert empty["files"][0]["backup_status"] == "verified"
    assert empty["files"][0]["currently_published"] is False
    assert empty["input_weights"]["backup_complete"]
    assert empty["live_log_backup"]["events"] == 20
    assert not empty["backup_complete"]


def test_status_network_failure_keeps_verified_backups_but_marks_stale(tmp_path, monkeypatch):
    first = run(tmp_path, Api([("report.json", b"{}")]), download=True,
                http_get=lambda *a, **k: Response([b"{}"]))
    def failed(*args):
        raise OSError("network unavailable KGAT_privatevalue https://storage.example?sig=hidden")
    monkeypatch.setattr(artifacts, "status_request", failed)
    result = run(tmp_path, Api())
    assert result["status"] == "read_error" and result["listing_stale"]
    assert result["downloaded_files"] == first["downloaded_files"] == 1
    assert result["files"][0]["backup_status"] == "verified"
    assert not result["backup_complete"]
    assert "KGAT_privatevalue" not in json.dumps(result) and "storage.example" not in json.dumps(result)


def test_repeating_pagination_token_fails_explicitly_not_infinite_loop(tmp_path):
    api = Api()
    count = []
    def repeating(request):
        count.append(request.page_token)
        return NS(files=[], next_page_token="same-token")
    api.list_kernel_files = repeating
    result = run(tmp_path, api)
    assert result["status"] == "read_error"
    assert count == [None, "same-token"]
    assert "Repeated artifact pagination token" in result["error"]["message"]


def test_live_log_capture_is_bounded_and_keeps_latest_distinct_events(tmp_path):
    row = {"job": JOB["job"], "version": 7,
           "events": [{"time": i, "data": f"event {i}"} for i in range(5)]}
    saved = artifacts.retain_live_logs(JOB, DEPLOYMENT, tmp_path, row=row, max_events=2)
    data = json.loads(Path(saved["manifest_path"]).read_text())
    assert [event["time"] for event in data["events"]] == [3, 4]
