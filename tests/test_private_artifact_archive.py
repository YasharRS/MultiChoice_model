from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import pytest

from tools import private_artifact_archive as archive


def save(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def fixture_plan(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    downloads = tmp_path / "Downloads"
    downloads.mkdir()
    source = downloads / "neural_outputs.zip"
    with zipfile.ZipFile(source, "w") as z:
        z.writestr("native/result.json", '{"choices": [0, 1]}')
    dependency = tmp_path / "active.json"
    save(dependency, {"bundle": "current-native-source.zip"})
    path = tmp_path / "plan.json"
    value = archive.plan(path, files=[source], allowed_roots=[downloads], dependency_roots=[dependency],
                         account="yasharrs", dataset="yasharrs/neural-cold-storage-test")
    return path, value, source, dependency


def verification(plan_path, value):
    return dict(schema=archive.VERIFIED, plan=archive.bind(plan_path), all_files_verified=True,
                verified_at=datetime.now(timezone.utc).isoformat(),
                remote=dict(dataset=value["dataset"], version=1, is_private=True),
                verified_files=[{k: r[k] for k in ("remote_name", "bytes", "sha256")}
                                for r in [value["remote_index"], *value["files"]]])


def test_plan_copies_no_payload_and_remote_index_has_no_local_paths(tmp_path, monkeypatch):
    path, value, source, _ = fixture_plan(tmp_path, monkeypatch)
    assert value["source_copy_created"] is False
    assert value["total_payload_bytes"] == source.stat().st_size
    assert str(tmp_path) not in Path(value["remote_index"]["local_path"]).read_text()
    assert archive.validate_plan(path)[0] == value
    with pytest.raises(ValueError, match="overwrite"):
        archive.plan(path)


def test_plan_exact_legacy_index_and_local_hash(tmp_path, monkeypatch):
    path, value, source, _ = fixture_plan(tmp_path, monkeypatch)
    legacy = tmp_path / "legacy.json"
    save(legacy, dict(schema="private_inactive_neural_exports_archive_v1", is_private=True,
                      version=1, dataset=value["dataset"], files=value["files"]))
    result = archive.plan(tmp_path / "legacy-plan.json", index=legacy)
    assert result["files"] == value["files"]
    assert result["remote_index"]["sha256"] == archive.sha(legacy)
    source.write_bytes(b"altered")
    with pytest.raises(ValueError):
        archive.plan(tmp_path / "bad-plan.json", index=legacy)


@pytest.mark.parametrize("member,content", [
    ("../outside.txt", "safe"), ("C:/outside.txt", "safe"),
    ("raw/participant.json", "safe"), ("kaggle.json", "safe"),
    ("source.py", "KGAT_" + "a" * 32),
])
def test_unsafe_or_raw_human_zip_is_rejected(tmp_path, member, content):
    path = tmp_path / "archive.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(member, content)
    with pytest.raises(ValueError):
        archive.audit_payload(path)


def test_source_containment_and_changed_local_bytes(tmp_path, monkeypatch):
    path, value, source, _ = fixture_plan(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="escapes"):
        archive.safe_path(source, [tmp_path / "elsewhere"])
    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        archive.validate_plan(path)
    # A remote restore remains possible when local export copies no longer exist.
    source.unlink()
    assert archive.validate_plan(path, local=False)[0] == value


def test_stream_sha_requires_complete_exact_bytes_and_can_restore_without_copy(tmp_path):
    payload = b"neural activity"
    row = dict(remote_name="payload-test.bin", bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
    response = SimpleNamespace(status_code=200, iter_content=lambda _: iter([payload[:3], payload[3:]]))
    sink = io.BytesIO()
    assert archive.stream_hash(response, row, sink)["sha256"] == row["sha256"]
    assert sink.getvalue() == payload
    for invalid in (payload[:-1], payload + b"x", b"x" * len(payload)):
        response = SimpleNamespace(status_code=200, iter_content=lambda _, value=invalid: iter([value]))
        with pytest.raises(ValueError):
            archive.stream_hash(response, row)


def test_remote_inventory_follows_all_pages_and_rejects_repeated_tokens():
    rows = [dict(remote_name="one", bytes=1), dict(remote_name="two", bytes=2)]
    value = dict(dataset="yasharrs/archive-example")
    types = {key: SimpleNamespace for key in ("ApiGetDatasetRequest", "ApiListDatasetFilesRequest")}
    class API:
        repeat = False
        def get_dataset(self, _):
            return SimpleNamespace(ref=value["dataset"], is_private=True, current_version_number=1)
        def list_dataset_files(self, query):
            page2 = getattr(query, "page_token", None)
            return SimpleNamespace(dataset_files=[SimpleNamespace(name="two" if page2 else "one", total_bytes=2 if page2 else 1)],
                                   next_page_token="next" if not page2 or self.repeat else None)
    api = API()
    assert archive.remote_inventory(api, value, rows, types)["pages"] == 2
    api.repeat = True
    with pytest.raises(ValueError, match="Repeated"):
        archive.remote_inventory(api, value, rows, types)


@pytest.mark.parametrize("private,version", [(False, 1), (True, 2)])
def test_public_or_changed_version_is_rejected(private, version):
    api = SimpleNamespace(get_dataset=lambda _: SimpleNamespace(ref="yasharrs/archive-example", is_private=private,
                                                                current_version_number=version))
    with pytest.raises(ValueError, match="privacy"):
        archive.remote_inventory(api, dict(dataset="yasharrs/archive-example"), [], {"ApiGetDatasetRequest": SimpleNamespace})


def test_reclaim_review_requires_fresh_all_files_and_no_active_dependency(tmp_path, monkeypatch):
    path, value, source, dependency = fixture_plan(tmp_path, monkeypatch)
    verified = tmp_path / "verified.json"
    proof = verification(path, value)
    save(verified, proof)
    review = archive.reclamation_review(path, verified, tmp_path / "review.json")
    assert review["target_bytes"] == source.stat().st_size
    assert review["recursive_removal_allowed"] is False
    assert source.is_file()  # Review itself never removes.
    save(dependency, {"bundle": source.name})
    with pytest.raises(ValueError, match="referenced"):
        archive.reclamation_review(path, verified, tmp_path / "referenced.json")
    save(dependency, {})
    proof["verified_at"] = (datetime.now(timezone.utc) - timedelta(minutes=11)).isoformat()
    save(verified, proof)
    with pytest.raises(ValueError, match="Fresh"):
        archive.reclamation_review(path, verified, tmp_path / "stale.json")


def test_reclaim_review_rejects_incomplete_or_unbound_remote_verification(tmp_path, monkeypatch):
    path, value, _, _ = fixture_plan(tmp_path, monkeypatch)
    proof = verification(path, value)
    proof["verified_files"].pop()
    verified = tmp_path / "verified.json"
    save(verified, proof)
    with pytest.raises(ValueError, match="every planned byte"):
        archive.reclamation_review(path, verified, tmp_path / "incomplete.json")


def test_request_url_is_never_in_download_receipt():
    content = b"abc"
    row = dict(remote_name="x", bytes=3, sha256=hashlib.sha256(content).hexdigest())
    class Response:
        status_code = 200
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def iter_content(self, _): return iter([content])
    api = SimpleNamespace(download_dataset=lambda _: SimpleNamespace(url="https://storage.test/file?secret=do-not-persist"))
    result = archive.download(api, dict(dataset="yasharrs/archive-example"), row,
                              {"ApiDownloadDatasetRequest": SimpleNamespace}, lambda *args, **kwargs: Response())
    assert "secret" not in json.dumps(result)


def test_work_export_reclamation_requires_exact_contained_approval(tmp_path, monkeypatch):
    path, value, source, dependency = fixture_plan(tmp_path, monkeypatch)
    work = tmp_path / "work"
    work.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(archive, "ROOT", repo)
    target = work / "inactive_visual_export.zip"
    target.write_bytes(source.read_bytes())
    plan_path = tmp_path / "work-plan.json"
    value = archive.plan(plan_path, files=[target], allowed_roots=[work], dependency_roots=[dependency],
                         account="yasharrs", dataset="yasharrs/visual-cold-storage-test")
    verified = tmp_path / "verified.json"
    save(verified, verification(plan_path, value))
    with pytest.raises(ValueError, match="explicitly approved"):
        archive.reclamation_review(plan_path, verified, tmp_path / "no-approval.json")
    result = archive.reclamation_review(plan_path, verified, tmp_path / "approved.json", approved_work_exports=[target])
    assert result["approved_work_exports"] == [str(target)]
    assert target.is_file()
    with pytest.raises(ValueError, match="contained ZIP"):
        archive.reclamation_review(plan_path, verified, tmp_path / "outside.json", approved_work_exports=[source])

def test_resumable_upload_probes_the_same_session_and_sends_exact_remaining_bytes(tmp_path):
    from requests.exceptions import ConnectionError

    chunk = archive.UPLOAD_CHUNK_BYTES
    payload = bytes(range(256)) * (chunk // 256) + b"archive-tail"
    source = tmp_path / "archive.bin"
    source.write_bytes(payload)
    url = "https://storage.test/upload?private=live-in-memory"
    accepted = bytearray()
    responses = []
    progress = []

    def put(target, *, data, headers, timeout, allow_redirects):
        assert target == url and timeout == archive.UPLOAD_TIMEOUT and allow_redirects is False
        assert headers["Content-Length"] == str(len(data)) and len(data) <= chunk
        content_range = headers["Content-Range"]
        responses.append(content_range)
        if len(responses) == 1:
            assert data == payload[:chunk]
            accepted.extend(data[:chunk-256])
            raise ConnectionError(url)
        if content_range == f"bytes */{len(payload)}":
            assert not data
            return SimpleNamespace(status_code=308, headers={"Range": f"bytes=0-{len(accepted)-1}"})
        start = len(accepted)
        assert content_range == f"bytes {start}-{len(payload)-1}/{len(payload)}"
        assert data == payload[start:]
        accepted.extend(data)
        return SimpleNamespace(status_code=201, headers={})

    assert archive.transfer_resumable_blob(url, source, len(payload), put=put, on_progress=progress.append) == len(payload)
    assert bytes(accepted) == payload and progress == [chunk-256, len(payload)]
    assert len(responses) == 3 and list(tmp_path.iterdir()) == [source]


@pytest.mark.parametrize("status,response_range,error", [
    (200, None, "completion before"),
    (308, "bytes=0-8", "outside the transmitted"),
    (308, "bytes=2-3", "invalid acknowledged"),
    (305, None, "HTTP 305"),
])
def test_resumable_upload_refuses_premature_or_untrusted_ack(tmp_path, monkeypatch, status, response_range, error):
    source = tmp_path / "archive.bin"
    source.write_bytes(b"abcdefghij")
    monkeypatch.setattr(archive, "UPLOAD_CHUNK_BYTES", 4)
    headers = {"Range": response_range} if response_range else {}
    calls = []

    def put(*args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace(status_code=status, headers=headers)

    with pytest.raises(RuntimeError, match=error):
        archive.transfer_resumable_blob("https://storage.test/resume", source, 10, put=put)
    assert len(calls) == 1


def test_resumable_upload_bounds_uncertain_probes_without_exposing_signed_url(tmp_path):
    from requests.exceptions import ConnectionError

    source = tmp_path / "archive.bin"
    source.write_bytes(b"payload")
    url = "https://storage.test/upload?private=do-not-persist"
    requests = []

    def put(target, *, headers, **kwargs):
        requests.append(headers["Content-Range"])
        raise ConnectionError(target)

    with pytest.raises(RuntimeError, match="could not be reconciled") as error:
        archive.transfer_resumable_blob(url, source, 7, put=put)
    assert url not in str(error.value) and error.value.__cause__ is None and error.value.__suppress_context__
    assert requests == ["bytes 0-6/7"] + ["bytes */7"] * archive.UPLOAD_STALL_LIMIT


def test_resumable_upload_does_not_spin_when_no_bytes_are_acknowledged(tmp_path):
    source = tmp_path / "archive.bin"
    source.write_bytes(b"payload")
    requests = []

    def put(target, *, headers, **kwargs):
        requests.append(headers["Content-Range"])
        return SimpleNamespace(status_code=308, headers={})

    with pytest.raises(RuntimeError, match="did not acknowledge progress"):
        archive.transfer_resumable_blob("https://storage.test/resume", source, 7, put=put)
    assert requests == ["bytes 0-6/7"] * archive.UPLOAD_STALL_LIMIT
