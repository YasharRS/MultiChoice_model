from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
import json
from zipfile import ZipFile

import pytest

from tools import kaggle_operator_handoff as handoff
from tools.build_kaggle_operator_smoke import NOTEBOOK_FILE, build
from tools.research_dashboard import GOAL36_ACCOUNTS


def test_six_owner_receipts_keep_exact_versions_and_use_one_viewer(tmp_path, monkeypatch):
    calls = []
    stamp = "2026-11-11T09:00:00+00:00"
    client = object()

    @contextmanager
    def account(job, *, timeout):
        assert job == {"account": "yasharrs", "profile": "yasharrs"}
        yield client

    def status_request(connection, job, version):
        assert connection is client
        calls.append((job["kernel_slug"], version))
        return {"status": "COMPLETE" if version % 2 == 0 else "RUNNING", "checked_at": stamp}

    monkeypatch.setattr(handoff, "account_client", account)
    monkeypatch.setattr(handoff, "status_request", status_request)
    path = tmp_path / "runs.json"
    store = handoff.OperatorReceipts(path, GOAL36_ACCOUNTS)
    targets = [dict(ref=f"{owner}/test", version=index) for index, owner in enumerate(GOAL36_ACCOUNTS, 1)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(store.register, targets))
    assert len(store.snapshot()["runs"]) == 6
    assert not calls
    for target in targets:
        store.refresh(target)
    store.register(targets[0])
    assert calls == [(target["ref"], target["version"]) for target in targets]
    persisted = handoff.OperatorReceipts(path, GOAL36_ACCOUNTS).snapshot()
    assert persisted["viewer"] == "yasharrs"
    assert {(row["ref"], row["version"], row["kaggle_status"], row["verified_at"]) for row in persisted["runs"]} == {
        (t["ref"], t["version"], "COMPLETE" if t["version"] % 2 == 0 else "RUNNING", stamp) for t in targets
    }


def test_owner_status_and_last_verified_status_survive_an_access_error(tmp_path):
    def available(ref, version):
        return {"kaggle_status": "RUNNING", "last_check": "verified", "verified_at": "2026-11-11T09:00:00+00:00"}

    def inaccessible(ref, version):
        raise RuntimeError("private upstream detail")

    path = tmp_path / "runs.json"
    target = dict(ref="yshahir/test", version=1)
    store = handoff.OperatorReceipts(path, GOAL36_ACCOUNTS, check=available)
    owner_row = store.register(dict(target, owner_status="QUEUED"))["runs"][0]
    assert owner_row["owner_status"] == "QUEUED"
    assert owner_row["verified_at"] is None and owner_row["kaggle_status"] is None
    first = store.refresh(target)["runs"][0]
    store.register(dict(target, owner_status="COMPLETE"))
    row = handoff.OperatorReceipts(path, GOAL36_ACCOUNTS, check=inaccessible).refresh(target)["runs"][0]
    assert row["last_check"] == "unavailable"
    assert row["kaggle_status"] == first["kaggle_status"] == "RUNNING"
    assert row["verified_at"] == first["verified_at"]
    assert row["owner_status"] == "COMPLETE" and row["owner_reported_at"]
    assert row["registered_at"] == owner_row["registered_at"]
    assert "private upstream detail" not in path.read_text(encoding="utf-8")


@pytest.mark.parametrize("target", [
    {"ref": "other/test", "version": 1},
    {"ref": "yasharrs/test/2", "version": 1},
    {"ref": "yasharrs/test", "version": True},
    {"ref": "yasharrs/test", "version": "1"},
    {"ref": "yasharrs/test", "version": 0},
    {"ref": "yasharrs/test", "version": 1, "api_key": "dummy-secret"},
    {"ref": "yasharrs/test", "version": 1, "owner_status": "verified"},
])
def test_invalid_receipt_does_not_write(tmp_path, target):
    path = tmp_path / "runs.json"
    store = handoff.OperatorReceipts(path, GOAL36_ACCOUNTS)
    with pytest.raises(ValueError):
        store.register(target)
    assert not path.exists()


def test_six_packages_have_identical_private_notebooks_and_one_local_submission_manifest(tmp_path):
    root = tmp_path / "round"
    primary = build(root, "20261111t091438z")
    artifacts = json.loads((root / "operator-smoke.json").read_text(encoding="utf-8"))
    packages = artifacts["packages"]
    assert [row["owner"] for row in packages] == list(GOAL36_ACCOUNTS)
    for row in packages:
        archive = root / row["archive"]
        assert sha256(archive.read_bytes()).hexdigest() == row["sha256"]
        with ZipFile(archive) as package:
            assert set(package.namelist()) == {NOTEBOOK_FILE, "kernel-metadata.json", "README.txt"}
            notebook = package.read(NOTEBOOK_FILE)
            metadata = json.loads(package.read("kernel-metadata.json"))
            assert sha256(notebook).hexdigest() == artifacts["notebook_sha256"]
            assert metadata["id"] == row["ref"] == row["owner"] + "/" + metadata["title"].lower().replace(" ", "-")
            assert metadata["is_private"] and metadata["enable_gpu"] and not metadata["enable_internet"]
            assert all(metadata[key] == [] for key in ("dataset_sources", "kernel_sources", "competition_sources", "model_sources"))
            compile("".join(json.loads(notebook)["cells"][0]["source"]), NOTEBOOK_FILE, "exec")
    launcher = json.loads((root / "viewer-jobs.json").read_text(encoding="utf-8"))
    assert launcher["jobs"] == [primary]
    assert primary["account"] == "yasharrs"
