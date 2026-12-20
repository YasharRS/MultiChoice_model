from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
import json
from zipfile import ZipFile

import pytest

from tools import kaggle_operator_handoff as handoff
from tools import kaggle_operator_probe as probe
from tools import kaggle_portal_cli as cli
from tools.build_kaggle_operator_smoke import NOTEBOOK_FILE, PROBE_FILES, build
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
    refs = {owner: f"{owner}/previous" for owner in GOAL36_ACCOUNTS}
    primary = build(root, "20261111t091438z", refs)
    artifacts = json.loads((root / "operator-smoke.json").read_text(encoding="utf-8"))
    packages = artifacts["packages"]
    assert [row["owner"] for row in packages] == list(GOAL36_ACCOUNTS)
    for row in packages:
        archive = root / row["archive"]
        assert sha256(archive.read_bytes()).hexdigest() == row["sha256"]
        with ZipFile(archive) as package:
            assert set(package.namelist()) == {
                NOTEBOOK_FILE, "kernel-metadata.json", "README.txt", "tools/__init__.py", probe.CONFIG, *PROBE_FILES,
            }
            notebook = package.read(NOTEBOOK_FILE)
            metadata = json.loads(package.read("kernel-metadata.json"))
            assert sha256(notebook).hexdigest() == artifacts["notebook_sha256"]
            assert metadata["id"] == row["ref"] == row["owner"] + "/" + metadata["title"].lower().replace(" ", "-")
            assert metadata["is_private"] and metadata["enable_gpu"] and not metadata["enable_internet"]
            assert all(metadata[key] == [] for key in ("dataset_sources", "kernel_sources", "competition_sources", "model_sources"))
            config = json.loads(package.read(probe.CONFIG))
            assert config == dict(account=row["owner"], profile=probe.probe_profile(row["owner"]), ref=refs[row["owner"]])
            compile("".join(json.loads(notebook)["cells"][0]["source"]), NOTEBOOK_FILE, "exec")
    launcher = json.loads((root / "viewer-jobs.json").read_text(encoding="utf-8"))
    assert launcher["jobs"] == [primary]
    assert primary["account"] == "yasharrs"


def test_owner_probe_uses_personal_profile_without_default_credentials_or_raw_errors(monkeypatch):
    def status(job, *, allow_default_legacy):
        assert job == dict(account="yasharrshahir", profile="personal", kernel_slug="yasharrshahir/test")
        assert allow_default_legacy is False
        return dict(latest_status=None, error_kind="forbidden", error="raw upstream message")

    def quota(account, profile, *, allow_default_legacy):
        assert (account, profile, allow_default_legacy) == ("yasharrshahir", "personal", False)
        return dict(remaining_hours=17.5)

    monkeypatch.setattr(probe, "read_status", status)
    monkeypatch.setattr(probe, "read_quota", quota)
    report = probe.probe("yasharrshahir", "personal", "yasharrshahir/test")
    assert report["status_error"] == "forbidden" and report["remaining_gpu_hours"] == 17.5
    assert "raw upstream message" not in json.dumps(report)
    with pytest.raises(ValueError):
        probe.probe("yasharrshahir", "personal", "yshahir/test")


@pytest.mark.parametrize(("error", "kind"), [
    (RuntimeError("401 Unauthorized"), "authentication"),
    (RuntimeError("Permission 'kernels.get' was denied"), "forbidden"),
    (FileNotFoundError("Missing local profile credentials"), "local"),
])
def test_owner_probe_error_categories(error, kind):
    assert cli.query_error(error) == kind


def test_owner_probe_can_use_isolated_personal_oauth_cache_without_refresh(tmp_path, monkeypatch):
    directory = tmp_path / ".kaggle-personal"
    directory.mkdir()
    cached = directory / "credentials.json"
    cached.write_text(json.dumps(dict(access_token="owner-cache-fixture", refresh_token="never-forward")), encoding="utf-8")
    monkeypatch.setattr(cli.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(cli, "registered_profiles", lambda: {"personal": dict(config_dir="personal")})
    checks = []
    monkeypatch.setattr(cli, "_check_cached_owner_token", lambda token, account: checks.append((token, account)))
    env = cli.isolated_environment("yasharrshahir", "personal", allow_default_legacy=False)
    assert checks == [("owner-cache-fixture", "yasharrshahir")]
    assert env["KAGGLE_API_TOKEN"] == "owner-cache-fixture"
    assert "never-forward" not in env.values()
    assert json.loads(cached.read_bytes())["refresh_token"] == "never-forward"


def test_gpu_overlap_requires_downloaded_evidence_and_distinct_owners(tmp_path):
    def gpu(start, finish):
        return dict(status="passed", devices=[dict(index=0, name="Tesla T4", checksum=1240)],
                    started_at_utc=f"2026-11-11T09:00:{start}+00:00", measured_at_utc=f"2026-11-11T09:00:{finish}+00:00",
                    nvidia_smi=["0, Tesla T4", "0, Tesla T4"])

    first = gpu("00", "20")
    second = gpu("08", "28")
    assert handoff.validate_cuda_artifact(json.dumps(first).encode())["devices"] == ["Tesla T4"]
    with pytest.raises(ValueError):
        handoff.validate_cuda_artifact(json.dumps(dict(first, nvidia_smi=["0, Other", "0, Other"])).encode())
    proofs = {"yasharrs/test": first, "yshahir/test": second, "yshahir/second": second}
    store = handoff.OperatorReceipts(
        tmp_path / "runs.json", GOAL36_ACCOUNTS,
        check=lambda ref, version: dict(kaggle_status="COMPLETE", last_check="verified", verified_at=first["measured_at_utc"]),
        cuda=lambda ref, version: handoff.validate_cuda_artifact(json.dumps(proofs[ref]).encode()),
    )
    for ref in proofs:
        store.register(dict(ref=ref, version=1, owner_status="COMPLETE"))
    assert store.snapshot()["gpu_overlap"] is None
    for ref in reversed(proofs):
        result = store.refresh(dict(ref=ref, version=1))
        if ref.startswith("yshahir"):
            assert result["gpu_overlap"] is None
    assert result["gpu_overlap"]["accounts"] == ["yasharrs", "yshahir"]
    assert result["gpu_overlap"]["seconds"] == 12
