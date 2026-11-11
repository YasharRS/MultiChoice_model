"""Concurrency and batch identity regressions; no credentials or network."""
import json
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tools import kaggle_parallel_vision as launcher
from tools import build_kaggle_gpu_account_probe as builder
from tools.kaggle_account_quota import account_profiles
from tools import kaggle_gpu_qualification as qualification


def jobs(count=7):
    return [dict(job=f"probe-{i}", account=f"account{i}", profile=f"account{i}",
                 kernel_slug=f"account{i}/probe") for i in range(count)]


def test_all_seven_accounts_reach_the_preflight_barrier_together(tmp_path, monkeypatch):
    manifest = dict(schema="parallel_vision_jobs_v1", run_id="parallel", jobs=jobs())
    path, state = tmp_path / "jobs.json", tmp_path / "deployment.json"
    launcher.write_json(path, manifest)
    monkeypatch.setattr(launcher, "registered_profiles", lambda: {j["profile"]: {} for j in manifest["jobs"]})
    barrier = Barrier(7, timeout=5)

    def preflight(job, previous, state_path):
        barrier.wait()
        return dict(ok=True, account=job["account"])

    monkeypatch.setattr(launcher, "preflight_one", preflight)
    assert launcher.execute(SimpleNamespace(jobs=path, state=state, action="preflight")) == 0
    saved = json.loads(state.read_text())
    assert all(j["preflight"]["ok"] for j in saved["jobs"].values())
    assert saved["parallelism"]["local_workers"] == saved["parallelism"]["accounts"] == 7


@pytest.mark.parametrize("kind", ["duplicate_name", "duplicate_name_case", "duplicate_ref", "shared_profile", "wrong_owner", "changed_state"])
def test_ambiguous_batch_is_rejected_before_any_submission(tmp_path, monkeypatch, kind):
    batch = jobs(2)
    state = dict(run_id="parallel", jobs={})
    if kind == "duplicate_name":batch[1]["job"] = batch[0]["job"]
    if kind == "duplicate_name_case":batch[1]["job"] = batch[0]["job"].upper()
    if kind == "duplicate_ref":batch[1].update(account=batch[0]["account"], kernel_slug=batch[0]["kernel_slug"])
    if kind == "shared_profile":batch[1]["profile"] = batch[0]["profile"]
    if kind == "wrong_owner":batch[1]["kernel_slug"] = "other/probe"
    if kind == "changed_state":state["jobs"][batch[0]["job"]] = dict(ref="account0/other")
    jp, sp = tmp_path / "jobs.json", tmp_path / "deployment.json"
    launcher.write_json(jp, dict(schema="parallel_vision_jobs_v1", run_id="parallel", jobs=batch))
    launcher.write_json(sp, state)
    submit = Mock()
    monkeypatch.setattr(launcher, "submit_one", submit)
    monkeypatch.setattr(launcher, "registered_profiles", lambda: {j["profile"]: {} for j in batch})
    with pytest.raises(ValueError):
        launcher.execute(SimpleNamespace(jobs=jp, state=sp, action="submit"))
    submit.assert_not_called()


def test_empty_batch_and_unregistered_profile_are_rejected():
    with pytest.raises(ValueError, match="nonempty"):
        launcher.validate_batch(dict(jobs=[]), {})
    with pytest.raises(ValueError, match="not registered"):
        launcher.validate_batch(dict(jobs=jobs(1)), {}, profiles={})


def test_personal_alias_cannot_silently_target_a_different_account():
    job = dict(job="probe", account="wrong", profile="personal", kernel_slug="wrong/probe")
    with pytest.raises(ValueError, match="different account"):
        launcher.validate_batch(dict(jobs=[job]), {}, profiles=dict(personal=dict(name="personal")))


def test_newly_failed_account_blocks_the_whole_submit_batch_before_any_remote_save(tmp_path, monkeypatch):
    batch = jobs(2)
    jp, sp, registry = tmp_path / "jobs.json", tmp_path / "state.json", tmp_path / "qualification.json"
    launcher.write_json(jp, dict(schema="parallel_vision_jobs_v1", run_id="parallel", jobs=batch))
    launcher.write_json(sp, dict(run_id="parallel", jobs={j["job"]: dict(preflight=dict(ok=True)) for j in batch}))
    launcher.write_json(registry, dict(schema=qualification.SCHEMA, accounts=dict(account1=dict(profile="account1", status="failed"))))
    monkeypatch.setattr(qualification, "REGISTRY", registry)
    monkeypatch.setattr(launcher, "registered_profiles", lambda: {j["profile"]: {} for j in batch})
    monkeypatch.setattr(launcher, "prepare_job", lambda job: (dict(enable_gpu=True), "source", "fingerprint"))
    submit = Mock()
    monkeypatch.setattr(launcher, "submit_one", submit)
    with pytest.raises(RuntimeError, match="failed its last real CUDA"):
        launcher.execute(SimpleNamespace(jobs=jp, state=sp, action="submit"))
    submit.assert_not_called()


def test_probe_builder_discovers_all_profiles_including_personal_alias(tmp_path, monkeypatch, capsys):
    profiles = {a: dict(name=a, role="compute") for a in
                ("yasharrs", "yshahir", "aahm18766", "ibrainbytes", "barekati77")}
    profiles.update(personal=dict(name="personal"), thisisyrs=dict(name="thisisyrs", role="backup"))
    monkeypatch.setattr(builder, "ROOT", tmp_path)
    monkeypatch.setattr(builder, "registered_profiles", lambda: profiles)
    monkeypatch.setattr(builder, "account_profiles", lambda p=None: account_profiles(profiles if p is None else p))
    assert builder.main(["--round-id", "20261111t160000z", "--all-accounts"]) == 0
    prepared = json.loads(capsys.readouterr().out)
    manifest = json.loads(Path(prepared["jobs"]).read_text())
    assert len(manifest["jobs"]) == 7
    assert next(j for j in manifest["jobs"] if j["account"] == "yasharrshahir")["profile"] == "personal"
    for job in manifest["jobs"]:
        metadata, _, _ = launcher.prepare_job(job)
        assert metadata["is_private"] is True and metadata["enable_gpu"] is True
        assert not metadata["dataset_sources"] and not job["human_data_uploaded"]


def test_probe_selection_is_validated_before_creating_any_package(tmp_path, monkeypatch):
    monkeypatch.setattr(builder, "ROOT", tmp_path)
    monkeypatch.setattr(builder, "registered_profiles", lambda: {"yasharrs": dict(name="yasharrs")})
    with pytest.raises(ValueError, match="registered"):
        builder.build("short", ["yasharrs", "unknown"])
    with pytest.raises(ValueError, match="Unique"):
        builder.build("short", [])
    assert not (tmp_path / "dist").exists()
