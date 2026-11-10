from pathlib import Path

import pytest

import tools.prepare_goal37_temporal_run as wrapper
from tools.kaggle_parallel_vision import write_json
from tools.protected_kinetic_api import bind
from tools.review_goal37_temporal_preparation import review


def workspace(monkeypatch, tmp_path):
    root, work = tmp_path / "repo", tmp_path / "work"
    root.mkdir()
    work.mkdir()
    monkeypatch.setattr(wrapper, "ROOT", root)
    monkeypatch.setattr(wrapper, "WORK", work)
    return root, work


def test_partial_run_is_never_rebuilt(monkeypatch, tmp_path):
    _, work = workspace(monkeypatch, tmp_path)
    (work / "kaggle_parallel_vision/goal37-temporal-contrast-20261111t120000z").mkdir(parents=True)
    monkeypatch.setattr(wrapper, "build", lambda *args, **kwargs: pytest.fail("Existing run was rebuilt"))
    with pytest.raises(FileExistsError, match="existing or partial"):
        wrapper.prepare(tmp_path / "registration.json", "20261111t120000z", work / "execution/products/preparation.json")


def test_product_binds_canonical_preparation_and_review(monkeypatch, tmp_path):
    _, work = workspace(monkeypatch, tmp_path)
    registration = tmp_path / "registration.json"
    write_json(registration, dict(schema="test"))
    canonical = work / "kaggle_parallel_vision/goal37-temporal-contrast-20261111t120000z"

    def builder(stamp, registered, accounts):
        assert accounts == 3 and registered == registration
        canonical.mkdir(parents=True)
        write_json(canonical / "preparation.json",
                   dict(jobs_manifest=dict(path="jobs", sha256="manifest"),
                        state=dict(path="state", sha256="prepared"), new_native_paths=300))

    def reviewer(preparation, report):
        assert preparation == canonical / "preparation.json"
        value = dict(status="verified_not_submitted", all_not_submitted=True)
        write_json(report, value)
        return value

    monkeypatch.setattr(wrapper, "build", builder)
    monkeypatch.setattr(wrapper, "review", reviewer)
    product = work / "execution/products/native_preparation.json"
    value = wrapper.prepare(registration, "20261111t120000z", product)
    assert value["status"] == "prepared_and_reviewed"
    assert value["preparation"] == bind(canonical / "preparation.json")
    assert value["independent_review"] == bind(canonical / "secondary_offline_input_review_01.json")
    assert value["new_remote_submissions"] == 0
    with pytest.raises(FileExistsError, match="existing preparation product"):
        wrapper.prepare(registration, "20261111t120000z", product)


def test_review_preserves_existing_receipt(tmp_path):
    output = tmp_path / "review.json"
    output.write_text("preserved")
    with pytest.raises(FileExistsError):
        review(tmp_path / "missing-preparation.json", output)
    assert output.read_text() == "preserved"
