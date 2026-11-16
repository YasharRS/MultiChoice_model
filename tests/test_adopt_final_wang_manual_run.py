import json
from types import SimpleNamespace

import pytest

from tools import adopt_final_wang_manual_run as manual
from tools.kaggle_parallel_vision import notebook_fingerprint, write_json
from tools.run_t11_confidence_r10 import bind


REF = "operator/exact-wang"
DATA = "operator/exact-capsule"
IMAGE = "gcr.io/kaggle-private-byod/python@sha256:" + "a"*64


def test_operator_link_matches_only_assigned_kaggle_notebook():
    assert manual.operator_ref(f"https://www.kaggle.com/code/{REF}/edit/run/987?scriptVersionId=987", REF) == REF
    assert manual.operator_ref(REF, REF) == REF
    with pytest.raises(ValueError, match="official HTTPS"):
        manual.operator_ref(f"https://example.org/code/{REF}", REF)
    with pytest.raises(RuntimeError, match="assigned owner/slug"):
        manual.operator_ref("operator/another-wang", REF)


def test_remote_metadata_rejects_wrong_image_saved_version_and_extra_input():
    blob = SimpleNamespace(source=json.dumps({"cells": [{"cell_type": "code", "source": "print(1)"}]}))
    shard = SimpleNamespace(fingerprint=notebook_fingerprint(blob.source), job=dict(kernel_slug=REF,
                            required_docker_image=IMAGE, required_nvcc_version="12.8.93", bundle_input={"ref": DATA}))
    meta = SimpleNamespace(ref=REF, is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=True,
                           current_version_number=1, docker_image=IMAGE, machine_shape="NvidiaTeslaT4",
                           dataset_data_sources=[DATA+"/1"], kernel_data_sources=[], competition_data_sources=[],
                           model_data_sources=[])
    existing = SimpleNamespace(blob=blob, metadata=meta)
    local = dict(machine_shape="NvidiaTeslaT4", enable_internet=True)
    assert manual.remote_metadata(shard, existing, local) == REF
    meta.docker_image = IMAGE.replace("a"*64, "b"*64)
    with pytest.raises(ValueError, match="Docker image differs"):
        manual.remote_metadata(shard, existing, local)
    meta.docker_image = IMAGE
    meta.current_version_number = 2
    with pytest.raises(ValueError, match="saved v1 source"):
        manual.remote_metadata(shard, existing, local)
    meta.current_version_number = 1
    meta.dataset_data_sources.append("operator/another")
    with pytest.raises(ValueError, match="only the assigned private dataset"):
        manual.remote_metadata(shard, existing, local)


def test_adoption_commits_local_proof_audit_and_monitor_then_resumes_without_readback(tmp_path, monkeypatch):
    job = dict(job="exact", account="operator", kernel_slug=REF)
    state = tmp_path / "deployment.json"
    write_json(state, {"jobs": {"exact": {"ref": REF, "version_number": None}}})
    record = dict(submission_intent=False)
    events = []
    shard = SimpleNamespace(job=job, work=tmp_path, state=state, initial_state=bind(state),
                            preparation={"sha256": "prepared"}, jobs_binding={"sha256": "manifest"},
                            fingerprint="fingerprint", saved=lambda: manual.read(state)["jobs"]["exact"])

    def inspect(requested):
        assert requested is shard
        events.append("inspect")
        return dict(schema=manual.SCHEMA, operator_started=True, preparation=shard.preparation,
                    jobs_manifest=shard.jobs_binding, ref=REF, preflight={"ok": True},
                    official_saved=dict(ref=REF, version_number=1, kernel_id=17, source_fingerprint=shard.fingerprint,
                                        status="RUNNING"))

    def stamp(status, **fields):
        assert shard.saved()["version_number"] is None
        assert manual.checked(fields["manual_adoption"]) == tmp_path/"manual_adoption_01.json"
        record.update(status=status, **fields)
        events.append("stamp")

    def audit():
        assert shard.saved()["version_number"] == 1 and shard.saved()["preflight"]["ok"] is True
        events.append("audit")

    controller = SimpleNamespace(record=record, stamp=stamp, exact_saved=lambda: events.append("exact"),
                                 audit=audit, monitor=lambda _: events.append("monitor") or True)
    monkeypatch.setattr(manual, "RUNS", tmp_path)
    monkeypatch.setattr(manual, "inspect_exact", inspect)
    monkeypatch.setattr(manual, "CandidateController", lambda _: controller)
    assert manual.adopt(shard, REF, check_only=True)
    assert events == ["inspect"]
    assert not (tmp_path/"manual_adoption_01.json").exists()
    assert manual.adopt(shard, REF, adopt_only=True)
    assert events == ["inspect", "inspect", "stamp", "exact", "audit"]
    assert manual.adopt(shard, REF)
    assert events[-3:] == ["exact", "audit", "monitor"]
    assert events.count("inspect") == 2
    assert shard.saved()["operator_started"] is True
