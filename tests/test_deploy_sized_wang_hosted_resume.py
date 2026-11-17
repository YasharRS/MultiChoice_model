from contextlib import contextmanager
from datetime import timedelta
import json
from types import SimpleNamespace

import pytest

from tools import deploy_sized_wang_hosted_resume as deployment


@pytest.fixture
def scenario(tmp_path, monkeypatch):
    root = tmp_path / "authorized"
    root.mkdir()
    notebook = root / "resume.ipynb"
    notebook.write_text(json.dumps(dict(metadata={"kernelspec": {"name": "python3"}},
        cells=[dict(cell_type="code", source="print('resuming exact checkpoint')")])), encoding="utf-8")
    capsule = root / "t11_input.bin"
    capsule.write_bytes(b"synthetic aggregate-only data")
    handoff = root / "handoff.json"
    handoff.write_text("{}", encoding="utf-8")
    parent = dict(ref="sandbox/prior", version=1, owner="sandbox", is_private=True)
    local = dict(task="3class", handoff=deployment.bind(handoff), required_checkpoint_attachment=parent,
                parent_pin=dict(profile="sandbox", source_fingerprint="a" * 64),
                required_input_dataset=dict(ref="sandbox/test-input", version=1, is_private=True),
                input_capsule=deployment.bind(capsule), notebook=deployment.bind(notebook),
                notebook_fingerprint=deployment.kaggle.notebook_fingerprint(notebook.read_text(encoding="utf-8")),
                mounted_parent_attestation=dict(schema="sized_wang_mount_sha256_v1", manifest_sha256="b" * 64,
                                                file_count=2, total_bytes=42))
    receipt = root / "resume.json"
    receipt.write_text(json.dumps(local), encoding="utf-8")
    monkeypatch.setattr(deployment, "verify_prepared_files", lambda *_: None)
    monkeypatch.setattr(deployment, "authorized_parent", lambda p: root)
    observed = SimpleNamespace(child=None, parent_status="COMPLETE", attempts=0, failures=0, reads=0,
        attached=["sandbox/prior/1"], source=local["notebook_fingerprint"], quota=1)

    @contextmanager
    def account(job):
        assert (job["account"], job["profile"]) == ("sandbox", "sandbox")
        observed.reads += 1
        api = SimpleNamespace(get_accelerator_quota_statistics=lambda: SimpleNamespace(gpu_quota=SimpleNamespace(
            total_time_allowed=timedelta(seconds=observed.quota), time_used=timedelta())))
        yield SimpleNamespace(kernels=SimpleNamespace(kernels_api_client=api))

    def kernel(client, ref, version):
        assert version == 1
        if ref == parent["ref"]:
            return None, local["parent_pin"]["source_fingerprint"]
        return SimpleNamespace(kernel_data_sources=observed.attached, dataset_data_sources=["sandbox/test-input"],
                               competition_data_sources=[], model_data_sources=[]), observed.source

    def submit(job, previous, journal):
        observed.attempts += 1
        path = journal.parent / "submission_intents" / f"{job['job']}.json"
        deployment.kaggle.write_json(path, dict(job=job["job"], phase="save_attempted", request_sha256="9" * 64,
                                                source_fingerprint=local["notebook_fingerprint"]))
        if observed.failures:
            raise OSError("Connection interrupted")
        observed.child = SimpleNamespace(metadata=SimpleNamespace(current_version_number=1))
        return dict(ref=job["kernel_slug"], version_number=1, request_sha256="9" * 64,
                    source_fingerprint=local["notebook_fingerprint"])

    monkeypatch.setattr(deployment.kaggle, "account_client", account)
    monkeypatch.setattr(deployment.kaggle, "get_existing", lambda *_: observed.child)
    monkeypatch.setattr(deployment.kaggle, "status_request", lambda *_: {"status": observed.parent_status})
    monkeypatch.setattr(deployment.kaggle, "submit_one", submit)
    monkeypatch.setattr(deployment, "exact_kernel", kernel)
    monkeypatch.setattr(deployment, "verify_dataset", lambda *_: {"verified": True})
    monkeypatch.setattr(deployment.observer, "load_pin", lambda path, task: (deployment.read(path), task))
    return receipt, root / "child", observed, local


def test_local_preparation_is_read_only_for_kaggle_and_slug_is_repeatable(scenario):
    receipt, output, seen, _ = scenario
    report = deployment.run(receipt, output)
    assert report["status"] == "prepared_offline" and seen.reads == seen.attempts == 0
    assert report["job"]["kernel_slug"] == f"sandbox/t11-sized-resume-v1-{deployment.bind(receipt)['sha256'][:16]}"
    assert deployment.read(output / "kernel-metadata.json")["kernel_sources"] == ["sandbox/prior/1"]
    assert deployment.run(receipt, output) == report


def test_resume_requires_runtime_byte_attestation(scenario):
    receipt, output, seen, local = scenario
    local.pop("mounted_parent_attestation")
    receipt.write_text(json.dumps(local), encoding="utf-8")
    with pytest.raises(ValueError, match="mounted-byte attestation"):
        deployment.run(receipt, output, submit=True)
    assert seen.reads == seen.attempts == 0 and not output.exists()


@pytest.mark.parametrize("status,quota,error", [("ERROR", 1, "no longer attachable"), ("COMPLETE", 0, "no GPU quota")])
def test_parent_and_quota_are_checked_before_submitting(scenario, status, quota, error):
    receipt, output, seen, _ = scenario
    seen.parent_status, seen.quota = status, quota
    result = deployment.run(receipt, output, submit=True)
    assert error in result["error"]["message"] and seen.attempts == 0


def test_ambiguous_save_is_reconciled_without_duplicate_and_unpinned_alias_is_refused(scenario):
    receipt, output, seen, _ = scenario
    seen.failures = 1
    assert deployment.run(receipt, output, submit=True)["status"] == "requires_reconciliation"
    seen.child = SimpleNamespace(metadata=SimpleNamespace(current_version_number=1))
    seen.attached = ["sandbox/prior"]
    result = deployment.run(receipt, output, submit=True)
    assert "explicit parent notebook version" in result["error"]["message"]
    assert seen.attempts == 1 and not (output / "exact_pin_3class.json").exists()
    seen.attached = ["sandbox/prior/versions/1"]
    result = deployment.run(receipt, output, reconcile=True)
    assert result["status"] == "exact_child_verified" and seen.attempts == 1
    pin = deployment.read(result["observer_pin"]["path"])["pins"]["3class"]
    assert pin["parent_kernel_attachment"] == dict(ref="sandbox/prior", version=1, owner="sandbox", is_private=True)
    assert result == deployment.run(receipt, output, submit=True)


def test_existing_child_without_local_intent_is_not_adopted(scenario):
    receipt, output, seen, _ = scenario
    seen.child = SimpleNamespace(metadata=SimpleNamespace(current_version_number=1))
    result = deployment.run(receipt, output, submit=True)
    assert "durable intent" in result["error"]["message"] and seen.attempts == 0
    assert not (output / "exact_pin_3class.json").exists()



def test_preexisting_race_without_recorded_save_request_never_promotes(scenario, monkeypatch):
    receipt, output, seen, local = scenario

    def adopted_external_child(job, previous, journal):
        seen.child = SimpleNamespace(metadata=SimpleNamespace(current_version_number=1))
        path = journal.parent / "submission_intents" / f"{job['job']}.json"
        deployment.kaggle.write_json(path, dict(job=job["job"], phase="resolved", version_number=1))
        return dict(ref=job["kernel_slug"], version_number=1, source_fingerprint=local["notebook_fingerprint"],
                    reconciled=True)

    monkeypatch.setattr(deployment.kaggle, "submit_one", adopted_external_child)
    result = deployment.run(receipt, output, submit=True)
    assert "durable save intent" in result["error"]["message"]
    result = deployment.run(receipt, output, reconcile=True)
    assert "Existing save intent" in result["error"]["message"]
    assert not (output / "exact_pin_3class.json").exists()
