"""Local-only submission safety checks; no Kaggle credentials or network."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from tools import kaggle_parallel_vision as launcher


def test_oversized_title_is_rejected_locally_before_source_or_auth(tmp_path):
    launcher.write_json(tmp_path/'kernel-metadata.json',{'title':'x'*51})
    with pytest.raises(ValueError,match='1 to 50'):
        launcher.prepare_job({'directory':str(tmp_path)})


def test_missing_notebook_kernel_is_rejected_before_auth_or_save(tmp_path):
    launcher.write_json(tmp_path/'kernel-metadata.json',dict(title='valid',code_file='notebook.ipynb',kernel_type='notebook'))
    launcher.write_json(tmp_path/'notebook.ipynb',dict(cells=[],metadata={}))
    with pytest.raises(ValueError,match='explicit kernelspec'):
        launcher.prepare_job(dict(directory=str(tmp_path)))


@pytest.mark.parametrize("ref", ["owner/slug", "/code/owner/slug", "https://www.kaggle.com/code/owner/slug", "https://kaggle.com/code/owner/slug"])
def test_kernel_ref_normalization(ref):
    assert launcher.normalize_kernel_ref(ref, "owner/slug") == "owner/slug"


@pytest.mark.parametrize("ref", ["other/slug", "https://evil.example/code/owner/slug", "/code/owner/other"])
def test_kernel_ref_rejects_another_identity(ref):
    with pytest.raises(RuntimeError):
        launcher.normalize_kernel_ref(ref, "owner/slug")


@pytest.fixture
def submission(monkeypatch, tmp_path):
    class Request:
        def to_dict(self):
            return vars(self)

    for name in ("kagglesdk", "kagglesdk.kernels", "kagglesdk.kernels.types"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    module = ModuleType("kagglesdk.kernels.types.kernels_api_service")
    module.ApiSaveKernelRequest = Request
    monkeypatch.setitem(sys.modules, module.__name__, module)
    api = SimpleNamespace(save_kernel=Mock())
    client = SimpleNamespace(kernels=SimpleNamespace(kernels_api_client=api))

    @contextmanager
    def connect(job):
        yield client

    job = {"job": "job", "account": "owner", "kernel_slug": "owner/slug"}
    metadata = {"id": "owner/slug", "title": "slug", "dataset_sources": []}
    monkeypatch.setattr(launcher, "account_client", connect)
    monkeypatch.setattr(launcher, "prepare_job", lambda _: (metadata, "source", "fingerprint"))
    monkeypatch.setattr(launcher, "get_existing", Mock(return_value=None))
    monkeypatch.setattr(launcher, "status_request", lambda *args: {"status": "QUEUED"})
    return SimpleNamespace(job=job, api=api, state=tmp_path / "state.json", intent=tmp_path / "submission_intents" / "job.json")


def test_prior_ambiguous_intent_prevents_resubmission(submission):
    launcher.write_json(submission.intent, {"phase": "save_attempted"})
    with pytest.raises(RuntimeError, match="prior submission intent"):
        launcher.submit_one(submission.job, {}, submission.state)
    submission.api.save_kernel.assert_not_called()


def test_timeout_records_intent_before_save_and_never_blindly_retries(submission):
    def timed_out(_request):
        assert json.loads(submission.intent.read_text())["phase"] == "save_attempted"
        raise TimeoutError("Save response was lost")

    submission.api.save_kernel.side_effect = timed_out
    with pytest.raises(TimeoutError):
        launcher.submit_one(submission.job, {}, submission.state)
    with pytest.raises(RuntimeError, match="prior submission intent"):
        launcher.submit_one(submission.job, {}, submission.state)
    assert submission.api.save_kernel.call_count == 1


def test_explicit_gpu_capacity_rejection_allows_one_t4_attempt(submission):
    response = SimpleNamespace(error="", invalid_dataset_sources=[], version_number=1, kernel_id=123, ref="/code/owner/slug")
    submission.api.save_kernel.side_effect = [RuntimeError("GPU P100 capacity is not available"), response]
    result = launcher.submit_one(submission.job, {}, submission.state)
    assert [call.args[0].machine_shape for call in submission.api.save_kernel.call_args_list] == ["NvidiaTeslaP100", "NvidiaTeslaT4"]
    assert result["ref"] == "owner/slug"
    assert result["url"] == "https://www.kaggle.com/code/owner/slug"
    assert json.loads(submission.intent.read_text())["phase"] == "resolved"


def test_gpu_quota_rejection_does_not_fall_back(submission):
    submission.api.save_kernel.side_effect = RuntimeError("GPU quota is not available")
    with pytest.raises(RuntimeError, match="quota"):
        launcher.submit_one(submission.job, {}, submission.state)
    assert submission.api.save_kernel.call_count == 1


def test_explicit_t4_and_docker_image_are_forwarded(submission, monkeypatch):
    metadata = {"id": "owner/slug", "title": "slug", "dataset_sources": [],
                "machine_shape": "NvidiaTeslaT4", "docker_image": "gcr.io/kaggle-images/python@sha256:" + "a" * 64,
                "docker_image_pinning_type": "original"}
    monkeypatch.setattr(launcher, "prepare_job", lambda _: (metadata, "source", "fingerprint"))
    submission.api.save_kernel.return_value = SimpleNamespace(error="", invalid_dataset_sources=[], version_number=1, kernel_id=123, ref="/code/owner/slug")
    result = launcher.submit_one(submission.job, {}, submission.state)
    request = submission.api.save_kernel.call_args.args[0]
    assert request.machine_shape == "NvidiaTeslaT4"
    assert request.docker_image == metadata["docker_image"]
    assert request.docker_image_pinning_type == "original"
    assert result["machine_shape"] == "NvidiaTeslaT4"
    assert submission.api.save_kernel.call_count == 1


def test_explicit_t4_capacity_failure_never_requests_p100(submission, monkeypatch):
    metadata = {"id": "owner/slug", "title": "slug", "dataset_sources": [], "machine_shape": "NvidiaTeslaT4"}
    monkeypatch.setattr(launcher, "prepare_job", lambda _: (metadata, "source", "fingerprint"))
    submission.api.save_kernel.side_effect = RuntimeError("GPU capacity unavailable")
    with pytest.raises(RuntimeError, match="capacity"):
        launcher.submit_one(submission.job, {}, submission.state)
    assert submission.api.save_kernel.call_count == 1
    assert submission.api.save_kernel.call_args.args[0].machine_shape == "NvidiaTeslaT4"


def test_cpu_stage_never_reserves_gpu_and_pins_feature_version(submission, monkeypatch):
    metadata = {"id": "owner/slug", "title": "slug", "dataset_sources": [],
                "enable_gpu": False, "enable_internet": False,
                "kernel_sources": ["owner/features/1"]}
    monkeypatch.setattr(launcher, "prepare_job", lambda _: (metadata, "source", "fingerprint"))
    submission.api.save_kernel.return_value = SimpleNamespace(
        error="", invalid_dataset_sources=[], version_number=1, kernel_id=123, ref="owner/slug")
    result = launcher.submit_one(submission.job, {}, submission.state)
    request = submission.api.save_kernel.call_args.args[0]
    assert request.enable_gpu is False and request.enable_internet is False
    assert request.kernel_data_sources == ["owner/features/1"]
    assert not hasattr(request, "machine_shape")
    assert result["machine_shape"] is None
    assert submission.api.save_kernel.call_count == 1


@pytest.mark.parametrize("name", ["../bad", "/bad", "C:/bad", "a/../../bad", "\\\\host\\bad"])
def test_remote_output_paths_cannot_escape(tmp_path, name):
    with pytest.raises(ValueError):
        launcher.safe_output_path(tmp_path, name)


def test_probe_download_preserves_cuda_report_and_gpu_samples(submission, monkeypatch):
    import requests
    module = sys.modules["kagglesdk.kernels.types.kernels_api_service"]
    module.ApiListKernelSessionOutputRequest = SimpleNamespace
    files = [SimpleNamespace(file_name=name, url="https://example.invalid/output")
             for name in ("gpu_access_report.json", "gpu_samples.jsonl")]
    submission.api.list_kernel_session_output = Mock(return_value=SimpleNamespace(files=files, log="", next_page_token=""))
    monkeypatch.setattr(launcher, "status_request", lambda *args: dict(status="COMPLETE"))

    class Download:
        def __enter__(self):return self
        def __exit__(self, *args):pass
        def raise_for_status(self):pass
        def iter_content(self, chunk_size):yield b'{"fixture":true}\n'

    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: Download())
    result = launcher.download_one(dict(submission.job, stage="gpu_account_qualification"),
                                   dict(version_number=1), submission.state)
    assert result["download_status"] == "downloaded"
    assert {f["name"] for f in result["downloads"]} == {"gpu_access_report.json", "gpu_samples.jsonl"}
    assert all(Path(f["path"]).is_file() and f["sha256"] for f in result["downloads"])
