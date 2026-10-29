"""Actual-measurement schema, unavailable states, and exact-version log binding."""
from datetime import datetime, timedelta, timezone
import json
import subprocess
import threading
from types import SimpleNamespace

import pytest

from vision.telemetry import GPUMonitor, gpu_sample
from tools.watch_kaggle_vision import parse_persisted_log, read_log_telemetry


NOW = datetime(2026, 10, 29, 1, tzinfo=timezone.utc)
REF = "yasharrs/vision-x-3class-both-newrun"
SPEC = dict(job="3class-both", account="yasharrs", kernel_slug=REF)
SAVED = dict(version_number=1)


def runner(*args, **kwargs):
    assert kwargs["timeout"] == 2 and kwargs["check"] is True
    return SimpleNamespace(stdout="0, Tesla T4, 0, 100, 15360\n1, Tesla T4, 76, 500, 15360\n")


def row(payload):
    return dict(job="3class-both", account="yasharrs", version=1,
                url="https://www.kaggle.com/code/" + REF,
                events=[dict(stream_name="stdout", data="VISION_GPU " + json.dumps(payload, separators=(",", ":")))])


def test_smi_query_records_real_zero_memory_and_survives_long_log_transport():
    sample = gpu_sample(REF, 1, runner=runner, now=NOW)
    assert sample["gpus"][0]["utilization_percent"] == 0
    assert sample["gpus"][1]["utilization_percent"] == 76
    assert sample["gpus"][0]["memory_used_bytes"] == 100 * 1024**2
    transported = parse_persisted_log(json.dumps(row(sample)["events"]))
    assert len(transported[0]) > 260
    result = read_log_telemetry(SPEC, SAVED, dict(row(sample), events=[], all_lines=transported), NOW)
    assert result["status"] == "live" and result["identity_validated"]
    assert len(result["gpus"]) == 2


def test_smi_failure_is_unknown_not_fabricated_zero():
    def failure(*args, **kwargs): raise subprocess.TimeoutExpired("nvidia-smi", 2)
    sample = gpu_sample(REF, 1, runner=failure, now=NOW)
    assert sample["status"] == "unavailable" and sample["gpus"] == []
    assert read_log_telemetry(SPEC, SAVED, row(sample), NOW)["status"] == "unavailable"


@pytest.mark.parametrize("change", [dict(ref="another/run"), dict(version_number=2),
                                     dict(measured_at=(NOW + timedelta(minutes=1)).isoformat())])
def test_wrong_ref_version_or_future_measurement_cannot_be_live(change):
    sample = gpu_sample(REF, 1, runner=runner, now=NOW)
    sample.update(change)
    result = read_log_telemetry(SPEC, SAVED, row(sample), NOW)
    assert result["status"] == "invalid" and not result["available"]


def test_old_sample_is_stale_and_foreign_poll_or_stderr_cannot_supply_usage():
    sample = gpu_sample(REF, 1, runner=runner, now=NOW - timedelta(seconds=91))
    assert read_log_telemetry(SPEC, SAVED, row(sample), NOW)["status"] == "stale"
    assert read_log_telemetry(SPEC, SAVED, dict(row(sample), version=2), NOW) is None
    event = dict(row(sample)["events"][0], stream_name="stderr")
    assert read_log_telemetry(SPEC, SAVED, dict(row(sample), events=[event]), NOW) is None
    malformed = dict(row(sample), events=[dict(stream_name="stdout", data="VISION_GPU {broken")])
    assert read_log_telemetry(SPEC, SAVED, malformed, NOW)["status"] == "invalid"


def test_daemon_persists_atomic_latest_and_history_without_torch(tmp_path, monkeypatch):
    import vision.telemetry as module
    called = threading.Event()
    sample = gpu_sample(REF, 1, runner=runner, now=NOW)
    def measured(*args): called.set(); return sample
    monkeypatch.setattr(module, "gpu_sample", measured)
    monitor = GPUMonitor(REF, 1, tmp_path).start()
    assert called.wait(timeout=2)
    monitor.stop()
    assert not monitor.thread.is_alive()
    assert json.loads((tmp_path / "gpu_latest.json").read_text())["gpus"][1]["utilization_percent"] == 76
    assert len((tmp_path / "gpu_samples.jsonl").read_text().splitlines()) == 1
    assert not (tmp_path / "gpu_latest.json.tmp").exists()
