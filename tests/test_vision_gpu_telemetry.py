"""GPU freshness/identity checks do not fabricate readings or contact Kaggle."""
from datetime import datetime, timedelta, timezone
import json

import pytest

from tools.vision_gpu_telemetry import (
    default_telemetry_path, read_telemetry, validate_telemetry,
)


NOW = datetime(2026, 10, 28, 18, tzinfo=timezone.utc)
SPEC = {"job": "4class-gray", "kernel_slug": "owner/vision-gray", "requested_machine_shape": "NvidiaTeslaT4"}
SAVED = {"ref": "owner/vision-gray", "version_number": 2}


def sample():
    return {"schema": "vision_gpu_telemetry_v1", "ref": "owner/vision-gray", "version_number": 2,
            "measured_at": (NOW - timedelta(seconds=15)).isoformat(), "source": "notebook_nvidia_smi",
            "gpus": [{"index": 0, "name": "Tesla T4", "utilization_percent": 0,
                      "memory_used_bytes": 1024, "memory_total_bytes": 4096},
                     {"index": 1, "name": "Tesla T4", "utilization_percent": 62.5,
                      "memory_used_bytes": 2048, "memory_total_bytes": 4096}]}


def test_missing_measurement_does_not_turn_requested_gpu_into_zero_usage(tmp_path):
    result = read_telemetry(SPEC, SAVED, tmp_path / "absent.json", now=NOW)
    assert result["status"] == "unavailable" and not result["available"]
    assert result["gpus"] == [] and result["measured_at"] is None
    assert "not exposed" in result["reason"]


def test_exact_fresh_sample_can_legitimately_report_zero_on_one_gpu():
    result = validate_telemetry(sample(), SPEC, SAVED, now=NOW)
    assert result["status"] == "live" and result["available"] and result["identity_validated"]
    assert result["ref"] == SPEC["kernel_slug"] and result["version_number"] == 2
    assert result["age_seconds"] == 15
    assert [gpu["utilization_percent"] for gpu in result["gpus"]] == [0.0, 62.5]


def test_stale_sample_never_acquires_the_dashboard_polling_time(tmp_path):
    payload = sample(); payload["measured_at"] = (NOW - timedelta(minutes=5)).isoformat()
    path = tmp_path / "gpu.json"; path.write_text(json.dumps(payload))
    result = read_telemetry(SPEC, SAVED, path, now=NOW)
    assert result["status"] == "stale" and not result["available"]
    assert result["age_seconds"] == 300
    assert result["measured_at"] == payload["measured_at"]


@pytest.mark.parametrize("field,value", [("ref", "other/notebook"), ("version_number", 1),
                                         ("version_number", True), ("schema", "other")])
def test_other_identity_or_schema_is_rejected(field, value):
    payload = sample(); payload[field] = value
    result = validate_telemetry(payload, SPEC, SAVED, now=NOW)
    assert result["status"] == "invalid" and not result["identity_validated"] and not result["gpus"]


@pytest.mark.parametrize("stamp", ["2026-10-28T18:00:00", "not a date", 28,
                                   "2026-10-28T18:00:06+00:00"])
def test_unreliable_measurement_time_is_rejected(stamp):
    payload = sample(); payload["measured_at"] = stamp
    assert validate_telemetry(payload, SPEC, SAVED, now=NOW)["status"] == "invalid"


def test_manual_reading_and_missing_utilization_are_not_fabricated_as_live():
    payload = sample(); payload["source"] = "manual_observation"
    result = validate_telemetry(payload, SPEC, SAVED, now=NOW)
    assert result["identity_validated"] and not result["available"] and result["status"] != "live"
    payload = sample(); payload["gpus"][0]["utilization_percent"] = None
    result = validate_telemetry(payload, SPEC, SAVED, now=NOW)
    assert result["gpus"][0]["utilization_percent"] is None


@pytest.mark.parametrize("change", [
    {"utilization_percent": -1}, {"utilization_percent": 101}, {"utilization_percent": float("nan")},
    {"memory_used_bytes": 4097}, {"memory_total_bytes": 0}, {"index": True},
])
def test_invalid_resource_values_are_not_clamped_to_plausible_usage(change):
    payload = sample(); payload["gpus"][0].update(change)
    assert validate_telemetry(payload, SPEC, SAVED, now=NOW)["status"] == "invalid"


def test_duplicate_gpu_indices_and_mismatched_deployment_are_rejected():
    payload = sample(); payload["gpus"][1]["index"] = 0
    assert validate_telemetry(payload, SPEC, SAVED, now=NOW)["status"] == "invalid"
    assert validate_telemetry(sample(), SPEC, dict(SAVED, ref="owner/different"), now=NOW)["status"] == "invalid"


def test_json_nan_duplicate_fields_and_oversize_are_rejected(tmp_path):
    path = tmp_path / "gpu.json"
    for text in ('{"schema":"a","schema":"b"}', '{"utilization_percent":NaN}', " " * (256 * 1024 + 1)):
        path.write_text(text)
        assert read_telemetry(SPEC, SAVED, path, now=NOW)["status"] == "invalid"


def test_timezone_normalization_and_display_name_sanitization():
    payload = sample(); payload["measured_at"] = "2026-10-28T21:29:45+03:30"
    payload["gpus"][0]["name"] = "\x1b[31mTesla T4\x1b[0m\n"
    result = validate_telemetry(payload, SPEC, SAVED, now=NOW)
    assert result["age_seconds"] == 15
    assert result["gpus"][0]["name"] == "Tesla T4"


def test_derived_path_is_read_only_and_rejects_path_traversal(tmp_path):
    assert default_telemetry_path(tmp_path / "deployment.json", SPEC) == tmp_path / "telemetry/4class-gray.json"
    assert not (tmp_path / "telemetry").exists()
    with pytest.raises(ValueError):
        default_telemetry_path(tmp_path / "deployment.json", dict(SPEC, job="../another"))


def test_naive_dashboard_clock_is_a_caller_error():
    with pytest.raises(ValueError, match="timezone-aware"):
        validate_telemetry(sample(), SPEC, SAVED, now=NOW.replace(tzinfo=None))
