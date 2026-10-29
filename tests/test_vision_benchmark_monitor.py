"""Read-only diagnostic binding and exact-version resource log checks."""
import json
from datetime import datetime, timedelta, timezone

import pytest

from tools.vision_benchmark_monitor import read_benchmark_job, summarize_diagnostic


NOW = datetime(2026, 10, 28, 18, 30, tzinfo=timezone.utc)
PARENT = "20261028t144921z"
RUN = "20261028t182041z"
REF = "thisisyrs/vision-fit-benchmark-" + RUN


def fixture(tmp_path):
    path = tmp_path / "fit_benchmark"
    path.mkdir()
    spec = dict(job="fit-benchmark", account="thisisyrs", profile="thisisyrs", role="diagnostic",
                run_id=RUN, parent_run_id=PARENT, kernel_slug=REF)
    saved = dict(job="fit-benchmark", account="thisisyrs", profile="thisisyrs", ref=REF,
                 url="https://www.kaggle.com/code/" + REF, version_number=1)
    manifest = dict(schema="parallel_vision_jobs_v1", run_id=RUN, parent_run_id=PARENT,
                    role="diagnostic_not_production_evaluation", jobs=[spec])
    state = dict(schema="parallel_vision_deployment_v1", run_id=RUN,
                 jobs={"fit-benchmark": saved}, jobs_manifest=str(path / "jobs_manifest.json"))
    return path, spec, saved, manifest, state


def save(path, manifest, state):
    (path / "jobs_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (path / "deployment.json").write_text(json.dumps(state), encoding="utf-8")


def polled(**changes):
    row = dict(job="fit-benchmark", account="thisisyrs", version=1, status="RUNNING",
               url="https://www.kaggle.com/code/" + REF, all_lines=[])
    row.update(changes)
    return row


def gpu(age=10, **changes):
    sample = dict(at=(NOW - timedelta(seconds=age)).isoformat(), g=[dict(i=0, u=0, m=1024, t=8192)])
    sample.update(changes)
    return "BENCH_GPU " + json.dumps(sample, separators=(",", ":"))


def host(age=10, **changes):
    sample = dict(at=(NOW - timedelta(seconds=age)).isoformat(), phase="fitting_readouts", cpu_percent=0, ram_percent=36)
    sample.update(changes)
    return "BENCH_HOST " + json.dumps(sample, separators=(",", ":"))


def test_absent_benchmark_is_optional(tmp_path):
    assert read_benchmark_job(tmp_path / "deployment.json", PARENT) is None


def test_valid_single_benchmark_binding(tmp_path):
    path, spec, saved, manifest, state = fixture(tmp_path)
    save(path, manifest, state)
    assert read_benchmark_job(tmp_path / "deployment.json", PARENT) == (spec, saved)


@pytest.mark.parametrize("bad", ["parent", "role", "run", "account", "profile", "ref", "version", "extra_job"])
def test_invalid_benchmark_binding_is_rejected(tmp_path, bad):
    path, spec, saved, manifest, state = fixture(tmp_path)
    if bad == "parent": manifest["parent_run_id"] = "another"
    if bad == "role": manifest["role"] = "production"
    if bad == "run": state["run_id"] = "another"
    if bad == "account": spec["account"] = "other"
    if bad == "profile": spec["profile"] = "personal"
    if bad == "ref": saved["ref"] = "thisisyrs/other"
    if bad == "version": saved["version_number"] = True
    if bad == "extra_job": manifest["jobs"].append(dict(spec))
    save(path, manifest, state)
    with pytest.raises(ValueError): read_benchmark_job(tmp_path / "deployment.json", PARENT)


def test_fresh_exact_version_resources_preserve_real_zero_and_progress(tmp_path):
    _, spec, saved, _, _ = fixture(tmp_path)
    row = polled(all_lines=[gpu(), host(), "BENCHMARK START 1/4 svm timeout=60s"])
    result = summarize_diagnostic(spec, saved, row, NOW)
    assert result["status"] == "RUNNING" and result["status_label"] == "Benchmark running"
    assert result["telemetry"]["status"] == "live"
    assert result["telemetry"]["gpus"][0]["utilization_percent"] == 0
    assert result["cpu"]["status"] == "live" and result["cpu"]["cpu_percent"] == 0
    assert result["last_message"].startswith("BENCHMARK START")


@pytest.mark.parametrize("age,expected", [(91, "stale"), (-10, "invalid")])
def test_resource_freshness_is_measurement_time_not_poll_time(tmp_path, age, expected):
    _, spec, saved, _, _ = fixture(tmp_path)
    result = summarize_diagnostic(spec, saved, polled(all_lines=[gpu(age), host(age)]), NOW)
    assert result["telemetry"]["status"] == expected
    assert result["cpu"]["status"] == expected
    assert not result["telemetry"]["available"] and not result["cpu"]["available"]


@pytest.mark.parametrize("changes", [dict(version=2), dict(version=True), dict(job="other"), dict(account="other"),
                                     dict(url="https://www.kaggle.com/code/thisisyrs/other")])
def test_foreign_poll_cannot_supply_status_or_resources(tmp_path, changes):
    _, spec, saved, _, _ = fixture(tmp_path)
    result = summarize_diagnostic(spec, saved, polled(all_lines=[gpu(), host()], **changes), NOW)
    assert result["status"] == "READ_ERROR"
    assert result["telemetry"]["status"] == "unavailable"
    assert result["cpu"]["cpu_percent"] is None


def test_no_sample_is_unknown_not_zero_and_poll_error_is_read_error(tmp_path):
    _, spec, saved, _, _ = fixture(tmp_path)
    result = summarize_diagnostic(spec, saved, polled(error={"message": "timeout"}), NOW)
    assert result["status"] == "READ_ERROR"
    assert result["telemetry"]["gpus"] == [] and result["cpu"]["cpu_percent"] is None


def test_ended_execution_keeps_measurements_as_last_known_not_live(tmp_path):
    _, spec, saved, _, _ = fixture(tmp_path)
    result = summarize_diagnostic(spec, saved, polled(status="COMPLETE", all_lines=[gpu(), host()]), NOW)
    assert result["status_label"] == "Benchmark finished"
    assert result["telemetry"]["status"] == "stale" and result["cpu"]["status"] == "stale"


@pytest.mark.parametrize("line", ["BENCH_GPU {bad json}", gpu(g=[dict(i=0, u=0, m=1, t=2, extra=1)]),
                                  gpu(g=[dict(i=0, u=True, m=1, t=2)]),
                                  'BENCH_GPU {"at":"x","at":"y","g":[]}',
                                  "BENCH_GPU " + " " * 260])
def test_malformed_latest_gpu_sample_does_not_fall_back_to_old_live_sample(tmp_path, line):
    _, spec, saved, _, _ = fixture(tmp_path)
    result = summarize_diagnostic(spec, saved, polled(all_lines=[gpu(), line]), NOW)
    assert result["telemetry"]["status"] == "invalid"
    assert result["telemetry"]["gpus"] == []


def test_stderr_resource_lines_are_not_trusted_stdout_samples(tmp_path):
    _, spec, saved, _, _ = fixture(tmp_path)
    result = summarize_diagnostic(spec, saved, polled(events=[dict(stream_name="stderr", data=gpu())]), NOW)
    assert result["telemetry"]["status"] == "unavailable"


def test_last_progress_is_cleaned_without_echoing_secrets(tmp_path):
    _, spec, saved, _, _ = fixture(tmp_path)
    result = summarize_diagnostic(spec, saved, polled(all_lines=["BENCHMARK HEARTBEAT token=hidden https://host/signed"]), NOW)
    assert "hidden" not in result["last_message"] and "https://" not in result["last_message"]


def test_gpu_diagnostic_has_its_own_owner_and_does_not_replace_original_state(tmp_path):
    path, spec, saved, manifest, state = fixture(tmp_path)
    save(path, manifest, state)
    gpu_path = tmp_path / "fit_benchmark_gpu"
    gpu_path.mkdir()
    gpu_ref = REF.replace("thisisyrs/", "yshahir/")
    gpu_spec = dict(spec, account="yshahir", profile="yshahir", kernel_slug=gpu_ref)
    gpu_saved = dict(saved, account="yshahir", profile="yshahir", ref=gpu_ref,
                     url="https://www.kaggle.com/code/" + gpu_ref)
    gpu_manifest = dict(manifest, jobs=[gpu_spec])
    gpu_state = dict(state, jobs_manifest=str(gpu_path / "jobs_manifest.json"), jobs={"fit-benchmark": gpu_saved})
    save(gpu_path, gpu_manifest, gpu_state)
    assert read_benchmark_job(tmp_path / "deployment.json", PARENT) == (spec, saved)
    assert read_benchmark_job(tmp_path / "deployment.json", PARENT, subdirectory="fit_benchmark_gpu") == (gpu_spec, gpu_saved)
    row = polled(account="yshahir", url=gpu_saved["url"], all_lines=[gpu(), host()])
    result = summarize_diagnostic(gpu_spec, gpu_saved, row, NOW)
    assert result["status"] == "RUNNING" and result["telemetry"]["status"] == "live"
    assert result["telemetry"]["ref"] == gpu_ref


@pytest.mark.parametrize("directory", ["../other", "unrelated", "fit_benchmark/../fit_benchmark_gpu"])
def test_only_two_known_diagnostic_locations_are_accepted(tmp_path, directory):
    with pytest.raises(ValueError): read_benchmark_job(tmp_path / "deployment.json", PARENT, subdirectory=directory)


def test_original_owner_cannot_be_loaded_as_gpu_diagnostic(tmp_path):
    path, spec, saved, manifest, state = fixture(tmp_path)
    gpu_path = tmp_path / "fit_benchmark_gpu"
    gpu_path.mkdir()
    state["jobs_manifest"] = str(gpu_path / "jobs_manifest.json")
    save(gpu_path, manifest, state)
    with pytest.raises(ValueError):
        read_benchmark_job(tmp_path / "deployment.json", PARENT, subdirectory="fit_benchmark_gpu")


def test_verified_fourth_account_deployment_is_separate_and_bound(tmp_path):
    path, spec, saved, manifest, state = fixture(tmp_path)
    save(path, manifest, state)
    verified_path = tmp_path / "fit_benchmark_verified"
    verified_path.mkdir()
    verified_state = dict(state, jobs_manifest=str(verified_path / "jobs_manifest.json"))
    save(verified_path, manifest, verified_state)
    assert read_benchmark_job(tmp_path / "deployment.json", PARENT, subdirectory="fit_benchmark_verified") == (spec, saved)
    spec["account"] = "yshahir"
    save(verified_path, manifest, verified_state)
    with pytest.raises(ValueError):
        read_benchmark_job(tmp_path / "deployment.json", PARENT, subdirectory="fit_benchmark_verified")
