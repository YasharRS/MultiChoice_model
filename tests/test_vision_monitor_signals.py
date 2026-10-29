"""Dashboard facts must remain distinct from estimates and solver validation."""
from datetime import datetime, timezone

import pytest

from tools.vision_monitor_signals import summarize_job


NOW = datetime(2026, 10, 28, 16, 0, tzinfo=timezone.utc)


def spec():
    return dict(job="3class-both", account="owner", kernel_slug="owner/run",
                tasks=["3class"], profiles=["v31_reference", "gray_background"],
                expected_counts={"3class": dict(train_clean=1122, test_clean=108, test_noisy=540)})


def summarize(lines=(), status="RUNNING", saved=None, **extras):
    return summarize_job(spec(), saved or {}, dict(status=status, lines=list(lines), **extras), NOW)


def test_second_profile_never_reuses_first_profile_completed_counts():
    result = summarize([
        "3class v31_reference train_clean: 1122/1122",
        "3class v31_reference test_clean: 108/108",
        "3class v31_reference test_noisy: 540/540",
        "Fitting linear diagnostic probes: 3class/v31_reference/temporal_event_counts",
        "3class gray_background train_clean: 100/1122",
    ])
    assert result["profile"] == "gray_background"
    assert result["condition_index"] == result["condition_total"] == 2
    assert result["stage"] == "extracting"
    assert result["splits"][0]["done"] == 100
    assert result["splits"][1]["done"] is None
    assert result["extraction_fraction"] is None
    assert not result["extraction_complete"]


def test_replayed_old_profile_or_representation_cannot_regress_phase():
    result = summarize([
        "Fitting linear diagnostic probes: 3class/gray_background/temporal_event_counts",
        "3class v31_reference test_noisy: 540/540",
        "Fitting linear diagnostic probes: 3class/gray_background/temporal_potentials",
    ])
    assert result["profile"] == "gray_background"
    assert result["representation"] == "temporal_event_counts"


def test_fitting_proves_extraction_finished_but_not_solver_progress():
    result = summarize(["Fitting linear diagnostic probes: 3class/v31_reference/temporal_potentials"])
    assert result["stage"] == "fitting"
    assert result["extraction_complete"]
    assert result["extraction_done"] == result["extraction_total"] == 1770
    assert result["fit_progress"] is result["overall_progress"] is None
    assert "not logged" in result["stage_detail"]
    assert result["splits"][0]["basis"] == "entered_fitting"
    assert result["splits"][0]["observed_done"] is None


def test_wrong_logged_total_is_not_confirmed_progress():
    result = summarize(["3class v31_reference test_noisy: 539/539",
                        "Fitting linear diagnostic probes: 3class/v31_reference/temporal_potentials"])
    assert not result["extraction_complete"]
    assert result["extraction_fraction"] is None
    assert result["notes"]


def test_elapsed_is_since_submission_including_queue_and_uses_offsets():
    result = summarize(saved={"submitted_at": "2026-10-28T18:30:00+03:30"})
    assert result["elapsed_seconds"] == 3600
    assert result["elapsed_label"] == "Since submitted"
    assert summarize(saved={"submitted_at": "2026-10-28T15:00:00"})["elapsed_seconds"] is None
    with pytest.raises(ValueError, match="timezone-aware"):
        summarize_job(spec(), {}, {}, datetime(2026, 10, 28, 16, 0))


def test_session_relative_log_time_never_becomes_wall_clock_log_age():
    result = summarize(events=[dict(time=123.5, data="Vision started")])
    assert result["last_log_elapsed_seconds"] == 123.5
    assert result["last_activity_age_seconds"] is None
    assert result["last_activity_basis"] is None
    assert summarize(events=[dict(time=123.5, timestamp="2026-10-28T15:59:30Z", data="new")])["last_activity_age_seconds"] == 30
    observed = summarize(last_new_log_observed_at="2026-10-28T15:59:00+00:00")
    assert observed["last_activity_age_seconds"] == 60
    assert observed["last_activity_basis"] == "observed"


def test_raw_events_sort_by_session_time_and_supply_full_signal_history():
    result = summarize(lines=["old partial tail"], events=[
        dict(time=40, data="3class gray_background train_clean: 100/1122\n"),
        dict(time=5, data="3class v31_reference test_noisy: 540/540\n"),
        dict(time=30, data="Fitting linear diagnostic probes: 3class/v31_reference/temporal_event_counts\n"),
    ])
    assert result["profile"] == "gray_background"
    assert result["splits"][0]["done"] == 100
    assert "old partial tail" not in result["recent_logs"]


def test_execution_completion_does_not_claim_scientific_validation():
    result = summarize(status="COMPLETE")
    assert result["stage"] == "complete"
    assert "reports" in result["stage_detail"].lower()
    assert "validate" in result["stage_detail"]


def test_failure_keeps_actionable_exception_without_warning_noise_or_secret():
    result = summarize([
        "[stderr] /usr/local/lib/something.py:4: SyntaxWarning: escape sequence",
        "[stderr] RuntimeError: CUDA is unavailable; Bearer private-value",
        "[stderr] [NbConvertApp] Writing notebook",
    ], status="ERROR")
    assert result["stage"] == "failed"
    assert "CUDA is unavailable" in result["failure"]
    assert "private-value" not in result["failure"]
    assert not any("NbConvertApp" in line or "SyntaxWarning" in line for line in result["recent_logs"])


def test_recovered_installation_error_is_not_failed_running_job():
    result = summarize(["[stderr] NameResolutionError: retrying",
                        "Fitting linear diagnostic probes: 3class/v31_reference/temporal_potentials"])
    assert result["status"] == "RUNNING"
    assert result["failure"] is None


def test_live_read_error_preserves_previous_state_without_claiming_failure():
    result = summarize(status="READ_ERROR", previous_status="RUNNING", error={"message": "connection timed out"})
    assert result["stage"] == "unknown"
    assert result["last_known_status"] == "RUNNING"
    assert result["failure"] is None
    assert result["read_error"] == "connection timed out"


def test_gpu_model_is_actual_evidence_and_duplicate_output_is_deduplicated():
    result = summarize([
        "Successfully installed scikit-learn-1.7.2",
        "Successfully installed scikit-learn-1.7.2",
        "GPU confirmed: ['Tesla T4', 'Tesla T4'] Torch: 2.11.0+cu128 CUDA: 12.8",
        "GPU confirmed: ['Tesla T4', 'Tesla T4'] Torch: 2.11.0+cu128 CUDA: 12.8",
    ], saved={"machine_shape": "NvidiaTeslaP100"})
    assert result["gpu_label"] == "2 x Tesla T4"
    assert len(result["recent_logs"]) == 1
    assert result["requested_gpu"] == "NvidiaTeslaP100"
    assert summarize(saved={"machine_shape": "NvidiaTeslaP100"})["gpu_label"] == "Not reported"


def test_cpu_fitting_detail_has_actual_class_fold_and_logged_worker_cpu():
    job = dict(spec(), stage="evaluate")
    result = summarize_job(job, {}, dict(status="RUNNING", all_lines=[
        "Fitting linear diagnostic probes: 3class/v31_reference/temporal_potentials",
        "VISION_EVALUATION 3class / v31_reference / temporal_potentials: prefix_30_saved",
        "VISION_FIT heartbeat svm C=2.4 fold=3 10s/30s class_start class=2 CPU=87.3",
    ]), NOW)
    assert result["stage"] == "fitting" and result["execution_stage"] == "evaluate"
    assert result["gpu_requested"] is False and result["gpu_label"] == "CPU readouts; GPU not requested"
    assert result["fit_short"] == "SVM C=2.4 fold=3 class=2"
    assert result["worker_cpu"]["percent"] == 87.3 and result["worker_cpu"]["measured_at"] is None
    assert result["fit_progress"] is result["overall_progress"] is None


def test_unknown_worker_cpu_is_not_zero_and_prior_stage_cpu_is_not_borrowed():
    job = dict(spec(), stage="evaluate")
    result = summarize_job(job, {}, dict(status="RUNNING", all_lines=[
        "Fitting linear diagnostic probes: 3class/v31_reference/temporal_potentials",
        "VISION_FIT heartbeat legacy_lr bins=30 10s/120s class_start class=1 CPU=89.1",
        "VISION_FIT start temporal_LR bins=5 max_iter=2000 wall_cap=120s",
        "VISION_FIT heartbeat temporal_LR bins=5 0s/120s starting class=None CPU=None",
    ]), NOW)
    assert result["fit_short"] == "LR bins=5" and result["worker_cpu"] is None


def test_new_readout_context_updates_profile_and_replay_cannot_replace_kernel_detail():
    result = summarize_job(dict(spec(), stage="evaluate"), {}, dict(status="RUNNING", all_lines=[
        "VISION_READOUT 3class / gray_background / temporal_event_counts: grouped_SVM_search",
        "KERNEL_PROBE fitting_fold C=1 fold=4/5",
        "KERNEL_PROBE heartbeat 10s/90s",
        "Fitting linear diagnostic probes: 3class/v31_reference/temporal_potentials",
        "VISION_FIT heartbeat legacy_lr bins=30 10s/120s class_start class=2 CPU=90",
    ]), NOW)
    assert result["profile"] == "gray_background" and result["representation"] == "temporal_event_counts"
    assert result["fit_short"] == "ALT kernel C=1 fold=4/5"
    assert result["worker_cpu"] is None


def test_staged_extraction_completion_reports_publication_not_readout_validation():
    result = summarize_job(dict(spec(), stage="extract"), {}, dict(status="RUNNING", all_lines=[
        "3class gray_background test_noisy: 540/540", "VISION_STAGE extraction COMPLETE 3class-both conditions 2"
    ]), NOW)
    assert result["execution_stage"] == "extract" and result["gpu_requested"] is True
    assert result["stage_label"] == "Features complete; publishing outputs"
    assert result["fit_detail"] is None and result["overall_progress"] is None
