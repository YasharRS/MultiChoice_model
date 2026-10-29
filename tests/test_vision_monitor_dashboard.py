"""Pure terminal-rendering checks; no Kaggle calls or terminal control sequences."""
import io
from datetime import datetime, timedelta, timezone

import pytest

pytest.importorskip("rich")
from rich.console import Console

from tools.vision_monitor_dashboard import build_dashboard, format_bytes, format_duration


NOW = datetime(2026, 10, 28, 16, 30, tzinfo=timezone.utc)


def summaries():
    values = []
    for job, account, task in (("3class-both", "yasharrs", "3class"),
                               ("4class-reference", "yasharrshahir", "4class"),
                               ("4class-gray", "yshahir", "4class")):
        numbers = (1122, 108, 540) if task == "3class" else (1496, 144, 720)
        values.append(dict(job=job, account=account, task=task, version=1, status="RUNNING", status_label="Running",
                           url=f"https://www.kaggle.com/code/{account}/vision-test", stage="fitting",
                           stage_label="Fitting readouts", profile="gray_background" if job.endswith("gray") else "v31_reference",
                           representation="temporal_potentials", condition_index=1,
                           condition_total=2 if task == "3class" else 1, elapsed_seconds=4200,
                           gpu_names=["Tesla T4", "Tesla T4"] if job.endswith("gray") else [],
                           gpu_label="2 x Tesla T4" if job.endswith("gray") else "Not reported",
                           splits=[dict(key=key, done=n, total=n, complete=True)
                                   for key, n in zip(("train_clean", "test_clean", "test_noisy"), numbers)],
                           recent_logs=["[stderr] [not-a-style] a literal diagnostic message"]))
    return values


def render(values, width=110, height=30, **kwargs):
    stream = io.StringIO()
    console = Console(file=stream, width=width, height=height, color_system=None, force_terminal=False)
    console.print(build_dashboard("20261028t144921z", values, now=NOW, updated_at=NOW,
                                  width=width, height=height, next_poll_in=25, **kwargs))
    return stream.getvalue()


@pytest.mark.parametrize("width,height", [(80, 25), (110, 30), (140, 40)])
def test_all_three_jobs_fit_in_common_terminal_sizes(width, height):
    text = render(summaries(), width, height, show_logs=True)
    assert all(account in text for account in ("yasharrs", "yasharrshahir", "yshahir"))
    assert len(text.splitlines()) <= height
    assert all(len(line) <= width for line in text.splitlines())
    assert "1,122/1,122" in text and "720/720" in text
    assert "profile 1/2" in text
    assert "20:00:00" in text  # 16:30 UTC displayed in Tehran.
    assert "Kaggle jobs continue" in text
    assert "\x1b" not in text


def test_fitting_has_no_fake_overall_progress_and_keeps_gpu_evidence_literal():
    text = render(summaries(), width=140, height=40)
    assert "FITTING (CPU)" in text
    assert "solver/fold progress is not logged" in text
    assert "Fit % / ETA not logged" in text
    assert "100%" not in text
    assert "2 x Tesla T4" in text
    assert "GPU: Not reported" in text


def test_compact_fitting_keeps_class_and_hardware_evidence_visible():
    text = render(summaries(), width=80, height=25)
    assert "Classes: cow / dog / horse" in text
    assert "2 x Tesla T4" in text
    assert "Fit % / ETA not logged" in text


def test_failure_and_read_error_are_distinct_and_markup_is_literal():
    values = summaries()
    values[0].update(status="READ_ERROR", stage="unknown", last_known_status="RUNNING",
                     read_error="[not-a-style] network read timed out")
    values[1].update(status="ERROR", stage="failed", failure="RuntimeError: [not-a-style] CUDA unavailable")
    text = render(values, width=140, height=40, show_logs=True)
    assert "READ UNAVAILABLE" in text
    assert "1 read issue" in text
    assert "last known running" in text
    assert "FAILED" in text and "CUDA unavailable" in text
    assert "[not-a-style]" in text


def test_finished_is_execution_completion_not_scientific_validation():
    values = summaries()
    values[0].update(status="COMPLETE", status_label="Finished", stage="complete")
    text = render(values)
    assert "FINISHED" in text
    assert "report/convergence validation is still required" in text
    assert "validated" not in text.lower()


def test_unknown_extraction_counts_remain_unknown():
    values = summaries()
    values[0].update(stage="extracting", representation=None,
                     splits=[dict(key="train_clean", done=100, total=1122, complete=False),
                             dict(key="test_clean", done=None, total=108, complete=False),
                             dict(key="test_noisy", done=None, total=540, complete=False)])
    text = render(values, width=140, height=40)
    assert "100/1,122" in text
    assert "?/108" in text and "?/540" in text
    assert "Image extraction" in text


def test_last_fetch_and_clock_are_distinct_without_fabricated_stage_age():
    stream = io.StringIO()
    console = Console(file=stream, width=110, color_system=None)
    older = datetime(2026, 10, 28, 16, 29, tzinfo=timezone.utc)
    console.print(build_dashboard("run", summaries(), now=NOW, updated_at=older, width=110, height=30, polling=True))
    text = stream.getvalue()
    assert "20:00:00" in text
    assert "Last fetch 19:59:00" in text
    assert "Checking Kaggle" in text
    assert "stage elapsed" not in text.lower()


@pytest.mark.parametrize("value,expected", [(None, "unknown"), (-1, "unknown"), (float("nan"), "unknown"),
                                            (59, "59s"), (61, "1m 01s"), (3661, "1h 01m"), (90000, "1d 01h")])
def test_duration_is_since_submission_and_handles_missing_values(value, expected):
    assert format_duration(value) == expected


def extended_summaries():
    values = summaries()
    for item in values:
        item["artifacts"] = dict(status="awaiting_publication", available_files=0,
                                  downloaded_files=0, downloaded_bytes=0)
        item["telemetry"] = dict(status="unavailable", available=False,
                                  reason="Kaggle does not expose live resource usage through the API")
    return values


def live_telemetry(item, **changes):
    data = dict(status="live", available=True, identity_validated=True,
                ref=item["url"].removeprefix("https://www.kaggle.com/code/"),
                version_number=item["version"], source="notebook_nvidia_smi",
                measured_at=(NOW - timedelta(seconds=10)).isoformat(),
                gpus=[dict(index=0, name="Tesla T4", utilization_percent=0,
                           memory_used_bytes=1024**3, memory_total_bytes=16 * 1024**3),
                      dict(index=1, name="Tesla T4", utilization_percent=84)])
    data.update(changes)
    return data


@pytest.mark.parametrize("width,height", [(80, 25), (110, 30), (140, 40)])
def test_output_and_gpu_rows_fit_for_all_jobs_without_hiding_counts(width, height):
    text = render(extended_summaries(), width, height, show_logs=True)
    assert len(text.splitlines()) <= height
    assert all(len(line) <= width for line in text.splitlines())
    assert all(account in text for account in ("yasharrs", "yasharrshahir", "yshahir"))
    assert text.count("Outputs") == 3 and text.count("GPU usage") == 3
    assert "1,122/1,122" in text and "720/720" in text
    assert text.count("Not published by Kaggle yet") == 3
    assert text.count("Unavailable / not exposed") == 3
    assert "0%" not in text and "0 available" not in text


def test_downloaded_outputs_show_size_groups_and_frozen_weight_role():
    values = extended_summaries()[:1]
    values[0]["artifacts"] = dict(status="backed_up", available_files=9, available_bytes=2 * 1024**2,
                                  downloaded_files=9, downloaded_bytes=2 * 1024**2,
                                  local_directory=r"C:\Vision outputs\run\3class",
                                  files=[dict(name="reports/[not-a-style].json", group="reports", size_bytes=512,
                                              backup_status="verified"),
                                         dict(name="readouts/logreg.joblib", group="readout_models", size_bytes=1024,
                                              backup_status="verified")],
                                  groups={"readout_models": {"available_files": 4},
                                          "reports": {"available_files": 3},
                                          "features": {"available_files": 2}})
    text = render(values, width=140, height=30, show_logs=True)
    assert "9 available (2.0 MB)" in text
    assert "9 downloaded (2.0 MB) / backed up" in text
    assert "Readout models 4" in text and "Feature caches 2" in text and "Reports 3" in text
    assert "SNN checkpoint = frozen input" in text
    assert "learned readout models: 4" in text
    assert r"C:\Vision outputs\run\3class" in text
    assert "File  saved  readouts/logreg.joblib  (1.0 KB)" in text
    assert "reports/[not-a-style].json" in text
    assert "GPU feed" in text


def test_valid_fresh_exact_job_telemetry_shows_real_zero_and_memory():
    values = extended_summaries()[:1]
    values[0]["telemetry"] = live_telemetry(values[0])
    text = render(values, width=140, height=25)
    assert "LIVE 10s ago" in text
    assert "0: 0% 1.0 GB/16.0 GB" in text
    assert "1: 84%" in text


@pytest.mark.parametrize("changes", [dict(version_number=2), dict(ref="another/notebook"),
                                     dict(identity_validated=False), dict(source="manual_observation")])
def test_wrong_job_or_untrusted_telemetry_never_shows_usage(changes):
    values = extended_summaries()[:1]
    values[0]["telemetry"] = live_telemetry(values[0], **changes)
    text = render(values, width=140, height=25)
    assert "Unavailable" in text
    assert "84%" not in text and "0%" not in text and "LIVE" not in text


def test_old_telemetry_is_explicitly_stale_not_realtime():
    values = extended_summaries()[:1]
    values[0]["telemetry"] = live_telemetry(values[0], measured_at=(NOW - timedelta(minutes=3)).isoformat())
    text = render(values, width=140, height=25)
    assert "STALE 3m 00s ago" in text
    assert "LIVE" not in text


@pytest.mark.parametrize("timestamp", [None, "unknown", "2026-10-28T16:30:00",
                                       (NOW + timedelta(minutes=1)).isoformat()])
def test_missing_ambiguous_or_future_timestamp_is_not_live(timestamp):
    values = extended_summaries()[:1]
    values[0]["telemetry"] = live_telemetry(values[0], measured_at=timestamp)
    text = render(values, width=140, height=25)
    assert "Unavailable / not exposed" in text
    assert "LIVE" not in text and "84%" not in text


def test_unknown_utilization_does_not_become_zero():
    values = extended_summaries()[:1]
    values[0]["telemetry"] = live_telemetry(values[0], gpus=[dict(index=0, utilization_percent=None)])
    text = render(values, width=140, height=25)
    assert "0: ?" in text
    assert "0%" not in text


def test_inventory_read_failure_keeps_existing_backups_and_literal_content():
    values = extended_summaries()[:1]
    values[0]["artifacts"] = dict(status="read_error", available_files=0, downloaded_files=8,
                                  local_directory=r"C:\[not-a-style]\backups")
    text = render(values, width=140, height=25, show_logs=True)
    assert "Inventory read unavailable" in text
    assert "8 already saved locally" in text
    assert "No published output files" not in text
    assert r"C:\[not-a-style]\backups" in text


@pytest.mark.parametrize("value,expected", [(None, "size unknown"), (True, "size unknown"),
                                            (float("nan"), "size unknown"), (-1, "size unknown"),
                                            (0, "0 B"), (1024, "1.0 KB"), (1024**3, "1.0 GB")])
def test_file_sizes_preserve_unknown_and_real_zero(value, expected):
    assert format_bytes(value) == expected


def test_output_inventory_age_is_separate_from_status_fetch_clock():
    values = extended_summaries()
    values[0]["artifacts"]["checked_at"] = (NOW - timedelta(minutes=10)).isoformat()
    values[1]["artifacts"]["checked_at"] = (NOW - timedelta(seconds=25)).isoformat()
    text = render(values, width=80, height=25)
    assert "Outputs [10m old]" in text
    assert "Outputs [25s old]" in text
    assert "Outputs [age unknown]" in text
    assert "Last fetch 20:00:00" in text
    assert text.count("Not published by Kaggle yet") == 3


@pytest.mark.parametrize("checked,expected", [((NOW + timedelta(minutes=1)).isoformat(), "time invalid"),
                                               ("2026-10-28T16:00:00", "age unknown"),
                                               ((NOW - timedelta(hours=2, minutes=15)).isoformat(), "2h 15m old")])
def test_inventory_clock_preserves_ambiguous_and_invalid_time(checked, expected):
    values = extended_summaries()[:1]
    values[0]["artifacts"]["checked_at"] = checked
    assert "Outputs [" + expected + "]" in render(values, width=140, height=30)


def test_details_prioritize_input_and_log_backups_and_file_names_in_three_card_view():
    values = extended_summaries()
    for item in values:
        item.update(stage="extracting", splits=[dict(key="train_clean", done=100, total=1122, complete=False)])
        item["artifacts"].update(
            checked_at=(NOW - timedelta(minutes=8)).isoformat(),
            local_directory=r"C:\Vision\job-output",
            input_weights=dict(role="frozen_input", generated=False, backup_complete=True,
                checkpoint_sha256={item["task"]: "a" * 64},
                files=[dict(task=item["task"], sha256="a" * 64,
                            local_path=r"C:\Vision\inputs\checkpoint-aabb.net", size_bytes=1024,
                            backup_status="verified")]),
            live_log_backup=dict(status="captured", events=37, bytes=2048),
        )
    text = render(values, width=140, height=40, show_logs=True)
    assert text.count("Local backup") == 3
    assert text.count("1/1 saved (1.0 KB)") == 3
    assert text.count("37 entries saved (2.0 KB)") == 3
    assert text.count("Input file  saved") == 3
    assert text.count("checkpoint-aabb.net") == 3
    assert "Image extraction" not in text  # Counts remain above; redundant bar yields to local evidence.
    assert "available (1.0 KB)" not in text  # A frozen checkpoint is not a remote generated output.
    assert "37 available" not in text  # Captured log entries are not published output files.


def test_missing_input_copy_does_not_claim_a_complete_backup():
    values = extended_summaries()[:1]
    values[0]["artifacts"]["input_weights"] = dict(backup_complete=False,
        checkpoint_sha256={"3class": "a" * 64},
        files=[dict(task="3class", backup_status="not_found")])
    text = render(values, width=140, height=25, show_logs=True)
    assert "0/1 saved / incomplete" in text
    assert "Input file  not saved  3class" in text
    assert "No capture recorded; separate from published outputs" in text


def account_roster():
    rows = [dict(account=account, profile="personal" if account == "yasharrshahir" else "default",
                 role="evaluation", status_label="Running", assigned_jobs=[job])
            for job, account in (("3class-both", "yasharrs"),
                                 ("4class-reference", "yasharrshahir"),
                                 ("4class-gray", "yshahir"))]
    rows.append(dict(account="visionbackup", profile="backup", role="backup", status_label="Idle in this run",
                     assigned_jobs=[]))
    return rows


@pytest.mark.parametrize("width,height", [(80, 25), (110, 30), (140, 40), (140, 48), (140, 60)])
def test_all_four_accounts_are_visible_without_adding_a_scientific_job(width, height):
    text = render(extended_summaries(), width, height, accounts=account_roster(), show_logs=True)
    assert all(account in text for account in ("yasharrs", "yasharrshahir", "yshahir", "visionbackup"))
    assert "Idle in this run" in text if height >= 48 else "[backup]" in text
    assert text.count("Images") == 3
    assert text.count("Outputs") == 3 and text.count("GPU usage") == 3
    assert "1,122/1,122" in text and "720/720" in text
    assert "3 running" in text and "4 running" not in text
    assert "Ctrl+C closes viewer" in text
    assert "Fit %/ETA unknown" in text or "Fit % / ETA not logged" in text
    assert len(text.splitlines()) <= height
    assert all(len(line) <= width for line in text.splitlines())
    if height >= 48:
        assert "Kaggle account" in text and "State in this run" in text
        assert "No Vision job assigned (backup)" in text
        assert "personal" in text


def test_roster_read_errors_and_unmatched_assignments_are_not_reported_idle():
    values = extended_summaries()
    values[0].update(status="READ_ERROR", stage="unknown", last_known_status="RUNNING")
    values[1].update(status="ERROR", stage="failed")
    values[2].update(status="UNKNOWN", stage="unknown")
    roster = account_roster()
    roster[-1].update(status_label="Read unavailable", assigned_jobs=["unmatched-vision-job"])
    text = render(values, width=140, height=60, accounts=roster)
    assert "Read unavailable" in text and "Vision job failed" in text
    assert "Vision status unknown" in text
    assert "Idle in this run" not in text
    compact = render(values, width=80, height=25, accounts=roster)
    assert "visionbackup" in compact and "[Read unavailable]" in compact


def test_roster_metadata_is_literal_and_empty_roster_keeps_existing_footer():
    rows = account_roster()
    rows[-1].update(account="backup[not-a-style]", status_label="Read [not-a-style] unavailable")
    text = render(extended_summaries(), width=140, height=60, accounts=rows)
    assert "backup[not-a-style]" in text
    assert "Read [not-a-style] unavailable" in text
    text = render(extended_summaries(), width=80, height=25, accounts=[])
    assert "Kaggle jobs continue" in text


def test_all_accounts_metadata_does_not_require_extended_artifact_fields():
    text = render(summaries(), width=80, height=25, accounts=account_roster())
    assert "visionbackup" in text and "[backup]" in text
    assert "1,122/1,122" in text and "2 x Tesla T4" in text
    assert len(text.splitlines()) <= 25


@pytest.mark.parametrize("width,height", [(80, 25), (110, 30), (140, 40)])
def test_fourth_account_is_obvious_near_top_even_when_footer_is_cropped(width, height):
    roster = account_roster()
    roster[-1]["account"] = "Thisisyrs"
    text = render(extended_summaries(), width=width, height=height, accounts=roster)
    top = "\n".join(text.splitlines()[:3])
    assert "Accounts" in top
    assert all(account in top for account in ("yasharrs", "yasharrshahir", "yshahir", "Thisisyrs"))
    assert text.count("Thisisyrs") >= 1
    assert "Thisisyrs" in "\n".join(text.splitlines()[:-2])
    assert text.count("Outputs") == 3 and text.count("GPU usage") == 3
    assert "1,122/1,122" in text and "720/720" in text


@pytest.mark.parametrize("status,label,short", [
    ("PREPARING", "Benchmark preparing", "benchmark prep"),
    ("RUNNING", "Benchmark running", "benchmark running"),
    ("QUEUED", "Benchmark queued", "benchmark queued"),
    ("COMPLETE", "Benchmark finished", "benchmark finished"),
    ("ERROR", "Benchmark failed", "benchmark failed"),
    ("READ_ERROR", "Benchmark status unavailable", "benchmark unread"),
])
def test_external_benchmark_is_separate_from_vision_assignment_and_counts(status, label, short):
    roster = account_roster()
    roster[-1].update(account="thisisyrs", external_diagnostic=dict(status=status, status_label=label,
        job="fit-benchmark", url="https://www.kaggle.com/code/thisisyrs/fit-benchmark"))
    compact = render(extended_summaries(), width=80, height=25, accounts=roster)
    assert all(account in compact.splitlines()[1] for account in ("thisisyrs", "yasharrs", "yasharrshahir", "yshahir"))
    assert "[" + short + "]" in compact.splitlines()[1]
    assert "3 running" in compact and "4 running" not in compact
    assert compact.count("Images") == 3
    full = render(extended_summaries(), width=140, height=60, accounts=roster)
    assert label in full
    assert "No Vision job assigned; separate benchmark" in full
    assert "Idle in this run" not in full


@pytest.mark.parametrize("width,height", [(80, 25), (110, 30), (140, 60)])
def test_two_diagnostics_do_not_replace_yshahir_original_vision_job(width, height):
    rows = account_roster()
    rows[-1].update(account="thisisyrs", external_diagnostic=dict(status="ERROR", status_label="Benchmark failed"))
    rows[2]["external_diagnostic"] = dict(status="RUNNING", status_label="Benchmark running")
    text = render(extended_summaries(), width=width, height=height, accounts=rows)
    assert "thisisyrs bench fail" in text.splitlines()[1]
    assert "yshahir bench run" in text.splitlines()[1]
    assert all(name in text.splitlines()[1] for name in ("yasharrs", "yasharrshahir", "yshahir", "thisisyrs"))
    assert "3 running" in text and "4 running" not in text
    assert text.count("Images") == 3 and text.count("GPU usage") == 3
    assert len(text.splitlines()) <= height
    if height >= 48:
        assert "Running; Benchmark running" in text


def test_fresh_benchmark_gpu_usage_is_separate_from_all_three_original_cards():
    rows = account_roster()
    url = "https://www.kaggle.com/code/thisisyrs/vision-fit-benchmark-verified"
    diagnostic = dict(status="RUNNING", status_label="Benchmark running", url=url, version_number=1,
                       telemetry=live_telemetry(dict(url=url, version=1)))
    rows[-1].update(account="thisisyrs", external_diagnostic=diagnostic)
    text = render(extended_summaries(), width=180, height=60, accounts=rows)
    assert "Benchmark GPU" in text and "0: 0% / 1: 84%" in text
    assert text.count("GPU usage  Unavailable / not exposed") == 3
    diagnostic["telemetry"]["measured_at"] = (NOW - timedelta(minutes=3)).isoformat()
    stale = render(extended_summaries(), width=180, height=60, accounts=rows)
    assert "Stale" in stale and "84%" not in stale
    diagnostic["telemetry"]["measured_at"] = NOW.isoformat()
    diagnostic["telemetry"]["ref"] = "another/vision-fit-benchmark-verified"
    invalid = render(extended_summaries(), width=180, height=60, accounts=rows)
    assert "84%" not in invalid


def test_staged_cpu_cards_show_actual_fit_context_without_faking_gpu_or_fit_percent():
    values = extended_summaries()
    for value in values:
        value.update(execution_stage="evaluate", gpu_requested=False,
                     fit_short="SVM C=2.4 fold=3 class=2", worker_cpu={"percent": 88.4, "status": "last_logged"})
    text = render(values, width=80, height=25, accounts=account_roster())
    assert "VISION  /  CPU readouts" in text
    assert text.count("Not requested (CPU fitting)") == 3
    assert text.count("SVM C=2.4 fold=3 class=2") == 3
    assert "0%" not in text
    assert "88.4%" in text and "last logged" in text
    assert len(text.splitlines()) <= 25
