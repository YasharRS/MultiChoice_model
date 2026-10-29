"""Pure, conservative interpretation of frozen-Vision job and log signals.

This module never contacts Kaggle or writes state. Percentages describe image
extraction only; a fitting log is not evidence of solver progress or convergence.
"""
from __future__ import annotations

import ast
from collections import Counter
from datetime import datetime, timezone
import math
import re


SPLITS = ("train_clean", "test_clean", "test_noisy")
SPLIT_LABELS = {"train_clean": "Clean training", "test_clean": "Clean test", "test_noisy": "Noisy test"}
PROFILE_LABELS = {"v31_reference": "Reference", "gray_background": "Gray padding"}
REPRESENTATION_LABELS = {"temporal_potentials": "Conv3 potentials", "temporal_event_counts": "First-event counts"}
REPRESENTATIONS = tuple(REPRESENTATION_LABELS)
STATUS_LABELS = {"RUNNING": "Running", "QUEUED": "Queued", "COMPLETE": "Finished",
                 "ERROR": "Failed", "CANCEL_REQUESTED": "Cancelling",
                 "CANCEL_ACKNOWLEDGED": "Cancelled", "NEW_SCRIPT": "Draft",
                 "NOT_SUBMITTED": "Not submitted", "READ_ERROR": "Read unavailable", "UNKNOWN": "Unknown"}
EXTRACTION = re.compile(r"\b(3class|4class)\s+(v31_reference|gray_background)\s+(train_clean|test_clean|test_noisy):\s*(\d+)\s*/\s*(\d+)\b")
FITTING = re.compile(r"Fitting linear diagnostic probes:\s*(3class|4class)/(v31_reference|gray_background)/(temporal_potentials|temporal_event_counts)\b")
READOUT_CONTEXT = re.compile(r"(3class|4class)\s*/\s*(v31_reference|gray_background)\s*/\s*(temporal_potentials|temporal_event_counts)")
ERROR = re.compile(r"\b(?:[A-Za-z][\w.]*(?:Error|Exception)|FAILED)\s*:")
ANSI = re.compile(r"\x1b\][^\x07]*(?:\x07|\x1b\\)|\x1b\[[0-?]*[ -/]*[@-~]")
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
CHATTER = re.compile(r"^(?:\[stderr\]\s*)?(?:\[NbConvertApp\]|0\.00s\s*-|Debugger warning:|WARNING: Running pip|\[notice\]|Collecting |Downloading |Installing collected|Attempting uninstall:|Found existing installation:|Uninstalling |Successfully (?:installed|uninstalled)|Processing /|Building wheel|Created wheel|Stored in directory|Requirement already satisfied|/usr/.*SyntaxWarning:)")


def _clean(value):
    text = CONTROL.sub("", ANSI.sub("", str(value))).strip()
    text = re.sub(r"https?://[^\s\"'<>]+", "[URL omitted]", text)
    text = re.sub(r"(?i)(bearer|token|password|api[_ -]?key)([\s:=]+)[^\s,;]+", r"\1\2[redacted]", text)
    return text[:700]


def _aware(value):
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    elif isinstance(value, (int, float)) and not isinstance(value, bool) and 946684800 <= value <= 4102444800:
        try:
            parsed = datetime.fromtimestamp(value, timezone.utc)
        except (ValueError, OSError, OverflowError):
            return None
    else:
        return None
    return parsed.astimezone(timezone.utc) if parsed.tzinfo is not None else None


def _events_and_lines(polled):
    events = [e for e in polled.get("events", []) if isinstance(e, dict)]
    # Kaggle's `time` is relative to session start, not to submission or polling.
    if events and all(isinstance(e.get("time"), (int, float)) and math.isfinite(e["time"]) for e in events):
        events = sorted(events, key=lambda e: e["time"])
    if events:
        raw = []
        for event in events:
            value = event.get("data", event.get("text", event.get("message", "")))
            value = "".join(map(str, value)) if isinstance(value, list) else str(value)
            prefix = "[stderr] " if event.get("stream_name", event.get("name")) == "stderr" else ""
            raw.extend(prefix + line for line in value.replace("\r", "\n").splitlines())
    else:
        raw = polled.get("all_lines", polled.get("lines", []))
        raw = raw.splitlines() if isinstance(raw, str) else raw
    lines = []
    for value in raw:
        line = _clean(value)
        if line and (not lines or line != lines[-1]):
            lines.append(line)
    return events, lines


def _activity(events, polled, now):
    dates = []
    for event in events:
        for key in ("timestamp", "emitted_at", "created_at", "observed_at"):
            parsed = _aware(event.get(key))
            if parsed is not None and parsed <= now:
                dates.append((parsed, "observed" if key == "observed_at" else "event_timestamp"))
                break
    for key, basis in (("last_event_at", "event_timestamp"), ("last_new_log_observed_at", "observed")):
        parsed = _aware(polled.get(key))
        if parsed is not None and parsed <= now:
            dates.append((parsed, basis))
    relative = [float(e["time"]) for e in events if isinstance(e.get("time"), (int, float)) and math.isfinite(e["time"]) and e["time"] >= 0]
    if not dates:
        return None, None, max(relative, default=None)
    latest, basis = max(dates, key=lambda pair: pair[0])
    return (now - latest).total_seconds(), basis, max(relative, default=None)


def _gpu(deployment, lines):
    names = deployment.get("actual_gpu_names")
    source = "deployment" if names else None
    if not names:
        for line in lines:
            match = re.search(r"GPU confirmed:\s*(\[[^\]]*\])", line)
            if match:
                try:
                    names = ast.literal_eval(match.group(1))
                    source = "hardware_log"
                except (ValueError, SyntaxError):
                    pass
    if not isinstance(names, list) or not names or any(not isinstance(n, str) for n in names):
        return [], "Not reported", None
    names = [_clean(name)[:70] for name in names[:8]]
    label = ", ".join((f"{count} x {name}" if count > 1 else name) for name, count in Counter(names).items())
    return names, label, source


def _fit_signals(lines, conditions, phase):
    """Retain the furthest known pipeline phase; never invent fit percentages."""
    context, best, detail, cpu = None, None, None, None
    hint, extraction_complete = None, False
    for line in lines:
        match = READOUT_CONTEXT.search(line)
        if match and (match[1], match[2]) in conditions:
            context = tuple(match.groups())
        if line.startswith("VISION_STAGE extraction START"):
            hint = "extracting"
        elif line.startswith("VISION_STAGE extraction COMPLETE"):
            extraction_complete = True
        elif line.startswith("VISION_STAGE evaluation START"):
            hint = "fitting"
        if not line.startswith(("VISION_FIT ", "VISION_EVALUATION ", "VISION_READOUT ", "KERNEL_PROBE ", "READOUT_REPRESENTATION_FINISHED ")):
            continue
        if phase and context is not None and context != tuple(phase[2:]):
            continue  # Replayed old task/profile/representation cannot replace the current detail.
        hint = "fitting"
        rank = (0, 0)
        if line.startswith("KERNEL_PROBE "):
            rank = (30, 0)
        elif line.startswith("READOUT_REPRESENTATION_FINISHED "):
            rank = (40, 0)
        elif re.search(r"(?:grouped_SVM|\bsvm\b)", line, re.I):
            rank = (21 if "final_refit" in line else 20, 0)
        elif re.search(r"prefix[_= ]?(\d+)|\bbins=(\d+)", line) and "legacy_lr" not in line:
            prefix = re.search(r"prefix[_= ]?(\d+)|\bbins=(\d+)", line)
            rank = (10, int(next(value for value in prefix.groups() if value is not None)))
        elif re.search(r":\s*complete\b", line):
            rank = (25, 0)
        if line.startswith("KERNEL_PROBE heartbeat") and best == rank and detail is not None:
            continue
        if best is None or rank >= best:
            if best is None or rank > best or line.startswith("VISION_FIT start "):
                cpu = None
            best = rank
            detail = _clean(line)[:240]
            match_cpu = re.search(r"\bCPU=(None|[0-9]+(?:\.[0-9]+)?)\b", line)
            if match_cpu and match_cpu[1] != "None":
                value = float(match_cpu[1])
                if math.isfinite(value) and 0 <= value <= 10000:
                    cpu = dict(percent=value, status="last_logged", source="worker_log",
                               measured_at=None, note="Last logged worker CPU; log has no wall-clock measurement timestamp")
    return detail, cpu, hint, extraction_complete


def _fit_short(detail):
    if not detail:
        return None
    if detail.startswith("READOUT_REPRESENTATION_FINISHED"):
        return "Representation saved"
    if detail.startswith("KERNEL_PROBE"):
        parts = ["ALT kernel"]
    elif "temporal_LR" in detail or "prefix_" in detail:
        parts = ["LR"]
    elif "svm" in detail.lower():
        parts = ["SVM"]
    else:
        parts = ["LR"]
    for pattern, name in ((r"\bC=([0-9.eE+-]+)", "C"), (r"\bfold=([0-9/]+)", "fold"),
                          (r"\bbins=(\d+)|\bprefix_(\d+)", "bins"), (r"\bclass=(\d+)", "class")):
        match = re.search(pattern, detail)
        if match:
            parts.append(name + "=" + next(value for value in match.groups() if value is not None))
    if "cached" in detail:
        parts.append("cached")
    match = re.search(r"\bstatus=([A-Za-z_]+)", detail)
    if match:
        parts.append(match[1])
    elif "_saved" in detail or "LR_saved" in detail:
        parts.append("saved")
    elif detail.startswith(("VISION_EVALUATION", "VISION_READOUT")) and re.search(r":\s*complete\b", detail):
        return "Readouts saved"
    return " ".join(parts)


def summarize_job(job_spec, deployment_entry, polled_result, now):
    """Return evidence-based display data; ``now`` must be timezone-aware.

    Prefer full raw ``events``; otherwise pass full parsed messages as
    ``all_lines``. Existing ``lines`` tails remain supported. Event ``time``
    numbers never become wall-clock activity ages. ``extraction_fraction`` is
    not whole-job progress, and ``fit_progress`` is always unknown with the
    current notebook logs.
    """
    now = _aware(now)
    if now is None:
        raise ValueError("now must be a timezone-aware datetime")
    spec, saved, polled = job_spec, deployment_entry, polled_result
    events, lines = _events_and_lines(polled)
    tasks, profiles = list(spec.get("tasks", [])), list(spec.get("profiles", []))
    conditions = [(task, profile) for task in tasks for profile in profiles]
    observations, phase = {}, None
    for line in lines:
        match = EXTRACTION.search(line)
        if match:
            task, profile, split, done, total = match.groups()
            if (task, profile) in conditions and 0 <= int(done) <= int(total) and int(total) > 0:
                key = (task, profile, split)
                previous = observations.get(key)
                if previous is None or int(done) >= previous[0]:
                    observations[key] = (int(done), int(total))
                candidate = (conditions.index((task, profile)), 0, task, profile, None)
                if phase is None or candidate[:2] > phase[:2]:
                    phase = candidate
        match = FITTING.search(line)
        if match:
            task, profile, representation = match.groups()
            if (task, profile) in conditions:
                candidate = (conditions.index((task, profile)), 1 + REPRESENTATIONS.index(representation), task, profile, representation)
                if phase is None or candidate[:2] >= phase[:2]:
                    phase = candidate
        match = READOUT_CONTEXT.search(line) if line.startswith(("VISION_EVALUATION", "VISION_READOUT", "READOUT_REPRESENTATION_FINISHED")) else None
        if match and (match[1], match[2]) in conditions:
            candidate = (conditions.index((match[1], match[2])), 1 + REPRESENTATIONS.index(match[3]), *match.groups())
            if phase is None or candidate[:2] >= phase[:2]:
                phase = candidate
    task = phase[2] if phase else (tasks[0] if len(tasks) == 1 else None)
    profile = phase[3] if phase else (profiles[0] if len(profiles) == 1 else None)
    representation = phase[4] if phase else None
    status = str(polled.get("status", "UNKNOWN")).upper()
    stage = "fitting" if phase and phase[1] > 0 else "extracting" if phase else "unknown"
    fit_detail, worker_cpu, stage_hint, extracted_marker = _fit_signals(lines, conditions, phase)
    if stage == "unknown" and stage_hint:
        stage = stage_hint
    execution_stage = spec.get("stage")
    gpu_requested = False if execution_stage == "evaluate" or spec.get("enable_gpu") is False else True if execution_stage in ("extract", "reference_control") else None
    original_fit_detail = ("One clean-reference LogReg fit; no SVM or time-prefix fits."
        if execution_stage == "reference_control" else
        "LogReg, 5-fold SVM selection and time-prefix readouts; solver/fold progress is not logged.")
    stage_label = "Fitting readouts" if stage == "fitting" else "Extracting features" if stage == "extracting" else "Waiting for progress logs"
    detail = (fit_detail or original_fit_detail) if stage == "fitting" else "Frozen SNN extraction on image splits." if stage == "extracting" else "No confirmed processing stage is available yet."
    if execution_stage == "evaluate":
        stage_label = "CPU readouts; GPU not requested" if stage == "fitting" else stage_label
    elif execution_stage == "extract" and extracted_marker:
        stage_label, detail = "Features complete; publishing outputs", "All requested frozen feature caches passed extraction checks."
    if status == "QUEUED":
        stage, stage_label, detail = "queued", "Waiting for worker", "Kaggle has queued this submitted version."
    elif status == "COMPLETE":
        stage, stage_label, detail = "complete", "Execution finished", "Completion alone does not validate results; reports and convergence must be checked."
    elif status in ("ERROR", "CANCEL_ACKNOWLEDGED"):
        stage, stage_label, detail = "failed", ("Execution failed" if status == "ERROR" else "Execution cancelled"), "Inspect the retained error and reports."
    elif status in ("READ_ERROR", "UNKNOWN"):
        stage, stage_label, detail = "unknown", "Live read unavailable", "The notebook state could not be refreshed; its last known state is shown separately."
    elif status in ("NOT_SUBMITTED", "NEW_SCRIPT", "CANCEL_REQUESTED"):
        stage, stage_label, detail = "unknown", STATUS_LABELS[status], "No current extraction or fitting progress is confirmed."
    expected = spec.get("expected_counts", {}).get(task, {})
    entered_fitting = bool((phase and phase[1] > 0) or (execution_stage == "evaluate" and fit_detail))
    splits = []
    for key in SPLITS:
        if execution_stage == "reference_control" and key not in expected:
            continue
        seen = observations.get((task, profile, key))
        target = expected.get(key)
        # Entering the checked workflow's fitting phase confirms extraction has
        # returned for all splits, even if an earlier progress line was omitted.
        done, total = seen if seen else (None, target)
        basis = "log" if seen else "not_logged"
        if entered_fitting and target is not None and (seen is None or seen[1] == target):
            done, total, basis = int(target), int(target), "entered_fitting"
        splits.append(dict(key=key, label=SPLIT_LABELS[key], done=done, total=total,
                           expected_total=target, complete=done is not None and done == total,
                           observed_done=seen[0] if seen else None, basis=basis,
                           matches_expected=(seen[1] == target) if seen and target is not None else None))
    known = all(item["done"] is not None and item["total"] for item in splits)
    mismatched = any(item["matches_expected"] is False for item in splits)
    extraction_done = sum(item["done"] for item in splits) if known else None
    extraction_total = sum(item["total"] for item in splits) if known else None
    submitted = _aware(saved.get("submitted_at"))
    elapsed = (now - submitted).total_seconds() if submitted is not None and submitted <= now else None
    activity_age, activity_basis, log_elapsed = _activity(events, polled, now)
    gpu_names, gpu_label, gpu_source = _gpu(saved, lines)
    if gpu_requested is False:
        gpu_names, gpu_label, gpu_source = [], "CPU readouts; GPU not requested", "execution_stage"
    failures = [line for line in lines if ERROR.search(line) and "SyntaxWarning" not in line]
    failure = _clean(polled.get("failure_message") or (failures[-1] if failures and status in ("ERROR", "CANCEL_ACKNOWLEDGED") else "")) or None
    brief = [line for line in lines if not CHATTER.search(line)]
    return dict(job=spec.get("job"), account=spec.get("account"), version=polled.get("version", saved.get("version_number")),
                url=polled.get("url", "https://www.kaggle.com/code/" + spec.get("kernel_slug", "")),
                status=status, status_label=STATUS_LABELS.get(status, status.replace("_", " ").title()),
                last_known_status=polled.get("previous_status", polled.get("last_known_status", saved.get("status"))), stage=stage, stage_label=stage_label, stage_detail=detail,
                task=task, profile=profile, profile_label=PROFILE_LABELS.get(profile, "Not reported"),
                representation=representation, representation_label=REPRESENTATION_LABELS.get(representation, "Not reported"),
                condition_index=(phase[0] + 1) if phase else None, condition_total=len(conditions),
                splits=splits, extraction_done=extraction_done, extraction_total=extraction_total,
                extraction_fraction=extraction_done / extraction_total if extraction_total and not mismatched else None,
                extraction_complete=not mismatched and (entered_fitting or (known and all(s["complete"] for s in splits))),
                fit_progress=None, overall_progress=None, fit_detail=fit_detail, fit_short=_fit_short(fit_detail), worker_cpu=worker_cpu,
                execution_stage=execution_stage, gpu_requested=gpu_requested,
                elapsed_seconds=elapsed, elapsed_label="Since submitted",
                last_activity_age_seconds=activity_age, last_activity_basis=activity_basis,
                last_log_elapsed_seconds=log_elapsed, gpu_names=gpu_names, gpu_label=gpu_label,
                gpu_evidence_source=gpu_source, requested_gpu=spec.get("requested_machine_shape", saved.get("machine_shape")),
                recent_logs=brief[-6:], failure=failure,
                notes=["Logged split totals differ from the configured dataset; extraction progress is unconfirmed."] if mismatched else [],
                read_error=_clean(polled["error"].get("message", polled["error"])) if isinstance(polled.get("error"), dict) else None,
                log_error=_clean(polled["log_error"].get("message", polled["log_error"])) if isinstance(polled.get("log_error"), dict) else None)
