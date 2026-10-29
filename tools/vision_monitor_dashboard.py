"""Rich renderables for the read-only Vision monitor; no network or state writes."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import math
from pathlib import PureWindowsPath
import re
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from rich import box
from rich.console import Group
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text


JOB_NAMES = {
    "3class-both": "Three classes",
    "4class-reference": "Four classes / reference",
    "4class-gray": "Four classes / gray padding",
}
CLASSES = {"3class": "cow / dog / horse", "4class": "car / cow / cup / pear"}
PROFILE_NAMES = {"v31_reference": "Reference", "gray_background": "Gray padding"}
REPRESENTATION_NAMES = {"temporal_potentials": "Potentials", "temporal_event_counts": "First events"}
COLORS = {"RUNNING": "cyan", "QUEUED": "yellow", "COMPLETE": "green", "ERROR": "bright_red",
          "READ_ERROR": "yellow", "UNKNOWN": "yellow", "NOT_SUBMITTED": "grey70",
          "CANCEL_REQUESTED": "yellow", "CANCEL_ACKNOWLEDGED": "grey70", "NEW_SCRIPT": "grey70"}
BADGES = {"COMPLETE": "FINISHED", "READ_ERROR": "READ UNAVAILABLE", "ERROR": "FAILED",
          "CANCEL_ACKNOWLEDGED": "CANCELLED", "CANCEL_REQUESTED": "CANCELLING",
          "NOT_SUBMITTED": "NOT SUBMITTED", "NEW_SCRIPT": "DRAFT"}


def _one_line(value):
    """Treat every fetched string as literal content, never Rich markup."""
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _number(value):
    return "?" if value is None else f"{int(value):,}"


def format_duration(seconds):
    if not isinstance(seconds, (int, float)) or isinstance(seconds, bool) or not math.isfinite(seconds) or seconds < 0:
        return "unknown"
    seconds = int(seconds)
    days, rest = divmod(seconds, 86400)
    hours, rest = divmod(rest, 3600)
    minutes, seconds = divmod(rest, 60)
    if days:
        return f"{days}d {hours:02d}h"
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {seconds:02d}s"
    return f"{seconds}s"


def format_bytes(value):
    """Unknown inventory sizes must never become a fabricated zero-byte file."""
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value < 0:
        return "size unknown"
    value = float(value)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{int(value)} B" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024


def _count(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0:
        return int(value)
    return None


def _inventory_age(data, now):
    checked = _datetime(data.get("checked_at"))
    if checked is None:
        return "age unknown"
    age = (now - checked).total_seconds()
    if age < -5:
        return "time invalid"
    age = max(0, int(age))
    if age < 60:
        return f"{age}s old"
    if age < 3600:
        return f"{age // 60}m old"
    if age < 86400:
        return f"{age // 3600}h {age % 3600 // 60:02d}m old"
    return f"{age // 86400}d old"


def _artifacts_line(summary, now):
    data = summary.get("artifacts") or {}
    status = data.get("status", "unknown")
    text = Text("Outputs [" + _inventory_age(data, now) + "]  ", style="grey70")
    available, downloaded = _count(data.get("available_files")), _count(data.get("downloaded_files"))
    if status == "awaiting_publication":
        text.append("Not published by Kaggle yet", style="yellow")
        text.append("  |  backup waiting", style="grey70")
    elif status == "not_submitted":
        text.append("Notebook has not been submitted", style="grey70")
    elif status in ("read_error", "error"):
        text.append("Inventory read unavailable", style="yellow")
        if downloaded:
            text.append(f"  |  {downloaded:,} already saved locally", style="green")
    elif status == "no_outputs" or available == 0:
        text.append("No published output files", style="grey70")
        text.append("  |  no new files to download", style="grey70")
    elif available is not None:
        text.append(f"{available:,} available", style="white")
        if data.get("available_bytes") is not None:
            text.append(" (" + format_bytes(data["available_bytes"]) + ")", style="grey70")
        text.append("  |  ", style="grey50")
        text.append(f"{downloaded:,}" if downloaded is not None else "?", style="green" if downloaded else "yellow")
        text.append(" downloaded", style="grey70")
        if data.get("downloaded_bytes") is not None:
            text.append(" (" + format_bytes(data["downloaded_bytes"]) + ")", style="grey70")
        if status == "backing_up":
            text.append(" / downloading", style="cyan")
        elif status == "partial":
            text.append(" / incomplete", style="yellow")
        elif status == "backed_up" and downloaded is not None and downloaded >= available:
            text.append(" / backed up", style="green")
    else:
        text.append("Inventory not read yet", style="grey70")
    text.no_wrap, text.overflow = True, "ellipsis"
    return text


def _artifact_groups(summary):
    groups = (summary.get("artifacts") or {}).get("groups") or {}
    names = (("readout_models", "Readout models"), ("features", "Feature caches"),
             ("reports", "Reports"), ("predictions", "Predictions"),
             ("checkpoints", "Checkpoints"), ("logs", "Logs"))
    text = Text("Files  ", style="grey70")
    populated = []
    for key, label in names:
        item = groups.get(key)
        number = _count(item.get("available_files")) if isinstance(item, dict) else _count(item)
        if number:
            populated.append((label, number))
    for index, (label, number) in enumerate(populated):
        if index:
            text.append("  |  ", style="grey50")
        text.append(f"{label} {number:,}", style="white")
    if not populated:
        text.append("Published file categories are not available yet", style="grey70")
    text.no_wrap, text.overflow = True, "ellipsis"
    return text


def _weights_note(summary):
    data = summary.get("artifacts") or {}
    text = Text("Weights  ", style="grey70")
    text.append("SNN checkpoint = frozen input", style="white")
    inputs = data.get("input_weights") or {}
    files = inputs.get("files") or []
    files = [item for item in files if isinstance(item, dict)] if isinstance(files, list) else []
    expected = inputs.get("checkpoint_sha256") or {}
    expected_count = len(expected) if isinstance(expected, dict) and expected else len(files)
    saved = [item for item in files if item.get("backup_status") in ("downloaded", "verified")]
    if expected_count:
        complete = inputs.get("backup_complete") is True and len(saved) >= expected_count
        text.append(f"  |  {len(saved)}/{expected_count} saved", style="green" if complete else "yellow")
        sizes = [_count(item.get("size_bytes")) for item in saved]
        if saved and all(value is not None for value in sizes):
            text.append(" (" + format_bytes(sum(sizes)) + ")", style="grey70")
        if not complete:
            text.append(" / incomplete", style="yellow")
    else:
        text.append("  |  input backup not checked", style="grey70")
    group = (data.get("groups") or {}).get("readout_models", {})
    number = _count(group.get("available_files")) if isinstance(group, dict) else _count(group)
    if number is not None:
        text.append(f"  |  learned readout models: {number:,}", style="white")
    else:
        text.append("; learned outputs are the linear readouts", style="grey70")
    text.no_wrap, text.overflow = True, "ellipsis"
    return text


def _live_log_backup(summary):
    data = (summary.get("artifacts") or {}).get("live_log_backup") or {}
    text = Text("Live log backup  ", style="grey70")
    events, size = _count(data.get("events")), _count(data.get("bytes"))
    if data.get("status") == "captured" and events is not None:
        text.append(f"{events:,} entries saved", style="green")
        if size is not None:
            text.append(" (" + format_bytes(size) + ")", style="grey70")
        text.append("; separate from published outputs", style="grey70")
    elif data.get("status") == "unavailable":
        text.append("Capture unavailable; separate from published outputs", style="yellow")
    else:
        text.append("No capture recorded; separate from published outputs", style="grey70")
    text.no_wrap, text.overflow = True, "ellipsis"
    return text


def _telemetry(summary, now):
    """Defense-in-depth: a label saying live is insufficient without identity/time."""
    data = summary.get("telemetry") or {}
    if data.get("status") not in ("live", "stale"):
        return "unavailable", data, None
    expected = _one_line(summary.get("url")).removeprefix("https://www.kaggle.com/code/")
    actual = _one_line(data.get("ref"))
    version = data.get("version_number", data.get("version"))
    if (not data.get("identity_validated") or not expected or actual != expected
            or version != summary.get("version")
            or data.get("source") not in ("notebook_nvidia_smi", "kaggle_resource_usage")):
        return "wrong_session", data, None
    measured = _datetime(data.get("measured_at", data.get("sampled_at")))
    if measured is None:
        return "unavailable", data, None
    age = (now - measured).total_seconds()
    if age < -5:
        return "unavailable", data, None
    if age > 90 or data.get("status") == "stale":
        return "stale", data, max(0, age)
    return "live", data, max(0, age)


def _gpu_usage(summary, now):
    if summary.get("gpu_requested") is False:
        text = Text("GPU usage  ", style="grey70")
        text.append("Not requested (CPU fitting)", style="grey70")
        cpu = summary.get("worker_cpu") or {}
        value = cpu.get("percent")
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0:
            text.append(f"  |  Worker CPU (last logged): {value:g}%", style="white")
        text.no_wrap, text.overflow = True, "ellipsis"
        return text
    state, data, age = _telemetry(summary, now)
    text = Text("GPU usage  ", style="grey70")
    if state == "wrong_session":
        text.append("Unavailable (different run/version)", style="yellow")
    elif state == "unavailable":
        text.append("Unavailable / not exposed", style="yellow")
        if summary.get("gpu_names"):
            text.append("  |  " + _one_line(summary.get("gpu_label")), style="grey70")
    else:
        text.append("LIVE" if state == "live" else "STALE", style="cyan" if state == "live" else "yellow")
        text.append(" " + format_duration(age) + " ago", style="grey70")
        for index, gpu in enumerate(data.get("gpus") or []):
            if not isinstance(gpu, dict):
                continue
            identifier = gpu.get("index", index)
            identifier = str(identifier) if isinstance(identifier, int) else str(index)
            value = gpu.get("utilization_percent", gpu.get("usage_percent"))
            valid = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and 0 <= value <= 100
            percent = f"{value:g}%" if valid else "?"
            text.append(f"  |  {identifier}: {percent}", style="white" if state == "live" else "grey70")
            used, total = gpu.get("memory_used_bytes"), gpu.get("memory_total_bytes")
            if _count(used) is not None and _count(total):
                text.append(" " + format_bytes(used) + "/" + format_bytes(total), style="grey70")
    text.no_wrap, text.overflow = True, "ellipsis"
    return text


def _backup_location(summary):
    data = summary.get("artifacts") or {}
    text = Text("Local backup  ", style="grey70")
    directory = _one_line(data.get("local_directory"))
    text.append(directory or "Waiting for a published-file inventory", style="white")
    if directory:
        try:
            text.stylize("link " + PureWindowsPath(directory).as_uri())
        except ValueError:
            pass
    text.no_wrap, text.overflow = True, "ellipsis"
    return text


def _artifact_files(summary, limit=3):
    """A small literal file manifest; download URLs never enter the renderer."""
    files = (summary.get("artifacts") or {}).get("files") or []
    rows = []
    if not isinstance(files, list):
        return rows
    # Learned models and reports are most useful to recognize at a glance.
    priorities = {"readout_models": 0, "reports": 1, "checkpoints": 2, "features": 3}
    files = sorted((item for item in files if isinstance(item, dict)),
                   key=lambda item: priorities.get(item.get("group"), 4))
    for item in files[:limit]:
        name = _one_line(item.get("name"))
        if not name:
            continue
        saved = item.get("backup_status") in ("downloaded", "verified")
        text = Text("File  ", style="grey70")
        text.append("saved" if saved else "remote", style="green" if saved else "yellow")
        text.append("  " + name, style="white")
        text.append("  (" + format_bytes(item.get("size_bytes")) + ")", style="grey70")
        text.no_wrap, text.overflow = True, "ellipsis"
        rows.append(text)
    if len(rows) < limit:
        files = ((summary.get("artifacts") or {}).get("input_weights") or {}).get("files") or []
        files = [item for item in files if isinstance(item, dict)] if isinstance(files, list) else []
        for item in files[:limit - len(rows)]:
            path = _one_line(item.get("local_path"))
            saved = item.get("backup_status") in ("downloaded", "verified")
            text = Text("Input file  ", style="grey70")
            text.append("saved" if saved else "not saved", style="green" if saved else "yellow")
            text.append("  " + _one_line(item.get("task")), style="white")
            if path:
                text.append("  " + PureWindowsPath(path).name, style="white")
                try:
                    text.stylize("link " + PureWindowsPath(path).as_uri())
                except ValueError:
                    pass
            text.no_wrap, text.overflow = True, "ellipsis"
            rows.append(text)
    return rows


def _telemetry_detail(summary):
    text = Text("GPU feed  ", style="grey70")
    text.append(_one_line((summary.get("telemetry") or {}).get("reason")) or
                "No authenticated usage measurements are connected.", style="grey70")
    text.no_wrap, text.overflow = True, "ellipsis"
    return text


def _datetime(value):
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else None
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            return parsed if parsed.tzinfo is not None else None
        except ValueError:
            return None
    return None


def _local(value, timezone_name):
    try:
        zone = ZoneInfo(timezone_name)
        label = "Tehran" if timezone_name == "Asia/Tehran" else timezone_name
    except ZoneInfoNotFoundError:
        # Windows may not provide tzdata. Iran's present offset is sufficient
        # for this live dashboard, and the offset is shown explicitly.
        if timezone_name == "Asia/Tehran":
            zone, label = timezone(timedelta(hours=3, minutes=30)), "UTC+03:30"
        else:
            zone, label = timezone.utc, "UTC (timezone unavailable)"
    return value.astimezone(zone), label


def _stage(summary):
    stage = summary.get("stage")
    if (summary.get("execution_stage") == "extract" and stage == "extracting"
            and summary.get("stage_label") == "Features complete; publishing outputs"):
        return "FEATURES COMPLETE / PUBLISHING"
    labels = {"fitting": "FITTING (CPU)", "extracting": "EXTRACTING (SNN)",
              "queued": "WAITING FOR WORKER", "complete": "EXECUTION FINISHED",
              "failed": "EXECUTION STOPPED", "unknown": "AWAITING PROGRESS"}
    if summary.get("status") == "READ_ERROR":
        return "REFRESH UNAVAILABLE"
    return labels.get(stage, _one_line(summary.get("stage_label")) or "AWAITING PROGRESS")


def _phase(summary):
    fitting_detail = summary.get("fit_short") if summary.get("stage") == "fitting" else None
    text = Text("CPU FIT" if fitting_detail else _stage(summary), style="bold")
    profile = PROFILE_NAMES.get(summary.get("profile"))
    representation = REPRESENTATION_NAMES.get(summary.get("representation"))
    if profile:
        text.append("  |  " + profile, style="white")
    if representation:
        text.append(" / " + representation, style="white")
    if fitting_detail:
        text.append("  |  " + _one_line(fitting_detail), style="cyan")
    index, total = summary.get("condition_index"), summary.get("condition_total")
    if not fitting_detail and index is not None and isinstance(total, int) and total > 1:
        text.append(f"  |  profile {index}/{total}", style="grey70")
    text.no_wrap = True
    text.overflow = "ellipsis"
    return text


def _counts(summary):
    text = Text("Images  ", style="grey70")
    names = {"train_clean": "Train", "test_clean": "Clean test", "test_noisy": "Noisy test"}
    splits = summary.get("splits", [])
    for index, item in enumerate(splits):
        if index:
            text.append("   ", style="grey50")
        total = item.get("total", item.get("expected_total"))
        style = "bright_red" if item.get("matches_expected") is False else "green" if item.get("complete") else "white"
        text.append(names.get(item.get("key"), item.get("label", "Split")) + " ", style="grey70")
        text.append(_number(item.get("done")) + "/" + _number(total), style=style)
    if not splits:
        text.append("No extraction counts reported", style="grey70")
    text.no_wrap, text.overflow = True, "ellipsis"
    return text


def _detail(summary):
    status, stage = summary.get("status"), summary.get("stage")
    if status == "READ_ERROR":
        previous = summary.get("last_known_status")
        message = "Read unavailable"
        if previous and previous != "READ_ERROR":
            message += "; last known " + str(previous).replace("_", " ").lower()
        if summary.get("read_error"):
            message += ": " + _one_line(summary["read_error"])
        return Text(message, style="yellow", no_wrap=True, overflow="ellipsis")
    if stage == "failed":
        message = _one_line(summary.get("failure")) or "Execution stopped; inspect retained logs and reports."
        return Text(message, style="bright_red", no_wrap=True, overflow="ellipsis")
    messages = {
        "fitting": "CPU readouts; solver/fold progress is not logged.",
        "extracting": "Image progress only; readout fitting follows extraction.",
        "queued": "Waiting for Kaggle to allocate a worker.",
        "complete": "Execution ended; report/convergence validation is still required.",
    }
    message = messages.get(stage, _one_line(summary.get("stage_detail")) or "No confirmed stage is available yet.")
    age = summary.get("last_activity_age_seconds")
    if age is not None and summary.get("last_activity_basis") == "observed":
        message += "  Logs unchanged in viewer: " + format_duration(age)
    return Text(message, style="grey70", no_wrap=True, overflow="ellipsis")


def _extraction_bar(summary):
    if summary.get("stage") != "extracting":
        return None
    candidates = [item for item in summary.get("splits", []) if item.get("done") is not None
                  and item.get("total") and not item.get("complete")]
    if not candidates:
        return None
    current = candidates[0]
    table = Table.grid(expand=True, padding=(0, 1))
    table.add_column(no_wrap=True)
    table.add_column(ratio=1)
    table.add_column(no_wrap=True)
    table.add_row(Text("Image extraction", style="grey70"),
                  ProgressBar(total=current["total"], completed=current["done"], complete_style="cyan", finished_style="cyan"),
                  Text(f"{_number(current['done'])}/{_number(current['total'])}", style="cyan"))
    return table


def _metadata(summary):
    text = Text("Classes: ", style="grey70")
    names = summary.get("class_names")
    names = " / ".join(map(str, names)) if isinstance(names, (list, tuple)) else _one_line(names)
    text.append(names or CLASSES.get(summary.get("task"), "not reported"), style="white")
    text.append("   |   GPU: ", style="grey70")
    text.append(_one_line(summary.get("gpu_label")) or "not reported", style="white" if summary.get("gpu_names") else "grey70")
    text.no_wrap, text.overflow = True, "ellipsis"
    return text


def _heading(summary):
    status = summary.get("status", "UNKNOWN")
    color = COLORS.get(status, "grey70")
    title = Text(JOB_NAMES.get(summary.get("job"), _one_line(summary.get("job")) or "Notebook"), style="bold white")
    title.append("  " + _one_line(summary.get("account")), style="grey70")
    url = _one_line(summary.get("url"))
    if url.startswith("https://www.kaggle.com/code/"):
        title.append(" [open]", style="cyan")
        title.stylize("link " + url)
    grid = Table.grid(expand=True, padding=(0, 1))
    grid.add_column(ratio=1, no_wrap=True, overflow="ellipsis")
    grid.add_column(no_wrap=True)
    grid.add_column(no_wrap=True)
    grid.add_row(title, Text(BADGES.get(status, status.replace("_", " ")), style=f"bold {color}"),
                 Text("since submit " + format_duration(summary.get("elapsed_seconds")), style="grey70"))
    return grid


def _card(summary, body_budget, show_logs, lines, extended=False, now=None):
    if extended:
        return _extended_card(summary, body_budget, show_logs, lines, now)
    fitting = summary.get("stage") == "fitting" and summary.get("status") == "RUNNING"
    # The shared footer explains missing solver percentages. In compact mode,
    # use the fourth row for class/hardware evidence rather than repeating it.
    body = [_heading(summary), _phase(summary), _counts(summary),
            _metadata(summary) if fitting else _detail(summary)]
    if body_budget > len(body):
        progress = _extraction_bar(summary)
        if progress is not None:
            body.append(progress)
    if body_budget > len(body):
        body.append(_detail(summary) if fitting else _metadata(summary))
    if body_budget > len(body):
        # A link remains usable even where terminal hyperlinks are unsupported.
        link = Text("Open notebook", style="bold cyan")
        url = _one_line(summary.get("url"))
        if url.startswith("https://www.kaggle.com/code/"):
            link.stylize("link " + url)
        link.append("  " + url, style="grey70")
        link.no_wrap, link.overflow = True, "ellipsis"
        body.append(link)
    available = max(0, body_budget - len(body))
    if available:
        count = min(lines if show_logs else 1, available)
        messages = summary.get("recent_logs", [])
        if not show_logs:
            messages = [message for message in messages if "Fitting linear diagnostic probes:" not in message
                        and not re.search(r"\b(?:train_clean|test_clean|test_noisy):\s*\d+/\d+", message)]
        for message in messages[-count:]:
            body.append(Text("Log  " + _one_line(message), style="grey70", no_wrap=True, overflow="ellipsis"))
    return Panel(Group(*body), border_style=COLORS.get(summary.get("status"), "grey50"),
                 box=box.ROUNDED, safe_box=True, padding=(0, 1))


def _extended_card(summary, body_budget, show_logs, lines, now):
    attention = summary.get("status") in ("ERROR", "READ_ERROR", "CANCEL_ACKNOWLEDGED", "UNKNOWN")
    if body_budget >= 5:
        body = [_heading(summary), _phase(summary),
                _detail(summary) if attention else _counts(summary),
                _artifacts_line(summary, now), _gpu_usage(summary, now)]
    else:
        # The user can expand the terminal or use --details for image counts.
        body = [_heading(summary), _phase(summary), _artifacts_line(summary, now), _gpu_usage(summary, now)]
        if body_budget < 4:
            combined = Text.assemble(_artifacts_line(summary, now), "  |  ", _gpu_usage(summary, now))
            combined.no_wrap, combined.overflow = True, "ellipsis"
            body = [_heading(summary), _phase(summary), combined]
    extras = []
    if attention and body_budget < 5:
        extras.append(_detail(summary))
    if not attention and body_budget < 5:
        extras.append(_counts(summary))
    if summary.get("stage") == "complete":
        extras.insert(0, _detail(summary))
    if show_logs:
        # A details request prioritizes local evidence over a second image bar.
        extras.extend((_backup_location(summary), _weights_note(summary), _live_log_backup(summary)))
        extras.extend(_artifact_files(summary))
        extras.append(_artifact_groups(summary))
        extras.append(_telemetry_detail(summary))
        extras.append(_metadata(summary))
    else:
        extras.extend((_artifact_groups(summary), _weights_note(summary), _metadata(summary)))
    progress = _extraction_bar(summary)
    if progress is not None:
        extras.append(progress)
    for item in extras:
        if len(body) >= body_budget:
            break
        body.append(item)
    if len(body) < body_budget:
        link = Text("Open notebook  ", style="bold cyan")
        url = _one_line(summary.get("url"))
        if url.startswith("https://www.kaggle.com/code/"):
            link.stylize("link " + url)
        link.append(url, style="grey70")
        link.no_wrap, link.overflow = True, "ellipsis"
        body.append(link)
    available = max(0, body_budget - len(body))
    if available:
        for message in (summary.get("recent_logs") or [])[-min(lines, available):]:
            body.append(Text("Log  " + _one_line(message), style="grey70", no_wrap=True, overflow="ellipsis"))
    return Panel(Group(*body), border_style=COLORS.get(summary.get("status"), "grey50"),
                 box=box.ROUNDED, safe_box=True, padding=(0, 1))


def _overview(summaries):
    table = Table(box=box.SIMPLE_HEAD, expand=True, padding=(0, 1), show_edge=False)
    table.add_column("Notebook", ratio=2, overflow="ellipsis", no_wrap=True)
    table.add_column("State", no_wrap=True)
    table.add_column("Current work", ratio=2, overflow="ellipsis", no_wrap=True)
    table.add_column("Since submitted", justify="right", no_wrap=True)
    for summary in summaries:
        status = summary.get("status", "UNKNOWN")
        table.add_row(Text(JOB_NAMES.get(summary.get("job"), _one_line(summary.get("job")))),
                      Text(summary.get("status_label", status), style=COLORS.get(status, "grey70")),
                      Text(_one_line(summary.get("stage_label"))),
                      Text(format_duration(summary.get("elapsed_seconds")), style="grey70"))
    return table


def _account_rows(accounts, summaries):
    """Use roster metadata only; no account-wide activity is inferred here."""
    rows, seen = [], set()
    for item in accounts or []:
        if not isinstance(item, dict):
            continue
        name = _one_line(item.get("account"))
        if not name or name in seen:
            continue
        seen.add(name)
        matched = [summary for summary in summaries if _one_line(summary.get("account")) == name]
        assigned = item.get("assigned_jobs") or []
        assigned = assigned if isinstance(assigned, (list, tuple)) else []
        states = {summary.get("status") for summary in matched}
        if "READ_ERROR" in states:
            label, color = "Read unavailable", "yellow"
        elif "ERROR" in states:
            label, color = "Vision job failed", "bright_red"
        elif "UNKNOWN" in states:
            label, color = "Vision status unknown", "yellow"
        elif "RUNNING" in states:
            label, color = "Running", "cyan"
        elif "QUEUED" in states:
            label, color = "Queued", "yellow"
        elif states == {"COMPLETE"}:
            label, color = "Finished; validation pending", "green"
        else:
            label = _one_line(item.get("status_label"))
            label = label or ("Vision status unknown" if assigned or matched else "Idle in this run")
            color = "yellow" if re.search(r"(?i)unknown|unavailable|error|failed", label) else "grey70"
        # The roster is scoped to this Vision run, including unassigned backup accounts.
        idle = not matched and not assigned
        if idle and label in ("Idle", "idle", "No Vision job assigned"):
            label = "Idle in this run"
        jobs = [JOB_NAMES.get(summary.get("job"), _one_line(summary.get("job"))) for summary in matched]
        if not jobs:
            jobs = [_one_line(value.get("job") if isinstance(value, dict) else value) for value in assigned]
        diagnostic = item.get("external_diagnostic") or {}
        diagnostic = diagnostic if isinstance(diagnostic, dict) else {}
        diagnostic_status = diagnostic.get("status")
        vision_label = label
        diagnostic_label, diagnostic_color = None, "grey70"
        if diagnostic:
            labels = {"RUNNING": "Benchmark running", "QUEUED": "Benchmark queued",
                      "COMPLETE": "Benchmark finished", "ERROR": "Benchmark failed",
                      "READ_ERROR": "Benchmark status unavailable", "PREPARING": "Benchmark preparing"}
            diagnostic_label = _one_line(diagnostic.get("status_label")) or labels.get(diagnostic_status, "Benchmark status unknown")
            diagnostic_color = {"RUNNING": "cyan", "QUEUED": "yellow", "COMPLETE": "green",
                     "ERROR": "bright_red", "READ_ERROR": "yellow", "PREPARING": "cyan"}.get(diagnostic_status, "yellow")
            label = vision_label + "; " + diagnostic_label if matched else diagnostic_label
            color = diagnostic_color if not matched or diagnostic_status in ("ERROR", "READ_ERROR") else color
            idle = False
        rows.append(dict(account=name, profile=_one_line(item.get("profile")) or "default",
                         role=_one_line(item.get("role")), label=label, color=color,
                         jobs=[value for value in jobs if value], idle=idle, has_card=bool(matched),
                         diagnostic=diagnostic, diagnostic_status=diagnostic_status,
                         diagnostic_label=diagnostic_label, diagnostic_color=diagnostic_color,
                         vision_label=vision_label))
    return rows


def _benchmark_gpu_text(row, now):
    diagnostic = row["diagnostic"]
    if not diagnostic:
        return Text("-", style="grey70")
    url = _one_line(diagnostic.get("url"))
    if not url.lower().startswith("https://www.kaggle.com/code/" + row["account"].lower() + "/vision-fit-benchmark-"):
        return Text("Unavailable", style="grey70")
    summary = dict(url=url, version=diagnostic.get("version_number"), telemetry=diagnostic.get("telemetry"))
    state, data, _age = _telemetry(summary, now)
    if state != "live" or diagnostic.get("status") != "RUNNING":
        return Text("Stale" if state == "stale" else "Unavailable", style="yellow" if state == "stale" else "grey70")
    values = []
    for index, gpu in enumerate(data.get("gpus") or []):
        if not isinstance(gpu, dict):
            continue
        usage = gpu.get("utilization_percent")
        valid = isinstance(usage, (int, float)) and not isinstance(usage, bool) and math.isfinite(usage) and 0 <= usage <= 100
        values.append(f"{gpu.get('index', index)}: {usage:g}%" if valid else f"{gpu.get('index', index)}: ?")
    return Text(" / ".join(values) or "Unavailable", style="cyan", no_wrap=True, overflow="ellipsis")


def _accounts_table(rows, now):
    table = Table(box=box.SIMPLE_HEAD, expand=True, padding=(0, 1), show_edge=False)
    table.add_column("Kaggle account", ratio=2, no_wrap=True, overflow="ellipsis")
    table.add_column("Profile", no_wrap=True, overflow="ellipsis")
    table.add_column("Vision assignment in this run", ratio=3, no_wrap=True, overflow="ellipsis")
    table.add_column("State in this run", ratio=2, no_wrap=True, overflow="ellipsis")
    table.add_column("Benchmark GPU", no_wrap=True, overflow="ellipsis")
    for row in rows:
        assignment = " / ".join(row["jobs"]) or "No Vision job assigned"
        if row["diagnostic"]:
            assignment += "; separate benchmark"
        if row["role"] and not row["jobs"]:
            assignment += " (" + row["role"] + ")"
        table.add_row(Text(row["account"], style="white"), Text(row["profile"], style="grey70"),
                      Text(assignment, style="grey70"), Text(row["label"], style=row["color"]),
                      _benchmark_gpu_text(row, now))
    return table


def _account_strip(rows):
    """Keep every configured name near the top, even if the footer is cropped."""
    text = Text("Accounts  ", style="grey70")
    extra = [row for row in rows if not row["has_card"]]
    ordered = extra + [row for row in rows if row["has_card"]]
    inline_diagnostics = any(row["diagnostic"] and row["has_card"] for row in rows)
    for index, row in enumerate(ordered):
        if index:
            text.append(" | ", style="grey50")
        text.append(row["account"], style="bold bright_cyan" if not row["has_card"] else "white")
        if inline_diagnostics and row["diagnostic"]:
            short = {"RUNNING": "run", "QUEUED": "wait", "COMPLETE": "done", "ERROR": "fail",
                     "READ_ERROR": "read?", "PREPARING": "prep"}.get(row["diagnostic_status"], "?")
            text.append(" bench " + short, style=row["diagnostic_color"])
    # Names come first so a long status cannot hide another account.
    if len(extra) == 1 and not inline_diagnostics:
        row = extra[0]
        short = {"RUNNING": "benchmark running", "QUEUED": "benchmark queued",
                 "COMPLETE": "benchmark finished", "ERROR": "benchmark failed",
                 "READ_ERROR": "benchmark unread", "PREPARING": "benchmark prep"}
        label = short.get(row["diagnostic_status"])
        if not label:
            if row["diagnostic"]:
                label = "benchmark unknown"
            elif row["label"] in ("Idle in this run", "No Vision job assigned"):
                label = row["role"] or "no Vision job"
            else:
                label = row["label"]
        text.append("  [" + label + "]", style=row["color"])
    text.no_wrap, text.overflow = True, "ellipsis"
    return text


def build_dashboard(run_id, summaries, *, now=None, interval=30, next_poll_in=None,
                    polling=False, updated_at=None, width=110, height=40,
                    show_logs=False, lines=2, timezone_name="Asia/Tehran", accounts=None):
    """Build a height-aware display; progress bars describe extraction only.

    ``summaries`` are the dictionaries from vision_monitor_signals.summarize_job.
    ``updated_at`` is the last snapshot fetch, not a solver activity timestamp.
    ``accounts`` optionally lists configured account/profile metadata for this
    run; unassigned accounts are not asserted to be globally idle on Kaggle.
    The caller owns Live refresh, polling, input handling, and terminal fallback.
    """
    summaries = list(summaries)
    roster = _account_rows(accounts, summaries)
    now = _datetime(now) or datetime.now(timezone.utc)
    local, zone_label = _local(now, timezone_name)
    width, height = max(40, int(width or 110)), max(15, int(height or 40))
    header = Table.grid(expand=True)
    header.add_column(ratio=1)
    header.add_column(justify="right", no_wrap=True)
    stages = {item.get("execution_stage") for item in summaries}
    title = "VISION  /  GPU feature extraction" if stages == {"extract"} else "VISION  /  CPU readouts" if stages == {"evaluate"} else "VISION  /  live evaluations"
    header.add_row(Text(title, style="bold bright_cyan", no_wrap=True, overflow="ellipsis"),
                   Text(local.strftime("%d %b %H:%M:%S") + " " + zone_label, style="grey70"))
    counts = Text()
    for index, (state, label, color) in enumerate((("RUNNING", "running", "cyan"), ("QUEUED", "queued", "yellow"),
                                                 ("ERROR", "failed", "bright_red"), ("COMPLETE", "finished", "green"))):
        if index:
            counts.append("   ", style="grey50")
        counts.append(f"{sum(item.get('status') == state for item in summaries)} {label}", style=color)
    unavailable = sum(item.get("status") in ("READ_ERROR", "UNKNOWN") for item in summaries)
    if unavailable:
        counts.append(f"   {unavailable} read issue", style="yellow")
    counts.no_wrap, counts.overflow = True, "ellipsis"
    metadata = Table.grid(expand=True)
    metadata.add_column(ratio=1, no_wrap=True, overflow="ellipsis")
    metadata.add_column(justify="right", no_wrap=True)
    metadata.add_row(Text("Run " + _one_line(run_id), style="grey70"), counts)
    policy = Text("Frozen SNN  |  clean-TRAIN probes  |  clean + 5 noise tests",
                  style="grey70", no_wrap=True, overflow="ellipsis")
    extended = any("artifacts" in item or "telemetry" in item for item in summaries)
    compact_extended = extended and height < 32
    compact_roster = bool(roster) and height < 32
    show_roster = bool(roster) and width >= 105 and height >= 48
    show_overview = not show_roster and width >= 105 and height >= (48 if extended else 36) and bool(summaries)
    overview_height = len(roster) + 3 if show_roster else len(summaries) + 3 if show_overview else 0
    # Panels need two border rows each; reserve three header and two footer rows.
    reserved = 4 if compact_extended or compact_roster else 5
    if roster and not compact_roster:
        reserved += 1
    body_budget = max(3 if extended else 4, (height - reserved - overview_height - 2 * max(1, len(summaries))) // max(1, len(summaries)))
    content = [header]
    if roster:
        content.append(_account_strip(roster))
    content.append(metadata)
    if not compact_extended and not compact_roster:
        content.append(policy)
    if show_roster:
        content.append(_accounts_table(roster, now))
    elif show_overview:
        content.append(_overview(summaries))
    if summaries:
        content.extend(_card(item, body_budget, show_logs, max(1, int(lines)), extended=extended, now=now) for item in summaries)
    else:
        content.append(Panel(Text("Connecting to the submitted Kaggle notebooks...", style="cyan"),
                             box=box.ROUNDED, safe_box=True))
    refresh = "Checking Kaggle..." if polling else (f"Next refresh in {max(0, math.ceil(next_poll_in))}s" if next_poll_in is not None else "Snapshot view")
    fetched = _datetime(updated_at)
    if fetched:
        fetched_local, _ = _local(fetched, timezone_name)
        refresh = "Last fetch " + fetched_local.strftime("%H:%M:%S") + "  |  " + refresh
    else:
        refresh = "Waiting for first refresh  |  " + refresh
    if compact_roster:
        compact_refresh = "Checking Kaggle" if polling else (
            f"next {max(0, math.ceil(next_poll_in))}s" if next_poll_in is not None else "snapshot")
        if fetched:
            fetched_local, _ = _local(fetched, timezone_name)
            compact_refresh = "Last fetch " + fetched_local.strftime("%H:%M:%S") + " | " + compact_refresh
        else:
            compact_refresh = "First fetch pending | " + compact_refresh
        content.append(Text(compact_refresh + " | Fit %/ETA unknown | Ctrl+C closes viewer",
                            style="grey70", no_wrap=True, overflow="ellipsis"))
    else:
        content.append(Text(refresh, style="grey70", no_wrap=True, overflow="ellipsis"))
        content.append(Text("Fit % / ETA not logged.  Ctrl+C closes viewer; Kaggle jobs continue.",
                            style="grey70", no_wrap=True, overflow="ellipsis"))
    return Group(*content)
