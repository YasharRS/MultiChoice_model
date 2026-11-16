"""Read-only CLI view of the exact Kaggle versions in a deployment manifest.

Stopping this viewer does not stop Kaggle jobs. No state, credentials, or log files
are written; the launcher can continue updating its deployment file concurrently.
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import re
import sys
import time
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

if __package__:
    from .kaggle_parallel_vision import account_client, error_info, registered_profiles, safe_message, status_request
else:
    from kaggle_parallel_vision import account_client, error_info, registered_profiles, safe_message, status_request


ANSI = re.compile(r"\x1b\][^\x07]*(?:\x07|\x1b\\)|\x1b\[[0-?]*[ -/]*[@-~]")
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
STATUS = {"QUEUED": "Queued", "RUNNING": "Running", "COMPLETE": "Completed",
          "ERROR": "Failed", "CANCEL_REQUESTED": "Cancelling",
          "CANCEL_ACKNOWLEDGED": "Cancelled", "NOT_SUBMITTED": "Not submitted",
          "BLOCKED_EMPTY_POPULATION": "Preflight stop"}
ROOT = Path(__file__).resolve().parents[1]


def latest_submitted(root=ROOT):
    """Find the newest prepared batch that actually has submitted versions."""
    candidates = []
    locations = [(path, "kaggle_parallel_vision", None) for path in
                 (Path(root) / "dist/kaggle_parallel_vision").glob("*/jobs_manifest.json")]
    locations += [(path, "kaggle_reference_control", None) for path in
                  (Path(root) / "dist/kaggle_reference_control").glob("*/jobs_manifest.json")]
    locations += [(path, "kaggle_fast_vision", stage) for stage in ("extract", "evaluate") for path in
                  (Path(root) / "dist/kaggle_fast_vision").glob(f"*/{stage}/jobs_manifest.json")]
    for jobs_path, family, stage in locations:
        try:
            manifest = json.loads(jobs_path.read_text(encoding="utf-8-sig"))
            if not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", manifest["run_id"]):
                continue
            state_root = Path(root).parent / "work" / family / manifest["run_id"]
            if stage is not None:
                if manifest.get("stage") != stage or jobs_path.parent.parent.name != manifest["run_id"]:
                    continue
                state_root /= stage
            state_path = state_root / "deployment.json"
            state = json.loads(state_path.read_text(encoding="utf-8-sig"))
            if state.get("run_id") != manifest["run_id"] or (stage and state.get("stage", stage) != stage):
                continue
            submitted = [item for item in state.get("jobs", {}).values() if isinstance(item, dict)
                         and isinstance(item.get("version_number"), int)
                         and not isinstance(item.get("version_number"), bool) and item["version_number"] > 0]
            if not submitted:
                continue
            times = []
            for item in submitted:
                try:
                    stamp = datetime.fromisoformat(str(item.get("submitted_at", "")).replace("Z", "+00:00"))
                    if stamp.tzinfo is not None:
                        times.append(stamp.timestamp())
                except (ValueError, OverflowError):
                    pass
            candidates.append((max(times) if times else None, jobs_path.stat().st_mtime_ns, jobs_path, state_path))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    if not candidates:
        raise ValueError("No submitted Vision run found; provide --jobs and --state")
    # A refreshed old manifest must not beat a newly submitted staged run.
    dated = [item for item in candidates if item[0] is not None]
    _, _, jobs_path, state_path = max(dated or candidates, key=lambda item: (item[0] or 0, item[1], str(item[2])))
    return jobs_path, state_path


WANG_CIRCUIT_FIELDS = frozenset({
    'w_plus', 'w_minus', 'inhibition_scale', 'tau_nmda_ms', 'background_scale', 'selective_recurrence_scale',
    'excitatory_tau_ms', 'nmda_conductance_scale', 'inhibitory_tau_ms', 'ampa_decay_ms', 'gaba_decay_ms',
    'sensory_event_scale', 'effective_w_plus', 'effective_w_minus',
})


def hosted_wang_cost(value):
    """Recognize only the bounded numeric record emitted by the hosted fitter."""
    if isinstance(value, str):
        if not value.startswith('{') or len(value) > 2048:
            return None
        try:
            value = json.loads(value)
        except ValueError:
            return None
    if not isinstance(value, dict) or value.keys() != {'task', 'parameters', 'repeat_ids', 'J', 'status'}:
        return None
    parameters, repeats, cost = value['parameters'], value['repeat_ids'], value['J']
    if (value['task'] not in ('3class', '4class')
            or value['status'] not in ('scored', 'native_control_ineligible', 'invalid_additive_DT_or_missing_endpoint')
            or not isinstance(repeats, list) or any(type(n) is not int for n in repeats)
            or repeats not in ([0], list(range(3)), list(range(10)))
            or not isinstance(parameters, dict) or not parameters or parameters.keys() - WANG_CIRCUIT_FIELDS
            or not all(type(number) in (int, float) and abs(number) <= sys.float_info.max
                       for number in parameters.values())
            or (cost is not None and (type(cost) not in (int, float) or not 0 <= cost <= sys.float_info.max))
            or (value['status'] == 'scored') != (cost is not None)):
        return None
    return value


def _event_lines(event):
    if isinstance(event, list):
        for item in event:
            yield from _event_lines(item)
        return
    stream = "stdout"
    if isinstance(event, dict):
        stream = event.get("stream_name") or event.get("name") or "stdout"
        text = event.get("data", event.get("text", event.get("message", "")))
        if hosted_wang_cost(event) is not None:
            text = json.dumps(event)
        if isinstance(text, list):
            text = "".join(str(s) for s in text)
    else:
        text = str(event)
    if not isinstance(text, str):
        text = json.dumps(text, ensure_ascii=False)
    text = CONTROL.sub("", ANSI.sub("", text)).replace("\r", "\n")
    for line in text.splitlines():
        line = line.strip()
        if line:
            prefix = "[stderr] " if stream == "stderr" else ""
            if (cost := hosted_wang_cost(line)) is not None:
                yield prefix + json.dumps(cost, separators=(',', ':'), allow_nan=False)
                continue
            structured = line.startswith(("VISION_GPU ", "VISION_TRAIN ", "VISION_CACHE ", "RESEARCH_AUDIT ", "WANG_GPU ", "WANG_PROGRESS ", "WANG_STAGE ", "WANG_FINISHED "))
            # Paired learning reports include both arms' class/noise counters
            # and prior TRAIN diagnostics. Cutting those at2KiB breaks JSON and
            # hides all later progress. Keep a bounded,redacted32KiB record.
            limit=32768 if line.startswith('VISION_TRAIN ') else 2048 if structured else 260
            yield prefix + safe_message(line, max_length=limit)


def parse_sse_line(line):
    """Return display lines and whether an END_OF_LOG sentinel was received."""
    if isinstance(line, bytes):
        line = line.decode("utf-8", errors="replace")
    if not line.startswith("data:"):
        return [], False
    payload = line[5:].lstrip()
    if payload.strip() == "END_OF_LOG":
        return [], True
    try:
        payload = json.loads(payload)
    except (ValueError, TypeError):
        pass
    return list(_event_lines(payload)), False


def parse_persisted_log(text):
    """Completed sessions return the same events as a JSON array or plain text."""
    try:
        payload = json.loads(text)
    except (ValueError, TypeError):
        payload = text
    return list(_event_lines(payload))


def _safe_events(payload):
    """Keep useful event ordering and timestamps, never raw credential-bearing text."""
    if isinstance(payload, list):
        return [event for item in payload for event in _safe_events(item)]
    if (cost := hosted_wang_cost(payload)) is not None:
        source = {"data": json.dumps(cost)}
    else:
        source = payload if isinstance(payload, dict) else {"data": str(payload)}
    stream = source.get("stream_name") or source.get("name") or "stdout"
    text_source = dict(source, stream_name="stdout", name="stdout")
    event = {"stream_name": stream, "data": "\n".join(_event_lines(text_source))}
    for key in ("time", "timestamp", "created_at"):
        value = source.get(key)
        if isinstance(value, (int, float)) or (isinstance(value, str) and
                re.fullmatch(r"\d{4}-\d\d-\d\d[T ][0-9:.+Z-]+", value)):
            event[key] = value
    return [event] if event["data"] else []


def read_log_response(response, lines=6, seconds=3.0, details=None):
    tail = deque(maxlen=lines)
    history, events = deque(maxlen=2000), deque(maxlen=2000)
    deadline = time.monotonic() + seconds
    def remember(payload):
        captured = _safe_events(payload)
        events.extend(captured)
        values = [line for event in captured for line in _event_lines(event)]
        history.extend(values)
        tail.extend(values)
    try:
        content_type = response.headers.get("Content-Type", "").lower()
        if "text/event-stream" in content_type:
            for raw in response.iter_lines(chunk_size=64, decode_unicode=True):
                raw = raw or ""
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8", errors="replace")
                values, ended = parse_sse_line(raw)
                if values:
                    payload = raw[5:].lstrip()
                    try:
                        payload = json.loads(payload)
                    except (ValueError, TypeError):
                        pass
                    remember(payload)
                if ended or time.monotonic() >= deadline:
                    break
        else:
            chunks, size = [], 0
            for chunk in response.iter_content(chunk_size=4096):
                if chunk:
                    chunks.append(chunk)
                    size += len(chunk)
                if time.monotonic() >= deadline or size >= 2 * 1024**2:
                    break
            text = b"".join(chunks).decode("utf-8-sig", errors="replace")
            try:
                payload = json.loads(text)
            except (ValueError, TypeError):
                payload = text
            remember(payload)
    except Exception as exc:
        # A quiet live stream normally hits its short read timeout. Keep any
        # lines already received instead of discarding useful progress.
        if not tail:
            return [], error_info(exc)
    finally:
        if details is not None:
            details.update(all_lines=list(history), events=list(events))
        response.close()
    return list(tail), None


def poll_one(job, previous, lines=6):
    ref = job["kernel_slug"]
    if ref.split("/", 1)[0].lower() != job["account"].lower():
        raise ValueError("Assigned account and kernel owner disagree")
    version = previous.get("version_number")
    result = {"job": job["job"], "account": job["account"], "version": version,
              "url": "https://www.kaggle.com/code/" + ref, "lines": [],
              "job_spec": job, "deployment": previous}
    if not version:
        return {**result, "status": "NOT_SUBMITTED"}
    if previous.get("ref", ref) != ref:
        raise ValueError("Deployment kernel ref differs from the prepared job")
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelSessionLogsStreamRequest
    try:
        with account_client(job, timeout=(2, 2)) as client:
            result.update(status_request(client, job, int(version)))
            request = ApiGetKernelSessionLogsStreamRequest()
            request.user_name, request.kernel_slug = ref.split("/", 1)
            request.version_label = f"v{int(version)}"
            request.wait_for_logs_url_seconds = 1
            try:
                response = client.kernels.kernels_api_client.get_kernel_session_logs_stream(request)
                details = {}
                result["lines"], result["log_error"] = read_log_response(response, lines=lines, details=details)
                result.update(details)
            except Exception as exc:
                result["log_error"] = error_info(exc)
    except Exception as exc:
        result.update(status="READ_ERROR", error=error_info(exc))
    return result


def snapshot(jobs_path, state_path, lines=6):
    manifest = json.loads(Path(jobs_path).read_text(encoding="utf-8-sig"))
    state = json.loads(Path(state_path).read_text(encoding="utf-8-sig")) if Path(state_path).exists() else {}
    if manifest.get("schema") != "parallel_vision_jobs_v1":
        raise ValueError("Unsupported prepared job manifest")
    if state and state.get("run_id") != manifest["run_id"]:
        raise ValueError("Deployment file belongs to another run")
    jobs = manifest["jobs"]
    control = (manifest.get("stage") == "reference_control" and len(jobs) == 1
        and jobs[0].get("account") == "yasharrs" and jobs[0].get("tasks") in (["3class"], ["4class"])
        and jobs[0].get("profiles") == ["v31_reference"])
    if not control and (len(jobs) != 3 or len({j["job"] for j in jobs}) != 3):
        raise ValueError("Expected the three assigned jobs")
    if __package__:
        from .vision_benchmark_monitor import read_benchmark_job, summarize_diagnostic
    else:
        from vision_benchmark_monitor import read_benchmark_job, summarize_diagnostic
    diagnostics, diagnostic_specs = [], []
    for subdirectory, account in (("fit_benchmark", "thisisyrs"), ("fit_benchmark_gpu", "yshahir"),
                                   ("fit_benchmark_verified", "thisisyrs")):
        try:
            diagnostic_spec = read_benchmark_job(state_path, manifest["run_id"], subdirectory=subdirectory)
            if diagnostic_spec is not None:
                diagnostic_specs.append(diagnostic_spec)
        except (OSError, ValueError, KeyError, TypeError):
            diagnostics.append(dict(job="fit-benchmark", account=account, status="READ_ERROR",
                               status_label="Benchmark status unavailable", last_message="Diagnostic state could not be validated"))
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(poll_one, job, state.get("jobs", {}).get(job["job"], {}), lines) for job in jobs]
        diagnostic_futures = [(spec, pool.submit(poll_one, *spec, max(lines, 20))) for spec in diagnostic_specs]
        results = [future.result() for future in futures]
        for spec, future in diagnostic_futures:
            diagnostic = summarize_diagnostic(*spec, future.result(), now=datetime.now(timezone.utc))
            diagnostic["account"] = spec[0]["account"]
            diagnostics.append(diagnostic)
    roster = account_roster(results, diagnostic=diagnostics)
    for row in results:
        row["state_path"] = str(Path(state_path).resolve())
        row["account_roster"] = roster
        if diagnostics:
            row["external_diagnostics"] = diagnostics
    return manifest["run_id"], results


def _account_name(value):
    """Only account/profile identifiers may enter the display, never tokens."""
    if (isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value)
            and not value.upper().startswith("KGAT_")):
        return value
    return None


def account_roster(results, profiles=None, diagnostic=None):
    """Read profile metadata only; unassigned accounts are idle in this run.

    This neither reads credentials nor checks unrelated remote notebooks. The
    personal profile's actual username comes from its assigned manifest entry.
    """
    if profiles is None:
        try:
            profiles = registered_profiles()
        except (OSError, ValueError, KeyError, TypeError):
            profiles = {}
    if diagnostic is None:
        diagnostic = next((row["external_diagnostics"] for row in results
                           if isinstance(row.get("external_diagnostics"), list)), [])
    diagnostics = diagnostic if isinstance(diagnostic, list) else [diagnostic] if isinstance(diagnostic, dict) else []
    assignments = {}
    for row in results:
        spec, saved = row.get("job_spec", {}), row.get("deployment", {})
        name = _account_name(spec.get("profile") or saved.get("profile") or row.get("account"))
        if name:
            assignments.setdefault(name, []).append(row)
    names = list(assignments)
    names.extend(name for name in profiles if _account_name(name) and name not in assignments)
    roster = []
    for name in names:
        metadata = profiles.get(name, {})
        metadata = metadata if isinstance(metadata, dict) else {}
        rows = assignments.get(name, [])
        account = (_account_name(rows[0].get("account")) if rows else
                   _account_name(metadata.get("username")) or _account_name(metadata.get("account"))) or name
        states = {row.get("status", "UNKNOWN") for row in rows}
        status = next((state for state in ("READ_ERROR", "UNKNOWN", "ERROR", "RUNNING", "QUEUED",
                       "CANCEL_REQUESTED", "COMPLETE", "CANCEL_ACKNOWLEDGED", "BLOCKED_EMPTY_POPULATION", "NOT_SUBMITTED")
                       if state in states), "UNKNOWN" if rows else "IDLE")
        label = "Idle in this run" if not rows else "Read unavailable" if status == "READ_ERROR" else STATUS.get(status, "Unknown")
        entry = dict(account=account, profile=name,
                           role="backup" if metadata.get("role") == "backup" else "evaluation" if rows else "registered",
                           status=status, status_label=label,
                           assigned_jobs=[row["job"] for row in rows if _account_name(row.get("job"))])
        for item in diagnostics:
            if item.get("account") == account:
                entry["external_diagnostic"] = item
        roster.append(entry)
    return roster


def display(run_id, results):
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"\n[{stamp}] Vision {run_id} - read-only live view", flush=True)
    roster = results[0].get("account_roster", []) if results else []
    if roster:
        print("\nRegistered accounts (current Vision run):")
        for entry in roster:
            alias = f" (profile: {entry['profile']})" if entry["profile"] != entry["account"] else ""
            assignment = ", ".join(entry["assigned_jobs"]) or "No Vision job assigned"
            label = entry["status_label"]
            if entry.get("external_diagnostic"):
                diagnostic_label = entry["external_diagnostic"]["status_label"]
                label = label + "; " + diagnostic_label if entry["assigned_jobs"] else diagnostic_label
                assignment = assignment + "; Independent fitting benchmark" if entry["assigned_jobs"] else "Independent fitting benchmark"
            role = " | Backup" if entry["role"] == "backup" else ""
            print(f"  {entry['account']}{alias} | {label}{role} | {assignment}")
            if entry.get("external_diagnostic", {}).get("last_message"):
                print("    " + safe_message(entry["external_diagnostic"]["last_message"]))
    for item in results:
        status = STATUS.get(item["status"], item["status"].replace("_", " ").title())
        version = f"v{item['version']}" if item.get("version") else "no version"
        print(f"\n{item['job']} | {item['account']} | {version} | {status}")
        print("  " + item["url"])
        if item.get("failure_message"):
            print("  Failure: " + safe_message(item["failure_message"]))
        if item.get("error"):
            print("  Read unavailable: " + item["error"]["message"])
        if item["lines"]:
            for line in item["lines"]:
                print("  " + line)
        else:
            print("  No recent log lines available.")
    print(flush=True)


class SnapshotMemory:
    """Viewer-local log history; replayed log prefixes never erase later stages."""
    def __init__(self):
        self.run_id = None
        self.jobs = {}

    def update(self, run_id, results, now):
        if self.run_id != run_id:
            self.jobs.clear()
            self.run_id = run_id
        merged = []
        for current in results:
            key = (current.get("url") or current.get("job"), current.get("version"))
            prior = self.jobs.get(key, {})
            row = {**prior, **current}
            if current.get("status") == "READ_ERROR":
                row["previous_status"] = prior.get("status") if prior.get("status") != "READ_ERROR" else prior.get("previous_status")
                row["previous_status"] = row.get("previous_status") or current.get("deployment", {}).get("status")
            old_events = prior.get("events", [])
            new_events = current.get("events", [])
            events, seen = [], set()
            new_event = False
            for event in old_events:
                signature = json.dumps(event, sort_keys=True, default=str)
                if signature not in seen:
                    seen.add(signature)
                    events.append(event)
            prior_time = max((e["time"] for e in old_events if isinstance(e.get("time"), (int, float))), default=-1)
            for event in new_events:
                signature = json.dumps(event, sort_keys=True, default=str)
                if signature not in seen:
                    seen.add(signature)
                    events.append(event)
                    if not isinstance(event.get("time"), (int, float)) or event["time"] > prior_time:
                        new_event = True
            if events and all(isinstance(event.get("time"), (int, float)) for event in events):
                events.sort(key=lambda event: event["time"])
            row["events"] = events[-2000:]
            if events:
                row["all_lines"] = [line for event in row["events"] for line in _event_lines(event)]
            else:
                history = list(prior.get("all_lines", prior.get("lines", [])))
                for line in current.get("all_lines", current.get("lines", [])):
                    if line not in history:
                        history.append(line)
                        new_event = True
                row["all_lines"] = history[-2000:]
            if new_event:
                row["last_new_log_observed_at"] = now.isoformat()
            self.jobs[key] = row
            merged.append(row)
        return merged


def monitor_timezone(name):
    try:
        return ZoneInfo(name)
    except ZoneInfoNotFoundError:
        # The user's Windows installation may not include the IANA tzdata package.
        if name == "Asia/Tehran":
            return timezone(timedelta(hours=3, minutes=30), "Tehran")
        if name.upper() == "UTC":
            return timezone.utc
        raise ValueError(f"Timezone {name!r} is unavailable; use UTC or install tzdata")


def _load_snapshot(args):
    jobs_path, state_path = (args.jobs, args.state) if args.jobs else latest_submitted()
    return snapshot(jobs_path, state_path, args.lines)


def _summaries(results, now):
    if __package__:
        from .vision_monitor_signals import summarize_job
        from .vision_gpu_telemetry import default_telemetry_path, read_telemetry
    else:
        from vision_monitor_signals import summarize_job
        from vision_gpu_telemetry import default_telemetry_path, read_telemetry
    summaries = []
    for row in results:
        spec, saved = row.get("job_spec", {}), row.get("deployment", {})
        summary = summarize_job(spec, saved, row, now)
        state_path = Path(row["state_path"]) if row.get("state_path") else None
        summary["artifacts"] = read_artifact_inventory(spec, saved, state_path)
        if summary.get("gpu_requested") is False:
            summary["telemetry"] = dict(status="not_requested", available=False, gpus=[],
                                          reason="CPU readout job; a GPU was not requested")
        else:
            telemetry_path = default_telemetry_path(state_path, spec) if state_path else None
            summary["telemetry"] = read_telemetry(spec, saved, telemetry_path, now=now)
            logged = read_log_telemetry(spec, saved, row, now)
            if logged is not None:
                previous_time = summary["telemetry"].get("measured_at") or ""
                if not previous_time or (logged.get("measured_at") or "") >= previous_time:
                    summary["telemetry"] = logged
        summaries.append(summary)
    return summaries


def read_log_telemetry(spec, saved, row, now):
    """Only exact SDK-polled version logs may supply current GPU measurements."""
    if __package__:
        from .vision_gpu_telemetry import validate_telemetry
    else:
        from vision_gpu_telemetry import validate_telemetry
    if (row.get("job") != spec.get("job") or row.get("account") != spec.get("account")
            or row.get("version") != saved.get("version_number") or isinstance(row.get("version"), bool)
            or row.get("url") != "https://www.kaggle.com/code/" + spec.get("kernel_slug", "")):
        return None
    values = [line for event in row.get("events", []) for line in _event_lines(event)] if row.get("events") else row.get("all_lines", row.get("lines", []))
    if isinstance(values, str):
        values = values.splitlines()
    latest = None
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result: raise ValueError("Duplicate resource field")
            result[key] = value
        return result
    for line in values:
        if not isinstance(line, str) or not line.startswith("VISION_GPU "):
            continue
        try:
            payload = json.loads(line[len("VISION_GPU "):], object_pairs_hook=unique)
        except (ValueError, TypeError):
            payload = {}
        measured = validate_telemetry(payload, spec, saved, now=now)
        if not measured.get("identity_validated"):
            latest = measured
        elif latest is None or (measured.get("measured_at") or "") >= (latest.get("measured_at") or ""):
            latest = measured
    return latest


def read_artifact_inventory(spec, saved, state_path):
    """Read local backup state only; another process owns downloads and writes."""
    result = {"status": "unknown", "available_files": None, "downloaded_files": None,
              "note": "Artifact backup has not been checked yet."}
    job_id = str(spec.get("job", ""))
    if state_path is None or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", job_id):
        return result
    path = Path(state_path).parent / "artifact_inventory" / (job_id + ".json")
    if not path.exists():
        return result
    try:
        if path.stat().st_size > 32 * 1024**2:
            raise ValueError("Artifact inventory is too large")
        report = json.loads(path.read_text(encoding="utf-8-sig"))
        if (report.get("schema") != "vision_artifact_inventory_v1" or
                report.get("ref") != spec.get("kernel_slug") or
                report.get("version_number") != saved.get("version_number")):
            raise ValueError("Inventory belongs to another notebook or version")
        return report
    except (OSError, ValueError, TypeError) as exc:
        return {**result, "status": "read_error", "error": safe_message(exc)}


def _plain_loop(args, memory):
    while True:
        started = time.monotonic()
        try:
            run_id, results = _load_snapshot(args)
            results = memory.update(run_id, results, datetime.now(timezone.utc))
            for row in results:
                row["lines"] = row.get("all_lines", row.get("lines", []))[-args.lines:]
            display(run_id, results)
        except Exception as exc:
            print("Viewer read unavailable: " + safe_message(exc), flush=True)
            if args.once:
                return 1
        if args.once:
            return 0
        time.sleep(max(0, args.interval - (time.monotonic() - started)))


def _rich_view(args, memory, console, tz):
    from rich.live import Live
    from rich.text import Text
    if __package__:
        from .vision_monitor_dashboard import build_dashboard
    else:
        from vision_monitor_dashboard import build_dashboard

    results, run_id, updated_at, read_error = [], "Connecting", None, None
    def render(polling=False, next_poll_in=None):
        now = datetime.now(tz)
        view = build_dashboard(run_id, _summaries(results, now), now=now,
            interval=args.interval, next_poll_in=next_poll_in, polling=polling,
            updated_at=updated_at, width=console.width, height=console.height,
            show_logs=args.details, lines=args.lines, timezone_name=args.timezone,
            accounts=results[0].get("account_roster") if results else None)
        if read_error:
            from rich.console import Group
            from rich.panel import Panel
            return Group(view, Panel(Text("Refresh unavailable: " + read_error), border_style="yellow"))
        return view

    if args.once:
        try:
            run_id, current = _load_snapshot(args)
            updated_at = datetime.now(tz)
            results = memory.update(run_id, current, updated_at)
            console.print(render())
            return 0
        except Exception as exc:
            console.print(Text("Viewer read unavailable: " + safe_message(exc), style="yellow"))
            return 1

    pool = ThreadPoolExecutor(max_workers=1)
    future, next_due = None, time.monotonic()
    try:
        with Live(render(), console=console, screen=True, auto_refresh=False,
                  redirect_stdout=False, redirect_stderr=False, vertical_overflow="crop") as live:
            while True:
                tick = time.monotonic()
                if future is None and tick >= next_due:
                    future = pool.submit(_load_snapshot, args)
                    next_due = tick + args.interval
                if future is not None and future.done():
                    try:
                        run_id, current = future.result()
                        updated_at = datetime.now(tz)
                        results = memory.update(run_id, current, updated_at)
                        read_error = None
                    except Exception as exc:
                        read_error = safe_message(exc)
                    future = None
                live.update(render(polling=future is not None,
                                   next_poll_in=max(0, next_due - time.monotonic())), refresh=True)
                time.sleep(.25)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def _wang_tools():
    """Load Wang support only after this module's shared poller is defined."""
    if not __package__:
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        # The direct-script module is __main__; Wang imports this canonical
        # name for poll_one. Reuse it instead of executing a second copy.
        sys.modules.setdefault("tools.watch_kaggle_vision", sys.modules[__name__])
    from tools import watch_kaggle_wang
    return watch_kaggle_wang


def _vision_history(root=ROOT, limit=6):
    """Local saved history only; do not poll completed Vision workers again."""
    root = Path(root)
    paths = [(p, "kaggle_parallel_vision", None) for p in (root / "dist/kaggle_parallel_vision").glob("*/jobs_manifest.json")]
    paths += [(p, "kaggle_reference_control", None) for p in (root / "dist/kaggle_reference_control").glob("*/jobs_manifest.json")]
    paths += [(p, "kaggle_fast_vision", stage) for stage in ("extract", "evaluate")
              for p in (root / "dist/kaggle_fast_vision").glob(f"*/{stage}/jobs_manifest.json")]
    rows = []
    for jobs_path, family, stage in paths:
        try:
            manifest = json.loads(jobs_path.read_text(encoding="utf-8-sig"))
            run_id = manifest["run_id"]
            if not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", run_id):
                continue
            state_dir = root.parent / "work" / family / run_id
            if stage:
                state_dir /= stage
            state = json.loads((state_dir / "deployment.json").read_text(encoding="utf-8-sig"))
            if state.get("run_id") != run_id:
                continue
            for spec in manifest.get("jobs", []):
                saved = state.get("jobs", {}).get(spec["job"], {})
                version = saved.get("version_number")
                if not isinstance(version, int) or isinstance(version, bool) or version < 1:
                    continue
                rows.append(dict(job=spec["job"], account=spec["account"], version=version,
                    status=saved.get("status", "UNKNOWN"), submitted_at=saved.get("submitted_at", ""),
                    tasks=spec.get("tasks", []), profiles=spec.get("profiles", []), stage=stage or "control",
                    url="https://www.kaggle.com/code/" + spec["kernel_slug"]))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    rows.sort(key=lambda row: row["submitted_at"], reverse=True)
    unique, seen = [], set()
    for row in rows:
        identity = (row["job"], row["account"], row["stage"])
        if identity not in seen:
            seen.add(identity)
            unique.append(row)
    return unique[:limit]


def _load_wang_snapshot(args):
    wang = _wang_tools()
    jobs, state = (args.jobs, args.state) if args.jobs else wang.latest(root=ROOT)
    run_id, rows = wang.snapshot(jobs, state)
    return dict(run_id=run_id, rows=rows, accounts=account_roster(rows), history=_vision_history(),
                kind="connected" if any(row.get("kind") == "connected" for row in rows) else "pilot",
                jobs_path=str(jobs), state_path=str(state), updated_at=datetime.now(timezone.utc))


def _wang_gpu_label(row):
    if row.get("status") == "BLOCKED_EMPTY_POPULATION":
        return "Not started; preflight stop"
    if row.get("version") is None and row.get("status") == "NOT_SUBMITTED":
        return "Not submitted"
    gpu = row.get("gpu")
    if not gpu or not gpu.get("gpus"):
        return "Awaiting an authenticated exact-version GPU sample"
    values = "; ".join(f"{g['name']}: {g['utilization_percent']}%, {g['memory_used_bytes']/1024**2:.0f} MiB"
                       for g in gpu["gpus"])
    return values + (" | live sample" if _wang_tools().gpu_is_fresh(row) else " | last recorded, not live")


def _wang_backup_label(backup):
    if backup.get("available_files") == 0:
        return "Awaiting publication; no files exposed yet"
    return f"{backup.get('downloaded_files', '?')}/{backup.get('available_files', '?')} files"


def _display_wang_integrated(snapshot, *, console=None, timezone=None, read_error=None):
    stamp = snapshot["updated_at"].astimezone(timezone or timezone_utc()).strftime("%Y-%m-%d %H:%M:%S %Z")
    accounts = " | ".join(f"{a['account']}: {a['status_label']}" + (" (backup)" if a['role'] == 'backup' else "")
                          for a in snapshot["accounts"])
    connected = snapshot.get("kind") == "connected" or any(row.get("kind") == "connected" for row in snapshot["rows"])
    title = "Vision→Wang" if connected else "WANG GPU"
    if console is None:
        print(f"\n[{stamp}] {title} — current batch {snapshot['run_id']}")
        print(accounts)
        if read_error:
            print("Refresh unavailable: " + read_error)
        for row in snapshot["rows"]:
            version = "v" + str(row["version"]) if row.get("version") else "Not submitted"
            print(f"\n{row.get('display_title', 'Wang')} — {row['n_choices']} choices | {row.get('account')} | {version} | {row.get('status')}")
            if row.get("url"):
                print("  " + row["url"])
            print("  " + row.get("stage_line", "Waiting for stage logs"))
            print("  GPU: " + _wang_gpu_label(row))
            if row.get("backup"):
                print("  Backup: " + _wang_backup_label(row["backup"]))
        print("\nVISION HISTORY — saved local status, not current Wang runs")
        for row in snapshot["history"]:
            print(f"  {row['job']} ({row.get('stage', 'saved')}) | {row['account']} | v{row['version']} | {row['status']}")
        return
    from rich.console import Group
    from rich.columns import Columns
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text
    cards = []
    for row in snapshot["rows"]:
        table = Table.grid(padding=(0, 1))
        table.add_row("Account", Text(str(row.get("account", ""))))
        version = "v" + str(row["version"]) if row.get("version") else "Not submitted"
        table.add_row("Version / status", Text(f"{version} / {row.get('status')}"))
        table.add_row("Stage", Text(row.get("stage_line", "Waiting for stage logs")))
        table.add_row("GPU", Text(_wang_gpu_label(row)))
        if row.get("progress", {}).get("condition_total"):
            p = row["progress"]
            table.add_row("Saved conditions", Text(f"{p.get('completed_conditions', 0)}/{p['condition_total']}"))
        if row.get("progress", {}).get("stages_total"):
            p = row["progress"]
            table.add_row("Baseline stages", Text(f"{p.get('completed_stages', 0)}/{p['stages_total']}"))
        if row.get("backup"):
            table.add_row("Backup", Text(_wang_backup_label(row["backup"])))
        url = row.get("url", "")
        if url:
            table.add_row("Notebook", Text("Open notebook", style="link " + url))
        elif row.get("status") == "BLOCKED_EMPTY_POPULATION":
            table.add_row("Notebook", Text("Not submitted; preflight stop"))
        color = ("green" if row.get("status") == "COMPLETE" else "red" if row.get("status") == "ERROR"
                 else "yellow" if row.get("status") == "BLOCKED_EMPTY_POPULATION" else "cyan")
        cards.append(Panel(table, title=f"{row.get('display_title', 'Wang')} — {row['n_choices']} choices", border_style=color))
    history = Table(title="Vision history — saved local status", expand=True, show_edge=False)
    for label in ("Run", "Account", "Version", "Status"):
        history.add_column(label)
    for row in snapshot["history"]:
        history.add_row(Text(row["job"] + " / " + row.get("stage", "saved"), style="link " + row["url"]), Text(row["account"]),
                        Text("v" + str(row["version"])), Text(row["status"]))
    detail = "Frozen connector comparison; TRAIN-only selection; Vision history below." if any(r.get("comparison") for r in snapshot["rows"]) else "Frozen Vision→Wang baseline; Vision extraction history below." if connected else "Full 2,000-neuron circuits; Vision history is separate below."
    renderables = [Panel(Group(Text(f"Current {title} batch: {snapshot['run_id']} | {stamp}"),
                    Text(accounts), Text(detail)), border_style="cyan"),
                   Columns(cards, equal=True, expand=True), history]
    if read_error:
        renderables.append(Panel(Text("Refresh unavailable: " + read_error), border_style="yellow"))
    return Group(*renderables)


def timezone_utc():
    return timezone.utc


def _wang_integrated_loop(args, tz):
    """Use the familiar command for Wang first, without relabeling Vision."""
    console = None
    if not args.plain:
        try:
            from rich.console import Console
            console = Console(safe_box=True, highlight=False)
        except ImportError:
            pass
    snapshot = None
    live = None
    try:
        if console is not None and console.is_terminal and not args.once:
            from rich.live import Live
            live = Live(console=console, screen=True, auto_refresh=False,
                        redirect_stdout=False, redirect_stderr=False, vertical_overflow="crop")
            live.start()
        while True:
            started, error = time.monotonic(), None
            try:
                snapshot = _load_wang_snapshot(args)
            except Exception as exc:
                error = safe_message(exc)
                if snapshot is None:
                    print("Wang dashboard read unavailable: " + error, flush=True)
                    if args.once:
                        return 1
            if snapshot is not None:
                rendered = _display_wang_integrated(snapshot, console=console, timezone=tz, read_error=error)
                if live is not None:
                    live.update(rendered, refresh=True)
                elif console is not None:
                    console.print(rendered)
            if args.once:
                return 0
            time.sleep(max(0, args.interval - (time.monotonic() - started)))
    finally:
        if live is not None:
            live.stop()


def _prefer_wang(args):
    if args.jobs:
        # An explicitly requested Vision manifest must remain a Vision view.
        try:
            stage=json.loads(Path(args.jobs).read_text(encoding="utf-8-sig")).get("stage","")
            return stage in ("wang_gpu_pilot", "vision_wang_bridge") or stage.startswith("vision_wang_compare")
        except (OSError, ValueError, TypeError):
            return False
    try:
        _wang_tools().latest(root=ROOT)
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _research_manifest_round(manifest, watcher):
    """Explicit Goal32 manifests cannot fall back to an older dashboard."""
    if manifest.get('stage','').startswith('research_goal32_six_intrinsic') and not manifest.get('round_id'):
        raise ValueError('Goal32 dashboard needs the current explicit research round_id')
    return watcher.research_round_id(manifest) if manifest.get('stage','').startswith('research_') else None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, help="Prepared jobs manifest; defaults to the latest submitted batch")
    parser.add_argument("--state", type=Path, help="Matching deployment state; provide together with --jobs")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--interval", type=float, default=30)
    parser.add_argument("--lines", type=int, default=2, help="Recent log lines per job in --details or --plain mode")
    parser.add_argument("--details", action="store_true", help="Include recent meaningful logs and extra job details")
    parser.add_argument("--plain", action="store_true", help="Use the original text log view without a full-screen dashboard")
    parser.add_argument("--timezone", default="Asia/Tehran", help="Dashboard clock timezone (default: Asia/Tehran)")
    args = parser.parse_args(argv)
    if bool(args.jobs) != bool(args.state):
        parser.error("provide both --jobs and --state, or omit both to watch the latest submitted run")
    if args.interval < 1 or not 1 <= args.lines <= 100:
        parser.error("interval must be at least 1 second; lines must be 1..100")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    try:
        tz = monitor_timezone(args.timezone)
    except ValueError as exc:
        parser.error(str(exc))
    memory = SnapshotMemory()
    try:
        if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
        from tools import watch_research
        research_round=None
        if args.jobs:
            manifest=json.loads(Path(args.jobs).read_text(encoding='utf-8-sig'))
            research_round=_research_manifest_round(manifest,watch_research)
        else:
            try:research_round=watch_research.latest_round(ROOT)
            except ValueError:pass
        if research_round:
            args.follow_latest_research=not bool(args.jobs)
            return watch_research.loop(research_round,args,ROOT)
        if _prefer_wang(args):
            return _wang_integrated_loop(args, tz)
        if args.plain:
            return _plain_loop(args, memory)
        try:
            from rich.console import Console
        except ImportError:
            print("Rich is unavailable; using plain mode.", file=sys.stderr)
            return _plain_loop(args, memory)
        console = Console(safe_box=True, highlight=False)
        if (not console.is_terminal or console.is_dumb_terminal) and not args.once:
            return _plain_loop(args, memory)
        return _rich_view(args, memory, console, tz)
    except KeyboardInterrupt:
        print("\nViewer stopped. Kaggle jobs keep running.", flush=True)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
