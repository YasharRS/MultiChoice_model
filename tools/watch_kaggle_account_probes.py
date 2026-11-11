"""Read-only live terminal for a manifest-bound batch of private CUDA probes."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from tools.kaggle_parallel_vision import parallel_workers, safe_message, validate_batch, write_json
from tools.watch_kaggle_vision import _event_lines, monitor_timezone, poll_one


COLORS = {"QUEUED": "yellow", "RUNNING": "cyan", "COMPLETE": "green",
          "ERROR": "red", "READ_ERROR": "yellow", "CANCEL_ACKNOWLEDGED": "dim"}


def read_probe(job, saved, state_path):
    if type(saved.get("version_number")) is not int or saved["version_number"] != 1:
        raise ValueError("Expected the submitted exact Version 1")
    try:
        row = poll_one(job, saved, lines=100)
    except Exception as exc:
        row = dict(status="READ_ERROR", error=dict(message=safe_message(exc)),
                   url="https://www.kaggle.com/code/" + job["kernel_slug"])
    lines = row.get("all_lines", row.get("lines", []))
    retained = state_path.parent / "outputs" / job["job"] / "kernel.log"
    if retained.is_file() and retained.stat().st_size < 2 * 1024**2:
        try:
            lines = [*_event_lines(json.loads(retained.read_text(encoding="utf-8"))), *lines]
        except (OSError, ValueError, TypeError):
            pass
    report, gpu, stage = None, None, "Waiting for worker logs"
    for line in lines:
        if line.startswith("GPU_ACCOUNT_PROBE compiling"):
            stage = "Compiling CUDA float64 kernel"
        elif line.startswith("GPU_ACCOUNT_PROBE measuring"):
            stage = "Computing on actual CUDA devices"
        for prefix in ("WANG_GPU ", "GPU_ACCOUNT_PROBE_FINISHED "):
            if not line.startswith(prefix):
                continue
            try:
                value = json.loads(line[len(prefix):])
                if not isinstance(value, dict):
                    continue
                if prefix == "WANG_GPU ":
                    if (value.get("ref") == job["kernel_slug"]
                            and type(value.get("version_number")) is int
                            and value["version_number"] == 1
                            and (gpu is None or value.get("measured_at", "") >= gpu.get("measured_at", ""))):
                        gpu = value
                elif (value.get("ref") == job["kernel_slug"]
                      and type(value.get("version")) is int and value["version"] == 1):
                    report = value
            except (ValueError, TypeError):
                pass
    if row["status"] == "QUEUED":
        stage = "Waiting in Kaggle queue"
    elif report:
        stage = ("CUDA + float64 PASSED" if report.get("status") == "passed"
                 else safe_message(report.get("error", "CUDA qualification failed"), 180))
    elif row["status"] == "ERROR":
        stage = row.get("failure_message") or "Run failed; waiting for published error"
    elif row["status"] == "READ_ERROR":
        stage = row.get("error", {}).get("message", "Status read unavailable")
    return dict(account=job["account"], ref=job["kernel_slug"], version=1,
                status=row["status"], stage=stage, gpu=gpu, report=report,
                submitted_at=saved.get("submitted_at"), checked_at=row.get("checked_at"),
                url=row["url"], all_lines=lines)



def snapshot(jobs_path, state_path):
    manifest = json.loads(jobs_path.read_text(encoding="utf-8-sig"))
    state = json.loads(state_path.read_text(encoding="utf-8-sig"))
    if (manifest.get("schema") != "parallel_vision_jobs_v1"
            or manifest.get("stage") != "gpu_account_qualification"
            or manifest.get("run_id") != state.get("run_id")):
        raise ValueError("Expected matching CUDA probe jobs and deployment")
    validate_batch(manifest, state)
    jobs = manifest["jobs"]

    def one(job):
        saved = state["jobs"].get(job["job"], {})
        if not saved.get("version_number"):
            return dict(account=job["account"], ref=job["kernel_slug"], version=None,
                        status="NOT_SUBMITTED", stage="Prepared; no submitted version", gpu=None, report=None,
                        url="https://www.kaggle.com/code/" + job["kernel_slug"], checked_at=None)
        return read_probe(job, saved, state_path)

    with ThreadPoolExecutor(max_workers=parallel_workers(len(jobs))) as pool:
        rows = list(pool.map(one, jobs))
    return dict(run_id=manifest["run_id"], checked_at=datetime.now(timezone.utc).isoformat(), rows=rows)


def render(value, interval, error=None, refreshing=False, timezone_name="Asia/Tehran"):
    tz = monitor_timezone(timezone_name)
    now = datetime.now(tz)
    table = Table(expand=True, show_lines=False)
    for label in ("Account / v1", "Status", "GPU measurement", "Stage"):
        if label in ("Account / v1", "Status"):
            table.add_column(label, width=13 if label == "Account / v1" else 10, no_wrap=True)
        else:
            table.add_column(label, ratio=3 if label == "Stage" else 2)
    for row in value.get("rows", []):
        gpu = row.get("gpu")
        measurement = "No sample yet"
        if gpu:
            try:
                age = int((now - datetime.fromisoformat(gpu["measured_at"])).total_seconds())
                if age < 0:
                    age = None
            except (ValueError, KeyError, TypeError):
                age = None
            live = row["status"] == "RUNNING" and age is not None and age <= 90
            label = "LIVE" if live else "LAST"
            devices = gpu.get("gpus", [])
            model = "T4" if devices and all(g.get("name") == "Tesla T4" for g in devices) else "GPU"
            measurement = f"{model} x{len(devices)} | " + "/".join(f"{g['utilization_percent']:g}%" for g in devices)
            measurement += f"\n{label}" + (f" {age}s ago" if age is not None else "")
        account = Text(row["account"], style="link " + row["url"])
        table.add_row(account, Text(row["status"], style=COLORS.get(row["status"], "white")),
                      Text(measurement), Text(row["stage"]))
    stamp = value.get("checked_at")
    updated = datetime.fromisoformat(stamp).astimezone(tz).strftime("%H:%M:%S") if stamp else "connecting"
    zone_label = "Tehran" if timezone_name == "Asia/Tehran" else timezone_name
    header = Text(f"{now:%Y-%m-%d %H:%M:%S} {zone_label}  |  refresh {interval:g}s  |  last check {updated}"
                  + ("  |  reading Kaggle..." if refreshing else ""), style="cyan")
    items = [header, table]
    if error:
        items.append(Text("Refresh unavailable: " + error, style="yellow"))
    items.append(Text("Queued = no execution confirmed. LAST = historical sample. Ctrl+C closes this viewer.", style="dim"))
    return Panel(Group(*items), title="KAGGLE / PRIVATE CUDA PROBES", border_style="cyan")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", required=True, type=Path)
    parser.add_argument("--state", required=True, type=Path)
    parser.add_argument("--interval", type=float, default=10)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--plain", action="store_true")
    parser.add_argument("--timezone", default="Asia/Tehran")
    args = parser.parse_args(argv)
    if args.interval < 5:
        parser.error("Refresh interval must be at least 5 seconds")
    console = Console(highlight=False, safe_box=True)
    if args.once or args.plain:
        try:
            while True:
                console.print(render(snapshot(args.jobs, args.state), args.interval, timezone_name=args.timezone))
                if args.once:
                    break
                time.sleep(args.interval)
        except KeyboardInterrupt:
            console.print("Viewer closed. Kaggle jobs keep running.")
        return 0
    value, error = {}, None
    pool = ThreadPoolExecutor(max_workers=1)
    future, last_started = None, 0
    try:
        with Live(render(value, args.interval, timezone_name=args.timezone), console=console, screen=True, auto_refresh=False,
                  redirect_stdout=False, redirect_stderr=False, vertical_overflow="visible") as live:
            while True:
                if future is None and time.monotonic() - last_started >= args.interval:
                    future = pool.submit(snapshot, args.jobs, args.state)
                    last_started = time.monotonic()
                if future is not None and future.done():
                    try:
                        value, error = future.result(), None
                        write_json(args.state.parent / "probe_live_view.json", value)
                    except Exception as exc:
                        error = safe_message(exc)
                    future = None
                live.update(render(value, args.interval, error, future is not None, args.timezone), refresh=True)
                time.sleep(.5)
    except KeyboardInterrupt:
        console.print("Viewer closed. Kaggle jobs keep running.")
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
