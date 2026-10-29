"""Read-only exact-version views of synthetic and connected Wang runs."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.watch_kaggle_vision import SnapshotMemory, poll_one

# Kaggle occasionally replays an early log prefix or returns no events. Retain
# exact-version history across refreshes, with timestamp order and run isolation.
_LOG_MEMORY = SnapshotMemory()


def progress_label(progress):
    phase = str(progress.get("phase", "unknown"))
    elapsed = max(0, int(progress.get("elapsed_seconds", 0)))
    duration = f"{elapsed//60}:{elapsed%60:02d}"
    labels = {"gpu_validation": "CUDA reference gate (compile + short parity tests)",
              "compiling": "Compiling full 20-replica CUDA circuit", "simulating": "Simulating 20 independent replicas",
              "case_complete": "Condition saved", "validation": "CUDA validation",
              "calibrating": "Calibrating on clean TRAIN validation", "evaluating": "Evaluating frozen Vision→Wang baseline",
              "repeating": "Repeating matched clean/noisy images",
              "screen": "Human pilot: screening frozen inputs", "confirm": "Human pilot: confirming two nominees",
              "evaluate": "Human pilot: final frozen evaluation", "repeat_check": "Human pilot: matched five-repeat checks"}
    text = labels.get(phase, phase.replace("_", " ")) + f" | elapsed {duration}"
    if progress.get("condition"):
        text += " | " + str(progress["condition"])
    if progress.get("condition_total"):
        text += f" | {progress.get('completed_conditions', 0)}/{progress['condition_total']} conditions saved"
    if progress.get("stage_samples_total") is not None:
        text += f" | {progress.get('stage_samples_done', 0)}/{progress['stage_samples_total']} images"
    if progress.get("batches_total") is not None:
        text += f" | {progress.get('batches_done', 0)}/{progress['batches_total']} batches"
    if progress.get("pooling"):
        text += " | pooling " + str(progress["pooling"])
    if progress.get("gain_multiplier") is not None:
        text += " | gain ×" + str(progress["gain_multiplier"])
    return text


def latest(root=ROOT):
    candidates = []
    for family, stage in (("kaggle_wang_pilot", "wang_gpu_pilot"), ("kaggle_connected_wang", "vision_wang_bridge")):
        for path in (Path(root) / "dist" / family).glob("*/jobs_manifest.json"):
            state = Path(root).parent / "work" / family / path.parent.name / "deployment.json"
            try:
                manifest = json.loads(path.read_text(encoding="utf-8-sig"))
                data = json.loads(state.read_text(encoding="utf-8-sig"))
                if (manifest.get("stage") != stage or data.get("run_id") != manifest.get("run_id") or
                        path.parent.name != manifest.get("run_id") or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", manifest["run_id"])):
                    continue
                stamps = []
                for spec in manifest.get("jobs", []):
                    saved = data.get("jobs", {}).get(spec["job"], {})
                    version = saved.get("version_number")
                    if (not isinstance(version, int) or isinstance(version, bool) or version < 1 or
                            saved.get("ref", spec["kernel_slug"]) != spec["kernel_slug"]):
                        continue
                    try:
                        stamp = datetime.fromisoformat(str(saved.get("submitted_at", "")).replace("Z", "+00:00"))
                        if stamp.tzinfo is not None:
                            stamps.append(stamp.timestamp())
                    except (ValueError, OverflowError):
                        pass
                if stamps:
                    candidates.append((max(stamps), path, state))
            except (OSError, ValueError, KeyError, TypeError):
                continue
    for family in ("kaggle_bridge_comparison","kaggle_human_pilot"):
        for path in (Path(root)/"dist"/family).glob("*/*/jobs_manifest.json"):
            state=Path(root).parent/"work"/family/path.parent.parent.name/path.parent.name/"deployment.json"
            try:
                manifest=json.loads(path.read_text());data=json.loads(state.read_text())
                if not manifest.get("stage","").startswith("vision_wang_compare") or data.get("run_id")!=manifest.get("run_id"):
                    continue
                stamps=[datetime.fromisoformat(item["submitted_at"].replace("Z","+00:00")).timestamp()
                        for item in data.get("jobs",{}).values() if isinstance(item.get("version_number"),int) and item.get("submitted_at")]
                if stamps:candidates.append((max(stamps),path,state))
            except (OSError,ValueError,KeyError,TypeError):pass
    if not candidates:
        raise ValueError("No submitted Wang or Vision→Wang run is available")
    _, jobs, state = max(candidates, key=lambda x: x[0])
    return jobs, state


def gpu_is_fresh(row, now=None):
    """Only an authenticated, matching active version can have live telemetry."""
    gpu = row.get("gpu") or {}
    expected = row.get("job_spec", {}).get("kernel_slug") or row.get("deployment", {}).get("ref")
    version = row.get("version")
    if (row.get("status") != "RUNNING" or not isinstance(version, int) or isinstance(version, bool) or version < 1 or
            not expected or gpu.get("ref") != expected or gpu.get("version_number") != version):
        return False
    try:
        stamp = datetime.fromisoformat(gpu["measured_at"].replace("Z", "+00:00"))
        return 0 <= ((now or datetime.now(timezone.utc)) - stamp).total_seconds() <= 90
    except (KeyError, ValueError, TypeError, OverflowError):
        return False


def _local_unsubmitted(spec, saved):
    blocked = saved.get("status") == "BLOCKED_EMPTY_POPULATION" or spec.get("scientific_preflight", {}).get("eligible") is False
    return dict(job=spec["job"], account=spec["account"], version=None, url="", lines=[],
                job_spec=spec, deployment=saved,
                status="BLOCKED_EMPTY_POPULATION" if blocked else "NOT_SUBMITTED",
                reason=saved.get("reason"), scientific_preflight=saved.get("scientific_preflight", spec.get("scientific_preflight", {})))


def human_cpu_progress(state_path, n_choices):
    stage=Path(state_path).parent;task=f"{n_choices}class"
    paths=[stage/"cpu"/task/"progress.json",stage.parent/"final"/task/"progress.json"]
    existing=[p for p in paths if p.exists()]
    if not existing:return None
    path=max(existing,key=lambda p:p.stat().st_mtime)
    try:
        cpu=json.loads(path.read_text());age=time.time()-path.stat().st_mtime
        if cpu.get("status")!="running":return None
        detail=str(cpu.get("candidate") or cpu.get("model") or cpu.get("track") or cpu.get("stage","calibration"))
        if cpu.get("threshold_hz") is not None:detail+=f" | threshold {cpu['threshold_hz']} Hz"
        if cpu.get("bootstrap_done") is not None:detail+=f" | bootstrap {cpu['bootstrap_done']}/{cpu.get('bootstrap_planned')}"
        if cpu.get("remaining_seconds") is not None:detail+=f" | {int(cpu['remaining_seconds'])}s budget left"
        fresh=0<=age<=90
        return dict(progress={**cpu,"phase":"human_fitting_cpu","fresh":fresh},
                    line=("Human fit CPU | " if fresh else "Last local fit status (stale) | ")+detail)
    except (OSError,ValueError,TypeError):return None


def snapshot(jobs_path, state_path):
    manifest = json.loads(Path(jobs_path).read_text(encoding="utf-8-sig"))
    state = json.loads(Path(state_path).read_text(encoding="utf-8-sig"))
    if (manifest.get("stage") not in ("wang_gpu_pilot", "vision_wang_bridge") and not manifest.get("stage","").startswith("vision_wang_compare")) or state.get("run_id") != manifest.get("run_id"):
        raise ValueError("Wang jobs/deployment identity differs")
    jobs = manifest["jobs"]
    assigned={(j["account"], j["n_choices"]) for j in jobs}
    expected={("yasharrs", 3), ("yasharrshahir", 4)}
    comparison=manifest["stage"].startswith("vision_wang_compare")
    if (not assigned or not assigned.issubset(expected) or len(assigned)!=len(jobs) or (not comparison and assigned!=expected)):
        raise ValueError("Expected the two assigned Wang GPU jobs")
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = []
        for spec in jobs:
            saved = state.get("jobs", {}).get(spec["job"], {})
            version = saved.get("version_number")
            if version is None:
                pending.append(_local_unsubmitted(spec, saved))
            elif not isinstance(version, int) or isinstance(version, bool) or version < 1:
                raise ValueError("Invalid submitted Wang version")
            else:
                pending.append(pool.submit(poll_one, spec, saved, 150))
        rows = [item if isinstance(item, dict) else item.result() for item in pending]
    now = datetime.now(timezone.utc)
    rows = _LOG_MEMORY.update(manifest["run_id"], rows, now)
    for row, spec in zip(rows, jobs):
        row["n_choices"] = spec["n_choices"]
        row["kind"] = "connected" if manifest["stage"] != "wang_gpu_pilot" else "pilot"
        row["comparison"] = manifest["stage"].startswith("vision_wang_compare")
        row["display_title"] = "Vision→Wang" if row["kind"] == "connected" else "Wang"
        row.setdefault("job_spec", spec)
        row.setdefault("deployment", state.get("jobs", {}).get(spec["job"], {}))
        row["gpu"], row["stage_line"] = None, "Waiting for stage logs"
        if row.get("version") is None:
            row.pop("progress", None)
            row.pop("completion", None)
            if row.get("status") == "BLOCKED_EMPTY_POPULATION":
                missing = row.get("scientific_preflight", {}).get("missing_classes", [])
                detail = "no " + ", ".join(map(str, missing)) + "-selective channels" if missing else "empty class population"
                row["stage_line"] = "Preflight stop: " + detail + "; no notebook submitted"
            else:
                row["stage_line"] = "Not submitted"
            continue
        for line in row.get("all_lines", row.get("lines", [])):
            if line.startswith(("WANG_GPU ","VISION_GPU ")):
                try:
                    gpu = json.loads(line.split(" ",1)[1])
                    if gpu.get("ref") == spec["kernel_slug"] and gpu.get("version_number") == row.get("version"):
                        row["gpu"] = gpu
                        row["gpu"]["fresh"] = gpu_is_fresh(row, now)
                except (ValueError, KeyError, TypeError):
                    pass
            elif line.startswith("WANG_PROGRESS ") or line.startswith("WANG_STAGE {"):
                try:
                    row["progress"] = json.loads(line.split(" ", 1)[1])
                    row["stage_line"] = progress_label(row["progress"])
                except (ValueError, TypeError):
                    pass
            elif line.startswith("WANG_FINISHED "):
                try:
                    finished = json.loads(line.removeprefix("WANG_FINISHED "))
                    if finished.get("n_choices") != spec["n_choices"]:
                        continue
                    if row["kind"] == "connected" and finished.get("kind") != "connected":
                        continue
                    row["completion"] = finished
                    if row.get("comparison"):
                        row["progress"]={**row.get("progress",{}),"phase":finished["status"]}
                        row["stage_line"]="Connector comparison "+spec.get("comparison_stage","extraction")+": "+finished["status"]
                        continue
                    if row["kind"] == "connected":
                        total = finished.get("stages_total", 3)
                        row["progress"] = {key: value for key, value in row.get("progress", {}).items()
                                           if key not in ("condition", "condition_total", "completed_conditions")}
                        row["progress"].update(phase=finished["status"], completed_stages=finished["completed_conditions"], stages_total=total)
                        row["stage_line"] = f"Baseline {finished['status']} | {finished['completed_conditions']}/{total} stages complete"
                        continue
                    total = spec.get("conditions_expected", 2 + 2 * spec["n_choices"])
                    row["progress"] = {**row.get("progress", {}),
                        "phase": finished["status"], "condition": None,
                        "completed_conditions": finished["completed_conditions"], "condition_total": total}
                    row["stage_line"] = (f"Pilot {finished['status']} | "
                        f"{finished['completed_conditions']}/{total} conditions saved")
                except (ValueError, KeyError, TypeError):
                    pass
            elif line.startswith("WANG_NOTEBOOK_FINISHED ") and row.get("completion"):
                # Keep the final saved count rather than the preceding heartbeat.
                pass
            elif line.startswith("WANG_"):
                row["stage_line"] = line[:240]
        inventory = Path(state_path).parent / "artifact_inventory" / (spec["job"] + ".json")
        if inventory.exists():
            data = json.loads(inventory.read_text())
            if data.get("ref") == spec["kernel_slug"] and data.get("version_number") == row.get("version"):
                row["backup"] = {k:data.get(k) for k in ("downloaded_files", "available_files", "backup_complete")}
        if row.get("comparison") and Path(state_path).parent.name=="extract":
            local=Path(state_path).parent.parent/"cpu"/f"{spec['n_choices']}class"/"progress.json"
            try:
                cpu=json.loads(local.read_text())
                if cpu.get("status")=="running":
                    row["stage_line"]="CPU screening | "+str(cpu.get("candidate"))+" | fold "+str(cpu.get("fold"))+" | alpha "+str(cpu.get("alpha"))
                    row["progress"]={**cpu,"phase":"cpu_screening"}
            except (OSError,ValueError):pass
        if spec.get("human_pilot"):
            local=human_cpu_progress(state_path,spec['n_choices'])
            if local:row["stage_line"]=local["line"];row["progress"]=local["progress"]
            workflow=Path(state_path).parent.parent/"workflow.json"
            try:
                flow=json.loads(workflow.read_text())
                if flow.get("run_id")==manifest["run_id"]:
                    row["workflow"]={k:flow.get(k) for k in ("status","phase","error","delivery")}
                    if flow.get("status")=="needs_review":row["stage_line"]="Human workflow stopped without retry | "+str(flow.get("error"))
                    elif flow.get("status")=="complete":row["stage_line"]="Human pilot complete | results and backups saved"
            except (OSError,ValueError,TypeError):pass
    return manifest["run_id"], rows


def render_plain(run_id, rows):
    title = "Vision→Wang baseline" if any(row.get("kind") == "connected" for row in rows) else "Wang GPU pilot"
    print(f"\n{title} {run_id} | {datetime.now(timezone.utc):%H:%M:%S UTC}")
    for row in rows:
        version = "v" + str(row["version"]) if row.get("version") else "Not submitted"
        print(f"\n{row.get('display_title', 'Wang')} — {row['n_choices']} choices | {row.get('account')} | {version} | {row.get('status')}")
        if row.get("url"):
            print(" ", row["url"])
        print(" ", row["stage_line"])
        gpu = row.get("gpu")
        if gpu:
            for device in gpu.get("gpus", []):
                label = "live sample" if gpu_is_fresh(row) else "last recorded sample"
                print(f"  {device['name']}: {device['utilization_percent']}% GPU, "
                      f"{device['memory_used_bytes']/1024**2:.0f} MiB ({label})")
        elif row.get("version"):
            print("  GPU utilization: no authenticated measurement yet")
        else:
            print("  GPU: not started")
        if row.get("backup"):
            d = row["backup"]
            print(f"  Backup: {d['downloaded_files']}/{d['available_files']} files")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--plain", action="store_true")
    parser.add_argument("--interval", type=float, default=20)
    args = parser.parse_args()
    if bool(args.jobs) != bool(args.state) or args.interval < 1:
        parser.error("Pass both --jobs/--state and use interval >=1")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    jobs, state = (args.jobs, args.state) if args.jobs else latest()
    while True:
        started = time.monotonic()
        run_id, rows = snapshot(jobs, state)
        try:
            if args.plain:
                raise ImportError
            from rich.console import Console
            from rich.panel import Panel
            from rich.table import Table
            from rich.text import Text
            console = Console(highlight=False, safe_box=True)
            if console.is_terminal and not args.once:
                console.clear()
            connected = any(row.get("kind") == "connected" for row in rows)
            heading = "Vision→Wang baseline" if connected else "Wang GPU pilot"
            detail = "Frozen vision evidence; full 2,000-neuron decision circuits" if connected else "Full 2,000-neuron circuits; synthetic input"
            console.print(Panel(f"{heading} — {run_id}\n{detail}", border_style="cyan"))
            for row in rows:
                table = Table.grid(padding=(0, 2))
                table.add_row("Account", str(row.get("account")))
                version = "v" + str(row["version"]) if row.get("version") else "Not submitted"
                table.add_row("Version / status", f"{version} / {row.get('status')}")
                table.add_row("Stage", row["stage_line"])
                gpu = row.get("gpu")
                gpu_label = "No authenticated utilization measurement" if row.get("version") else "Not started"
                if gpu and gpu.get("gpus"):
                    gpu_label = "; ".join(f"{g['name']}: {g['utilization_percent']}%, {g['memory_used_bytes']/1024**2:.0f} MiB" for g in gpu["gpus"])
                    if not gpu_is_fresh(row):
                        gpu_label += " (last recorded; not live)"
                table.add_row("GPU", gpu_label)
                if row.get("url"):
                    table.add_row("Notebook", Text(row["url"], style="link " + row["url"]))
                if row.get("backup"):
                    b = row["backup"]
                    table.add_row("Backup", f"{b['downloaded_files']}/{b['available_files']} files")
                color = "green" if row.get("status") == "COMPLETE" else "yellow" if row.get("status") == "BLOCKED_EMPTY_POPULATION" else "blue"
                console.print(Panel(table, title=f"{row.get('display_title', 'Wang')} — {row['n_choices']} choices", border_style=color))
        except ImportError:
            render_plain(run_id, rows)
        if args.once:
            return 0
        time.sleep(max(0, args.interval-(time.monotonic()-started)))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Viewer stopped; remote notebooks keep running.")
