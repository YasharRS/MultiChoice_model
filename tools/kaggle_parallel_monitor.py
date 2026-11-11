"""Follow the latest submitted batch and other active jobs, without remote writes."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json

from tools.kaggle_parallel_vision import TERMINAL, now, parallel_workers, registered_profiles, validate_batch
from tools.kaggle_account_quota import account_profiles, snapshot as quota_snapshot
from tools.watch_kaggle_vision import SnapshotMemory, latest_submitted, poll_one
from tools.watch_kaggle_account_probes import read_probe
from tools.vision_gpu_telemetry import validate_telemetry
from tools.kaggle_live_sources import OfficialSources

ACTIVE = {"RUNNING", "QUEUED", "SUBMITTED", "PENDING", "COMPILING", "CANCEL_REQUESTED", "READ_ERROR"}


def artifact_progress(entry, row):
    """Read preservation counters only for this exact notebook version."""
    job = entry["job"]
    folder = entry["state_path"].parent / "artifact_inventory"
    path = folder / (job["job"] + ".json")
    if path.parent != folder or type(row.get("version")) is not int or row["version"] < 1:
        return {}
    try:
        saved = json.loads(path.read_text(encoding="utf-8-sig"))
        if (saved.get("schema") != "vision_artifact_inventory_v1" or saved.get("ref") != job["kernel_slug"]
                or type(saved.get("version_number")) is not int
                or saved.get("version_number") != row["version"]):
            return {}
        def count(key):
            value = saved.get(key)
            return value if type(value) is int and value >= 0 else None
        files = saved.get("files", [])
        verified = sum(isinstance(f, dict) and f.get("backup_status") == "verified" for f in files) if isinstance(files, list) else None
        return dict(verified_files=verified, downloaded_files=count("downloaded_files"),
                    available_files=count("available_files"), bytes=count("downloaded_bytes"),
                    backup_complete=bool(saved.get("backup_complete") is True and not saved.get("listing_stale")
                        and saved.get("session_status") in TERMINAL and row.get("status") in TERMINAL))
    except (OSError, ValueError, TypeError, AttributeError):
        return {}


def entries(root, terminal=()):
    root = Path(root)
    try:
        latest_jobs, latest_state = latest_submitted(root)
    except ValueError:
        return None, []
    candidates = [(latest_jobs, latest_state, True)]
    candidates.extend((p, root.parent / "work/kaggle_parallel_vision" / p.parent.name / "deployment.json", False)
                      for p in (root / "dist/kaggle_parallel_vision").glob("*/jobs_manifest.json")
                      if p != latest_jobs)
    candidates.extend((p, root.parent / "work/kaggle_reference_control" / p.parent.name / "deployment.json", False)
                      for p in (root / "dist/kaggle_reference_control").glob("*/jobs_manifest.json") if p != latest_jobs)
    for stage in ("extract", "evaluate"):
        candidates.extend((p, root.parent / "work/kaggle_fast_vision" / p.parent.parent.name / stage / "deployment.json", False)
                          for p in (root / "dist/kaggle_fast_vision").glob(f"*/{stage}/jobs_manifest.json") if p != latest_jobs)
    selected, seen, batch = [], set(), None
    for jp, sp, latest in candidates:
        try:
            manifest = json.loads(jp.read_text(encoding="utf-8-sig"))
            state = json.loads(sp.read_text(encoding="utf-8-sig"))
            if manifest.get("schema") != "parallel_vision_jobs_v1" or manifest.get("run_id") != state.get("run_id"):
                continue
            validate_batch(manifest, state)
            if latest:
                batch = dict(run_id=manifest["run_id"], stage=manifest.get("stage"), jobs=len(manifest["jobs"]))
            for job in manifest["jobs"]:
                saved = state.get("jobs", {}).get(job["job"], {})
                version = saved.get("version_number")
                key = (job["kernel_slug"], version)
                if key in seen or (not latest and (key in terminal or saved.get("status") not in ACTIVE)):
                    continue
                if not latest and (type(version) is not int or version < 1):
                    continue
                seen.add(key)
                selected.append(dict(job=job, saved=saved, state_path=sp, jobs_path=jp,
                                     round_id=manifest.get("round_id"), latest=latest))
        except (OSError, ValueError, KeyError, TypeError):
            if latest:
                raise ValueError("The newest submitted batch has invalid jobs/state bindings") from None
    return batch, selected


class ParallelReader:
    def __init__(self, root, cache):
        self.root, self.cache = Path(root), Path(cache)
        self.terminal, self.memory = set(), SnapshotMemory()
        self.official = OfficialSources()
        self.remote = {}
        self.last_remote_success_at = None

    def close(self):
        self.official.close()

    def __call__(self):
        from tools import watch_research
        from tools.kaggle_research_portal import public_snapshot, utcnow

        batch, selected = entries(self.root, self.terminal)
        profiles = registered_profiles()
        assignments = account_profiles(profiles)
        roster = list(assignments)
        official = self.official.snapshot(assignments, [dict(e["job"], allow_new_version=(
            e["saved"].get("status") in TERMINAL
            or (e["job"]["kernel_slug"], e["saved"].get("version_number")) in self.terminal)) for e in selected])
        known = {(e["job"]["kernel_slug"], e["saved"].get("version_number")) for e in selected}
        for ref, version in official.get("version", {}).items():
            status = official.get("status", {}).get(ref, {})
            account = ref.split("/", 1)[0]
            key = ref, version.get("version_number")
            if (version.get("status") != "available" or status.get("latest_status") not in ACTIVE
                    or account not in assignments or key in self.terminal or key in known):
                continue
            job = dict(job="cli-" + ref.split("/", 1)[1], account=account, profile=assignments[account],
                       kernel_slug=ref, family="Discovered by official Kaggle CLI")
            self.remote[key] = dict(job=job, saved=dict(ref=ref, version_number=version["version_number"],
                                   status=status["latest_status"]), state_path=self.cache.parent / "remote" / job["job"] / "deployment.json")
        for key, entry in self.remote.items():
            if key not in known and key not in self.terminal:
                selected.append(entry)
        def one(entry):
            job, saved = entry["job"], entry["saved"]
            if not saved.get("version_number") and saved.get("last_error", {}).get("action") == "submit":
                return dict(job=job["job"], account=job["account"], job_spec=job, version=None,
                            status="SUBMISSION_UNCONFIRMED", error=saved["last_error"],
                            url="https://www.kaggle.com/code/" + job["kernel_slug"],
                            stage_line="Submission outcome unknown; reconcile the existing intent", checked_at=now())
            if job.get("stage") == "gpu_account_qualification" and saved.get("version_number"):
                result = read_probe(job, saved, entry["state_path"])
                row = dict(result, job=job["job"], job_spec=job, stage_line=result["stage"],
                           gpu_fresh=False,
                           source_label="Kaggle exact-version API")
                sample = result.get("gpu")
                if sample:
                    checked = validate_telemetry(dict(sample, schema="vision_gpu_telemetry_v1"), job, saved)
                    row["gpu"] = dict(sample, gpus=checked["gpus"]) if checked["identity_validated"] else None
                    row["gpu_fresh"] = checked["available"]
                return row
            return poll_one(job, saved, lines=100)

        rows = []
        with ThreadPoolExecutor(max_workers=parallel_workers(len(selected))) as pool:
            pending = [pool.submit(one, entry) for entry in selected]
            for entry, future in zip(selected, pending):
                try:
                    row = future.result()
                except Exception as exc:
                    job = entry["job"]
                    row = dict(job=job["job"], account=job["account"], job_spec=job,
                               url="https://www.kaggle.com/code/" + job["kernel_slug"],
                               version=entry["saved"].get("version_number"), status="READ_ERROR",
                               error=dict(message=type(exc).__name__), checked_at=now())
                rows.append(row)
        stamp = utcnow()
        rows = self.memory.update("parallel-batches", rows, stamp)
        for entry, row in zip(selected, rows):
            if row.get("status") in TERMINAL:
                self.terminal.add((entry["job"]["kernel_slug"], row.get("version")))
            probe_stage = row.get("stage_line") if entry["job"].get("stage") == "gpu_account_qualification" else None
            try:
                watch_research.enrich(row, entry, stamp)
            except (ValueError, KeyError, TypeError):
                row["stage_line"] = entry["job"].get("family", "Waiting for worker progress")
            if probe_stage:
                row["stage_line"] = probe_stage
            row["artifact_details"] = artifact_progress(entry, row)
            sample = row.get("gpu")
            if sample:
                checked = validate_telemetry(dict(sample, schema="vision_gpu_telemetry_v1"), entry["job"], entry["saved"], now=stamp)
                row["gpu"] = dict(sample, gpus=checked["gpus"]) if checked["identity_validated"] else None
                row["gpu_fresh"] = checked["available"]
            row["source_label"] = "Kaggle exact-version API"
            if row.get("account") not in roster:
                roster.append(row["account"])
        cli_quotas = {a: q for a, q in official.get("quota", {}).items() if q.get("status") == "available"}
        quotas = (dict(cli_quotas) if len(cli_quotas) == len(assignments)
                  else quota_snapshot(self.cache.parent / "parallel_account_quotas.json", profiles=profiles))
        for account, quota in official.get("quota", {}).items():
            if quota.get("status") == "available":
                quotas[account] = quota
        stage = ("اجراهای موازی · آخرین دسته: " + batch["run_id"] if batch
                 else "اجراهای کشف‌شده از CLI رسمی Kaggle" if rows else "هنوز دستهٔ ارسال‌شده‌ای ثبت نشده است")
        if batch and batch["stage"] == "gpu_account_qualification":
            stage += " · تست دسترسی GPU؛ نتیجهٔ علمی محسوب نمی‌شود"
        value = dict(rows=rows, account_order=roster, updated_at=stamp, active_goal_stage=stage, parallel_batch=batch)
        result = public_snapshot(value, quotas, official.get("status", {}), stamp)
        successful = [row.get("checked_at") for row in rows if row.get("checked_at") and row.get("status") not in
                      ("READ_ERROR", "NOT_SUBMITTED", "SUBMISSION_UNCONFIRMED")]
        if successful:
            self.last_remote_success_at = max(successful)
        failures = sum(row.get("status") == "READ_ERROR" for row in rows)
        result["monitor"] = dict(service="kaggle_parallel_live", automatic=True,
            state="degraded" if failures else "healthy" if successful else "idle",
            last_remote_success_at=self.last_remote_success_at, exact_version_successes=len(successful), read_errors=failures,
            providers=["official_kaggle_cli", "official_kaggle_sdk", "notebook_gpu_telemetry"],
            cli_inventory_checked_at=max((r.get("checked_at", "") for r in official.get("inventory", {}).values()), default=None),
            cli_inventory_accounts=sum(r.get("status") == "available" for r in official.get("inventory", {}).values()),
            cli_status_checked_at=max((r.get("checked_at", "") for r in official.get("status", {}).values()), default=None),
            cli_pending=official.get("pending", 0), inventory_interval_seconds=60, cli_status_interval_seconds=30)
        return result
