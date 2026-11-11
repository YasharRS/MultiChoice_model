"""Follow the latest submitted batch and other active jobs, without remote writes."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json

from tools.kaggle_parallel_vision import TERMINAL, now, parallel_workers, registered_profiles, validate_batch
from tools.kaggle_account_quota import account_profiles, snapshot as quota_snapshot
from tools.watch_kaggle_vision import SnapshotMemory, latest_submitted, poll_one
from tools.watch_kaggle_account_probes import read_probe
from tools.vision_gpu_telemetry import validate_telemetry

ACTIVE = {"RUNNING", "QUEUED", "SUBMITTED", "PENDING", "COMPILING", "CANCEL_REQUESTED", "READ_ERROR"}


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

    def __call__(self):
        from tools import watch_research
        from tools.kaggle_research_portal import public_snapshot, utcnow

        batch, selected = entries(self.root, self.terminal)
        profiles = registered_profiles()
        roster = list(account_profiles(profiles))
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
            sample = row.get("gpu")
            if sample:
                checked = validate_telemetry(dict(sample, schema="vision_gpu_telemetry_v1"), entry["job"], entry["saved"], now=stamp)
                row["gpu"] = dict(sample, gpus=checked["gpus"]) if checked["identity_validated"] else None
                row["gpu_fresh"] = checked["available"]
            row["source_label"] = "Kaggle exact-version API"
            if row.get("account") not in roster:
                roster.append(row["account"])
        quotas = quota_snapshot(self.cache.parent / "parallel_account_quotas.json", profiles=profiles)
        stage = ("اجراهای موازی · آخرین دسته: " + batch["run_id"] if batch
                 else "هنوز دستهٔ ارسال‌شده‌ای ثبت نشده است")
        if batch and batch["stage"] == "gpu_account_qualification":
            stage += " · تست دسترسی GPU؛ نتیجهٔ علمی محسوب نمی‌شود"
        value = dict(rows=rows, account_order=roster, updated_at=stamp, active_goal_stage=stage, parallel_batch=batch)
        result = public_snapshot(value, quotas, {}, stamp)
        return result
