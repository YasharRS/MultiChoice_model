"""Persist semantic research steps from the portal's sanitized observations.

This module reads no scientific sources and performs no remote operations. Job
completion means a run ended; only upstream validated reviews describe results.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import threading
import uuid


_SCHEMA = "research_tree_state_v1"
_MAX_JOBS = 120
_MAX_REVIEWS = 64
_MAX_EVENTS = 20
_MAX_CACHE_BYTES = 1024 * 1024
_TREE_STATUSES = {"running", "pending", "failed", "control", "best", "promising", "untested"}
_READ_ERRORS = {"READ_ERROR", "UNKNOWN", "UNAVAILABLE"}
_RUNNING = {"RUNNING", "COMPILING"}
_FAILED = {"ERROR", "FAILED", "CANCEL_ACKNOWLEDGED", "CANCELLED", "CANCELED"}
_KNOWN = _RUNNING | _FAILED | {"COMPLETE", "QUEUED", "SUBMITTED", "PENDING", "CANCEL_REQUESTED",
                             "NOT_SUBMITTED", "SUBMISSION_UNCONFIRMED"}
_PHASES = {"parallel_gpu_validation_and_compile": "کامپایل و کنترل GPU",
           "goal38_paired_recurrence_OFF_images": "اجرای مسیرهای تصویری با بازگشت قطع‌شده"}
_REVIEW_TITLES = {"K3": "نتیجهٔ سه‌کلاسه", "K4": "نتیجهٔ چهارکلاسه",
                  "K4_controls": "کنترل‌های چهارکلاسه", "K3_oracle": "آزمون تشخیصی سه‌کلاسه",
                  "K4_oracle": "آزمون تشخیصی چهارکلاسه", "K3_direction_radial": "کنترل جهت و شعاع"}


def _text(value, limit=600):
    return " ".join(str(value or "").split())[:limit]


def _count(value):
    if type(value) is int:
        return value if value >= 0 else None
    if type(value) is not float or not math.isfinite(value):
        return None
    return int(value) if value >= 0 and value == int(value) else None


def _digest(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _tree_status(status):
    if status in _RUNNING:
        return "running"
    if status in _FAILED:
        return "failed"
    return "pending"


def _fresh_read(checked_at, stamp):
    try:
        checked = datetime.fromisoformat(str(checked_at).replace("Z", "+00:00"))
        current = stamp if isinstance(stamp, datetime) else datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
        return checked.tzinfo is not None and current.tzinfo is not None and 0 <= (current - checked).total_seconds() <= 90
    except (ValueError, TypeError, OverflowError):
        return False


def age_activity(tree, stamp, *, unavailable=False):
    """Expire execution markers independently of stored research achievements."""
    active = []
    for branch in tree.get("branches", []):
        for leaf in branch.get("leaves", []):
            activity = leaf.get("activity", {})
            if activity.get("state") == "running":
                if unavailable or not _fresh_read(activity.get("checked_at"), stamp):
                    activity["state"] = "unconfirmed"
                else:
                    active.append(leaf["id"])
    tree.setdefault("current", {}).update(active_ids=active, active_count=len(active))


def _next(status, backup_complete=False):
    if status == "COMPLETE":
        if backup_complete:
            return "اجرا پایان یافت و خروجی محفوظ است؛ گام بعد: بررسی مستقل علمی"
        return "اجرا پایان یافت؛ گام بعد: حفظ خروجی و بررسی علمی"
    if status in _FAILED:
        return "گام بعد: بررسی خطای اجرا و تصمیم دربارهٔ ادامه"
    if status in _RUNNING:
        return "گام بعد: ادامهٔ محاسبه و ثبت خروجی"
    if status == "SUBMISSION_UNCONFIRMED":
        return "گام بعد: بررسی رسید ارسال و تأیید نسخه"
    return "گام بعد: انتظار برای شروع در Kaggle"


def _leaf(identity, job):
    pieces = [job["status"]]
    if job["phase"]:
        pieces.append(_PHASES.get(job["phase"], job["phase"]))
    if job["done"] is not None:
        total = "؟" if job["total"] is None else str(job["total"])
        pieces.append(f"بسته‌های کامل: {job['done']}/{total}")
    if job["artifacts"]:
        pieces.append(f"فایل‌های تأییدشده: {job['artifacts']}")
    if job.get("downloaded_files") is not None:
        available = job.get("available_files")
        pieces.append(f"فایل‌های ذخیره‌شده: {job['downloaded_files']}/{available if available is not None else '؟'}")
    pieces.append(_next(job["status"], job.get("backup_complete", False)))
    task = {"3class": "سه‌کلاسه", "4class": "چهارکلاسه"}.get(job.get("task"))
    title = [task, f"تکرار {job['repeat']}" if job.get("repeat") is not None else None,
             job["account"], f"نسخهٔ {job['version']}"]
    return dict(id=identity, title=" · ".join(value for value in title if value),
                status=_tree_status(job["status"]), note=" · ".join(pieces),
                url="https://www.kaggle.com/code/" + job["ref"])


def _valid_cached_job(identity, job):
    if not isinstance(job, dict):
        return False
    if (not isinstance(job.get("ref"), str) or len(job["ref"]) > 250
            or not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+", job["ref"])
            or type(job.get("version")) is not int or job["version"] < 1
            or identity != job["ref"] + "@" + str(job["version"])
            or not isinstance(job.get("account"), str)
            or job["account"].lower() != job["ref"].split("/", 1)[0].lower()
            or job.get("status") not in _KNOWN
            or not isinstance(job.get("phase"), str) or len(job["phase"]) > 200):
        return False
    for key in ("done", "total", "artifacts"):
        if key not in job or (job[key] is not None and _count(job[key]) is None):
            return False
    for key in ("downloaded_files", "available_files", "repeat"):
        if job.get(key) is not None and _count(job[key]) is None:
            return False
    return isinstance(job.get("task", ""), str) and isinstance(job.get("backup_complete", False), bool)


class ResearchTreeTracker:
    """Keep a bounded journal whose revision changes only with meaningful evidence."""

    def __init__(self, cache_path):
        self.cache_path = Path(cache_path)
        self._lock = threading.Lock()
        self._state = self._load()

    def _load(self):
        try:
            if self.cache_path.stat().st_size > _MAX_CACHE_BYTES:
                return {}
            state = json.loads(self.cache_path.read_text(encoding="utf-8"))
            semantic = state["semantic"]
            if (state.get("schema") != _SCHEMA or not isinstance(semantic, dict)
                    or not isinstance(semantic.get("jobs"), dict) or len(semantic["jobs"]) > _MAX_JOBS
                    or not isinstance(semantic.get("reviews"), dict) or len(semantic["reviews"]) > _MAX_REVIEWS
                    or state.get("revision") != _digest(semantic)
                    or not isinstance(state.get("order"), list)
                    or set(state["order"]) != set(semantic["jobs"])
                    or len(state["order"]) != len(semantic["jobs"])
                    or not all(_valid_cached_job(key, row) for key, row in semantic["jobs"].items())
                    or not all(isinstance(key, str) and isinstance(row, dict)
                               and row.get("status") in _TREE_STATUSES and isinstance(row.get("note"), str)
                               and len(row["note"]) <= 600 for key, row in semantic["reviews"].items())
                    or not isinstance(state.get("recent_steps"), list)
                    or len(state["recent_steps"]) > _MAX_EVENTS
                    or not all(isinstance(row, dict) and all(isinstance(row.get(key), str)
                               for key in ("id", "at", "title", "note", "status")) for row in state["recent_steps"])
                    or not isinstance(state.get("changed_at"), str)
                    or not isinstance(state.get("batch"), dict)
                    or not isinstance(state.get("stage"), str)
                    or not isinstance(state.get("current_ids", []), list)
                    or not all(isinstance(key, str) and key in semantic["jobs"] for key in state.get("current_ids", []))):
                return {}
            return state
        except (OSError, ValueError, KeyError, TypeError):
            return {}

    def _save(self, state):
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.cache_path.with_name("." + self.cache_path.name + "." + uuid.uuid4().hex + ".tmp")
        try:
            payload = json.dumps(state, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            if len(payload.encode("utf-8")) > _MAX_CACHE_BYTES:
                raise OSError("Research tree cache limit exceeded")
            with temporary.open("w", encoding="utf-8", newline="\n") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.cache_path)
        finally:
            if temporary.exists():
                temporary.unlink()

    def update(self, snapshot):
        with self._lock:
            return self._update(snapshot)

    def _update(self, snapshot):
        stamp = snapshot.get("updated_at") or datetime.now(timezone.utc).isoformat()
        previous = self._state
        old = previous.get("semantic", dict(jobs={}, reviews={}))
        semantic = deepcopy(old)
        order = list(previous.get("order", []))
        changed_jobs, changed_reviews, observed, read_errors = [], [], [], 0
        observations = {}
        for account in snapshot.get("accounts", []):
            if not isinstance(account, dict):
                continue
            owner = account.get("account")
            for row in account.get("jobs", []):
                if not isinstance(row, dict):
                    continue
                status = _text(row.get("status"), 50).upper()
                ref, version = row.get("ref"), row.get("version")
                if (not isinstance(ref, str) or len(ref) > 250
                        or not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+", ref)
                        or ref.split("/", 1)[0].lower() != str(owner).lower()
                        or type(version) is not int or version < 1):
                    continue
                identity = ref + "@" + str(version)
                observations[identity] = dict(status=status, checked_at=row.get("checked_at"))
                if status in _READ_ERRORS:
                    read_errors += 1
                    if identity in semantic["jobs"]:
                        observed.append(identity)
                    continue
                if status not in _KNOWN:
                    read_errors += 1
                    if identity in semantic["jobs"]:
                        observed.append(identity)
                    continue
                observed.append(identity)
                batches, artifacts = row.get("batches") or {}, row.get("artifacts") or {}
                prior = semantic["jobs"].get(identity, {})
                # Missing progress during an otherwise valid status read is not
                # evidence that completed work or preserved files disappeared.
                done, total = _count(batches.get("done")), _count(batches.get("total"))
                verified = _count(artifacts.get("verified_files"))
                downloaded = _count(artifacts.get("downloaded_files"))
                available = _count(artifacts.get("available_files"))
                job = dict(account=owner, ref=ref, version=version, status=status or "PENDING",
                           phase=_text(row.get("phase"), 200) or prior.get("phase", ""),
                           done=done if done is not None else prior.get("done"),
                           total=total if total is not None else prior.get("total"),
                           task=_text(row.get("task"), 20) or prior.get("task", ""),
                           repeat=_count(row.get("repeat")) if _count(row.get("repeat")) is not None else prior.get("repeat"),
                           research_stage=_text(row.get("research_stage"), 160) or prior.get("research_stage", ""),
                           artifacts=verified if verified is not None else prior.get("artifacts", 0),
                           downloaded_files=downloaded if downloaded is not None else prior.get("downloaded_files"),
                           available_files=available if available is not None else prior.get("available_files"),
                           backup_complete=artifacts.get("backup_complete") is True or prior.get("backup_complete", False))
                if identity not in order:
                    order.append(identity)
                if job != semantic["jobs"].get(identity):
                    changed_jobs.append(identity)
                semantic["jobs"][identity] = job
        order = order[-_MAX_JOBS:]
        semantic["jobs"] = {key: semantic["jobs"][key] for key in order}
        progress = snapshot.get("tree_progress", {})
        if isinstance(progress, dict):
            for key, row in list(progress.items())[:_MAX_REVIEWS]:
                if not isinstance(row, dict) or row.get("status") not in _TREE_STATUSES:
                    continue
                review = dict(status=row["status"], note=_text(row.get("note")))
                if review != semantic["reviews"].get(key):
                    changed_reviews.append(key)
                semantic["reviews"][key] = review
        semantic["reviews"] = dict(list(semantic["reviews"].items())[-_MAX_REVIEWS:])
        batch = snapshot.get("batch") or previous.get("batch") or {}
        stage = _text(snapshot.get("stage"), 500) or previous.get("stage", "")
        batch = {key: _text(batch.get(key), 160) for key in ("run_id", "stage")} if isinstance(batch, dict) else {}
        semantic["batch"] = batch
        revision = _digest(semantic)
        changed = revision != previous.get("revision")
        events = list(previous.get("recent_steps", []))
        if changed:
            if batch != old.get("batch", {}) and batch.get("run_id"):
                events.append(dict(id=_digest([revision, stamp, "batch"]), at=stamp,
                                   title="دستهٔ پژوهشی جاری", note=" · ".join(value for value in batch.values() if value),
                                   status="pending"))
            for key in changed_jobs:
                if key not in semantic["jobs"]:
                    continue
                leaf = _leaf(key, semantic["jobs"][key])
                events.append(dict(id=_digest([revision, stamp, "job", key]), at=stamp,
                                   title=leaf["title"], note=leaf["note"], status=leaf["status"]))
            for key in changed_reviews:
                row = semantic["reviews"][key]
                events.append(dict(id=_digest([revision, stamp, "review", key]), at=stamp,
                                   title=_REVIEW_TITLES.get(key, "نتیجهٔ پژوهش " + _text(key, 80)),
                                   note=row["note"], status=row["status"]))
        if snapshot.get("error") or "accounts" not in snapshot:
            observed = previous.get("current_ids", [])
        observed = list(dict.fromkeys(key for key in observed if key in semantic["jobs"]))
        state = dict(schema=_SCHEMA, revision=revision,
                     changed_at=stamp if changed else previous.get("changed_at", stamp),
                     checked_at=stamp, semantic=semantic, order=order, recent_steps=events[-_MAX_EVENTS:],
                     batch=batch, stage=stage, current_ids=observed)
        leaves = [_leaf(key, semantic["jobs"][key]) for key in order]
        current_jobs = [semantic["jobs"][key] for key in observed]
        active = sum(_tree_status(job["status"]) == "running" for job in current_jobs)
        pending = sum(_tree_status(job["status"]) == "pending" for job in current_jobs)
        failed = sum(_tree_status(job["status"]) == "failed" for job in current_jobs)
        status = "running" if active else "pending" if pending else "failed" if failed else "control"
        note = " · ".join(value for value in (stage, batch.get("run_id"), batch.get("stage")) if value)
        completed = sum(job["done"] or 0 for job in current_jobs)
        total = sum(job["total"] or 0 for job in current_jobs)
        next_step = ("گام بعد: حفظ خروجی و بررسی مستقل علمی" if any(job["status"] == "COMPLETE" for job in current_jobs)
                     else "گام بعد: بررسی خطای اجرا" if failed and not active
                     else "گام بعد: ادامهٔ محاسبه" if active else "گام بعد: انتظار برای شروع اجرا")
        current_title = ("هدف ۳۸ · آزمون جفت‌شدهٔ بازگشت ونگ" if batch.get("stage") == "goal38_paired_recurrence_R3"
                         else "اجرای پژوهش جاری")
        result = dict(schema=_SCHEMA, revision=revision, changed_at=state["changed_at"], checked_at=stamp,
                      branches=[dict(id="current-runs", title="اجرای پژوهش جاری", note=note, leaves=leaves)],
                      recent_steps=deepcopy(state["recent_steps"]),
                      current=dict(title=current_title, status=status,
                                   note=f"بسته‌های کامل: {completed}/{total} · در حال اجرا: {active} · در انتظار: {pending} · نیازمند بررسی خطا: {failed} · {next_step}"),
                      read_errors=read_errors)
        for leaf in leaves:
            job = semantic["jobs"][leaf["id"]]
            observation = observations.get(leaf["id"], {})
            confirmed = observation.get("status") in _RUNNING
            leaf["activity"] = dict(state="running" if confirmed else "unconfirmed" if job["status"] in _RUNNING else "inactive",
                phase=_PHASES.get(job["phase"], job["phase"]) or "اجرای محاسبه",
                checked_at=observation.get("checked_at"))
        monitor = snapshot.get("monitor") or {}
        age_activity(result, stamp, unavailable=bool(snapshot.get("error") or monitor.get("state") in {"error", "stale"}))
        self._state = state
        try:
            self._save(state)
        except (OSError, TypeError, ValueError) as exc:
            result["persistence_error"] = type(exc).__name__
        return result
