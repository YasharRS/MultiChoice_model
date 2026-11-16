"""Display the current paired Wang search from its local controller snapshot."""

from datetime import datetime, timezone
from hashlib import sha256
import json
import math


STAGE = "هدف ۵۰ · برازش پارامترهای ونگ با BoTorch"
TASKS = {"3class": "t11 سه‌کلاسه", "4class": "W0 چهارکلاسه"}
RUN = "continuous_wang_20261116_v50"


def snapshot(path, scope, *, byte_limit=1024 * 1024):
    try:
        if not path.resolve().is_relative_to(scope):
            return {}, None, None
        with path.open("rb") as stream:
            content = stream.read(byte_limit + 1)
        if len(content) > byte_limit:
            return {}, None, None
        status = json.loads(content)
        stamp = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
    except (OSError, ValueError):
        return {}, None, None
    return (status, stamp, sha256(content).hexdigest()) if isinstance(status, dict) else ({}, None, None)


def pinned_run(folder, task, digest, work, observation):
    pin, _, _ = snapshot(folder / task / 'exact_saved_run.json', work)
    ref, owner = pin.get('ref'), pin.get('owner')
    expected = observation.get('requested_ref') or observation.get('ref')
    if (pin.get('task') == task and pin.get('handoff', {}).get('sha256') == digest
            and type(pin.get('version')) is int and pin['version'] > 0 and pin.get('private_gpu') is True
            and isinstance(ref, str) and '/' in ref and ref.split('/')[0] == owner
            and (expected is None or ref == expected) and owner == observation.get('owner', owner)):
        return pin
    return {}


def backup_progress(folder, task, pin, work, now):
    path = folder / task / 'artifact_inventory' / f'hosted-{task}.json'
    data, stamp, _ = snapshot(path, work, byte_limit=16 * 1024 * 1024)
    if (data.get('schema') != 'vision_artifact_inventory_v1' or data.get('job') != f'hosted-{task}'
            or data.get('ref') != pin['ref'] or data.get('account') != pin['owner']
            or data.get('version_number') != pin['version'] or data.get('listing_stale') is not False
            or stamp is None or not -2 <= (now-stamp).total_seconds() <= 180):
        return None
    downloaded, total = data.get('downloaded_files'), data.get('available_files')
    if type(downloaded) is not int or type(total) is not int or not 0 <= downloaded <= total or total == 0:
        return None
    return downloaded, total, data.get('backup_complete') is True and downloaded == total


def hosted_rows(root, work, now):
    registration, _, _ = snapshot(root / "research" / "CONTINUOUS_WANG_HOSTED_HANDOFF_20261116.json", root)
    if registration.get("schema") != "continuous_wang_hosted_handoff_registration_v1":
        return []
    handoff = registration.get("handoff", {})
    manifest, prepared_at, actual = snapshot(work / handoff.get("path_relative_to_work", ""), work)
    if not actual or actual != handoff.get("sha256") or not manifest.get("tasks"):
        return []
    watcher, observed_at, active_folder = {}, None, None
    for folder in sorted((work / RUN).glob("hosted_watch_[0-9][0-9]"), reverse=True):
        observed, stamp, _ = snapshot(folder / "status.json", work)
        if (observed.get("schema") == "continuous_wang_hosted_watch_v1"
                and observed.get("handoff", {}).get("sha256") == actual):
            watcher, observed_at, active_folder = observed, stamp, folder
            break
        if not observed and any(pinned_run(folder, task, actual, work, {}) for task in TASKS):
            active_folder = folder
            break
    observations = watcher.get("tasks", {})
    reviewed_tasks = {}
    for path in (root / "research").glob("CONTINUOUS_WANG_HOSTED_V*_REVIEW_*.json"):
        review, _, _ = snapshot(path, root)
        if review.get("schema") not in ("continuous_wang_hosted_v2_saved_snapshot_review_v1",
                                       "continuous_wang_hosted_saved_snapshot_review_v1"):
            continue
        for task, row in review.get("tasks", {}).items():
            if type(row.get("version")) is int and row["version"] > reviewed_tasks.get(task, {}).get("version", 0):
                reviewed_tasks[task] = row
    account_fields = {"3class": "t11_account", "4class": "W0_account"}
    fresh_observation = observed_at is not None and -2 <= (now - observed_at).total_seconds() <= 180
    rows = []
    for task, title in TASKS.items():
        observation = observations.get(task, {})
        pin = pinned_run(active_folder, task, actual, work, observation) if active_folder else {}
        account = (pin.get('owner') or observation.get("owner")
                   or registration.get("execution", {}).get(account_fields[task], ""))
        state = observation.get("status")
        phase = "بسته آمادهٔ اجرا · منتظر نسخهٔ خصوصی ذخیره‌شده"
        if state == "awaiting_new_saved_version":
            phase = "نسخهٔ قبلی محفوظ است · منتظر ذخیرهٔ نسخهٔ اجرایی بعدی"
        measured = []
        if type(observation.get("version")) is int and observation["version"] > 0:
            if state == "QUEUED":
                phase = "نسخهٔ خصوصی تأیید شد · در صف GPU"
            elif state == "RUNNING":
                phase = "کگل اجرای نسخه را گزارش می‌کند · منتظر نمونهٔ GPU"
                if observation.get("gpu_samples"):
                    phase = ("نمونهٔ تازهٔ GPU در لاگ ثبت شد" if observation.get("gpu_fresh") is True
                             else "نمونهٔ قبلی GPU در لاگ ثبت شده")
            elif state == "COMPLETE":
                phase = f"نسخهٔ {observation['version']} ذخیره شد · بازبینی خروجی نسخه"
            elif state:
                phase = f"وضعیت نسخهٔ خصوصی در کگل {state}"
            measured = [row["J"] for row in observation.get("provisional_scores", [])
                        if type(row.get("J")) in (int, float) and math.isfinite(row["J"])]
            if measured:
                phase += f" · آخرین هزینهٔ موقت {measured[-1]:.4f}"
        if pin and observation.get('version') != pin['version']:
            phase = "نسخهٔ خصوصی جدید شناسایی شد"
        backup = backup_progress(active_folder, task, pin, work, now) if pin else None
        if backup is not None:
            downloaded, total, complete = backup
            backup_label = "پشتیبان کامل" if complete else "دریافت فایل‌ها"
            phase += f" · نسخهٔ {pin['version']} {backup_label} {downloaded}/{total}"
        previous = reviewed_tasks.get(task, {})
        tracked_ref = pin.get('ref') or observation.get("ref") or observation.get("requested_ref")
        if tracked_ref and previous.get("ref") == tracked_ref:
            is_current_review = state == "COMPLETE" and previous.get("version") == observation.get("version")
            if is_current_review:
                phase = (f"نسخهٔ {previous['version']} بازبینی مستقل شد"
                         + (f" · پشتیبان کامل {backup[0]}/{backup[1]}" if backup is not None and backup[2] else ""))
            scores = previous.get("attempts", {}).get("R1", {}).get("costs", [])
            costs = [s["J"] for s in scores if type(s.get("J")) in (int, float) and math.isfinite(s["J"])]
            if costs and type(previous.get("version")) is int:
                if is_current_review:
                    phase += f" · بهترین هزینهٔ تک‌تکراری {min(costs):.4f}"
                else:
                    phase += f" · نسخهٔ {previous['version']} بازبینی شد، بهترین هزینهٔ تک‌تکراری {min(costs):.4f}"
        stamp = observed_at or prepared_at
        if stamp and observed_at and (now - stamp).total_seconds() > 180:
            phase += " · آخرین وضعیت ذخیره‌شده"
        rows.append(dict(task=task, title=title + " · " + account, stage=phase,
                         status="running" if state == "RUNNING" and fresh_observation else "pending",
                         measured_at=stamp.isoformat() if stamp else None, attempts_complete=len(measured)))
    return rows


def local_fit_rows(root, now):
    root = root.resolve()
    work = (root.parent / "work").resolve()
    status, stamp, _ = snapshot(work / RUN / "controller" / "status.json", work)
    tasks = status.get("tasks") if status.get("schema") == "continuous_wang_controller_v1" else None
    if rows := hosted_rows(root, work, now):
        if isinstance(tasks, dict):
            for row in rows:
                legacy = tasks.get(row["task"], {})
                if not isinstance(legacy, dict) or not isinstance(legacy.get("jobs"), list):
                    continue
                jobs = [job for job in legacy["jobs"] if isinstance(job, dict)]
                verified = sum(job.get("status") == "R1_cost_received" for job in jobs)
                rejected = sum(job.get("status") == "native_controls_infeasible" for job in jobs)
                if verified or rejected:
                    row["stage"] += f" · دور قبلی: {verified} امتیاز تأییدشده، {rejected} رد در کنترل پاسخ‌دهی"
        return rows
    if not isinstance(tasks, dict):
        return []
    fresh = 0 <= (now - stamp).total_seconds() <= 180
    rows = []
    for task, title in TASKS.items():
        value = tasks.get(task)
        if not isinstance(value, dict):
            continue
        measured = value.get("measured_R1_count")
        pending = value.get("pending_R1_count")
        jobs = value.get("jobs")
        if not (type(measured) is int and measured >= 0 and type(pending) is int and pending >= 0
                and isinstance(jobs, list) and all(isinstance(job, dict) for job in jobs)):
            continue
        scored = sum(job.get("status") == "R1_cost_received" for job in jobs)
        if scored > measured:
            continue
        queue = sum(job.get("kaggle") in ("QUEUED", "PENDING", "SUBMITTED") for job in jobs)
        newest = value.get("latest_R1_J")
        best = value.get("best_measured_R1_J")
        counts = f"{scored} هزینهٔ تازه · {measured - scored} آرشیوی · {pending} در انتظار نتیجه"
        if queue:
            counts += f" · {queue} در صف GPU"
        if type(best) in (int, float) and math.isfinite(best):
            counts += f" · کمترین J در R1 برابر {best:.4f}"
        if scored and type(newest) in (int, float) and math.isfinite(newest):
            counts += f" · آخرین J برابر {newest:.4f}"
        confirmation = value.get("confirmation")
        accepted = isinstance(confirmation, dict) and confirmation.get("scientific_acceptance") is True
        context = "آخرین ثبت کنترلر BoTorch" if fresh else "آخرین ثبت ذخیره‌شدهٔ کنترلر BoTorch"
        rows.append(dict(task=task, title=title + " · BoTorch", stage=counts, context=context,
                         status="verified" if accepted else "pending", measured_at=stamp.isoformat(),
                         attempts_complete=scored))
    return rows
