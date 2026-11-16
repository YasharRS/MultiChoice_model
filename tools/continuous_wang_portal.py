"""Display the current paired Wang search from its local controller snapshot."""

from datetime import datetime, timezone
import json
import math


STAGE = "هدف ۵۰ · برازش پارامترهای ونگ با BoTorch"
TASKS = {"3class": "t11 سه‌کلاسه", "4class": "W0 چهارکلاسه"}


def local_fit_rows(root, now):
    root = root.resolve()
    work = (root.parent / "work").resolve()
    path = work / "continuous_wang_20261116_v50" / "controller" / "status.json"
    if not path.resolve().is_relative_to(work):
        return []
    try:
        with path.open("rb") as stream:
            content = stream.read(1024 * 1024 + 1)
        if len(content) > 1024 * 1024:
            return []
        status = json.loads(content)
        stamp = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
    except (OSError, ValueError):
        return []
    if not isinstance(status, dict) or status.get("schema") != "continuous_wang_controller_v1":
        return []
    tasks = status.get("tasks")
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
