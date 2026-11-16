"""Read the current experiment controllers for the local research portal."""

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

from tools import watch_research


_TASKS = {"3class": "سه‌کلاسه", "4class": "چهارکلاسه"}
_REPRESENTATIONS = {"pooled": "جمعیتی", "neuron": "تک‌نورونی"}
_FULL_DATA_PHASES = {
    "waiting for held evaluation": "در انتظار ارزیابی اشیای کنارگذاشته‌شده",
    "full-data refit": "برازش مجدد کل داده",
    "complete": "برازش کل داده تکمیل شد",
}
_FRESH_SECONDS = 180


def _document(path):
    try:
        with path.open("rb") as stream:
            payload = stream.read(1024 * 1024 + 1)
        if len(payload) > 1024 * 1024:
            return {}, None
        value = json.loads(payload)
        return (value, sha256(payload).hexdigest()) if isinstance(value, dict) else ({}, None)
    except (OSError, ValueError):
        return {}, None


def _timestamp(path):
    try:
        return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
    except OSError:
        return None


def _local_state(path):
    value, _ = _document(path)
    measured = _timestamp(path)
    return value, measured


def _recent(measured, now):
    return measured is not None and 0 <= (now - measured).total_seconds() <= _FRESH_SECONDS


def _local_row(task, status, stage, measured_at, **counts):
    return dict(
        task=task, status=status, stage=stage, context="CLI محلی · آخرین وضعیت ثبت‌شده",
        measured_at=measured_at.isoformat() if measured_at else None, **counts,
    )


def local_activity(root):
    """Return display-ready observations from the project's known local CLI state files."""
    root = Path(root)
    work_dirs = {
        root.parent / "work",
        root.parent.parent / "Multi alternative decision making project" / "work",
    }
    now = datetime.now(timezone.utc)
    rows = []
    candidates = [
        path for work in work_dirs for path in work.glob("joint_conv3_wang_*/status.json")
        if not path.is_symlink()
    ]
    observations = []
    for path in candidates:
        value, measured = _local_state(path)
        if value.get("schema") == "joint_conv3_wang_objects_v1" and measured:
            observations.append((measured, path, value))
    if observations:
        measured, path, value = max(observations, key=lambda item: item[0])
        task_state = value.get("tasks", {})
        held_ready = value.get("held_ready", {})
        if isinstance(task_state, dict) and isinstance(held_ready, dict):
            for task, label in _TASKS.items():
                counts = task_state.get(task, {})
                if not isinstance(counts, dict):
                    continue
                for representation, name in _REPRESENTATIONS.items():
                    state = counts.get(representation, {})
                    if not isinstance(state, dict):
                        continue
                    locked, scheduled = state.get("locked_folds"), state.get("scheduled_folds")
                    held = held_ready.get(f"{task}/{representation}", 0)
                    if all(type(number) is int and 0 <= number <= 5 for number in (locked, scheduled, held)):
                        verified = value.get("finished") is True or held == 5
                        status = "verified" if verified else "running" if _recent(measured, now) else "pending"
                        rows.append(_local_row(
                            task, status,
                            f"برازش با تفکیک هویت شیء · {label} {name} · {locked}/{scheduled} بخش قفل‌شده · {held} بخش ارزیابی‌شده",
                            measured, attempts_complete=held,
                        ))
                    elif state.get("status") == "awaiting exact neuron extraction":
                        rows.append(_local_row(task, "pending", f"{label} {name} · در انتظار استخراج دقیق نورون‌ها", measured))

        full, updated = _local_state(path.with_name("full_data_status.json"))
        phase = full.get("phase")
        if isinstance(phase, str) and phase in _FULL_DATA_PHASES:
            status = "verified" if full.get("finished") is True else (
                "running" if phase == "full-data refit" and _recent(updated, now) else "pending"
            )
            rows.append(_local_row("", status, _FULL_DATA_PHASES[phase], updated))

    local_sources = {
        "rstdp_v5_wang_fit": ("ونگ با ورودی R‑STDP v5", {
            "sobol32": "غربال اولیه", "refine12": "غربال متمرکز", "complete": "پایان ثبت‌شده",
        }),
        "selective_conv3_wang_qualified": ("ورودی گزینشی STDP", {
            "visual_full_fit_pending": "در انتظار برازش کامل", "complete": "پایان ثبت‌شده",
        }),
    }
    for directory, (name, phases) in local_sources.items():
        for work in work_dirs:
            value, measured = _local_state(work / directory / "status.json")
            if not value:
                continue
            for task, label in _TASKS.items():
                phase = value.get(task)
                if isinstance(phase, str) and phase in phases:
                    status = "verified" if phase == "complete" else (
                        "running" if phase in {"sobol32", "refine12"} and _recent(measured, now) else "pending"
                    )
                    rows.append(_local_row(task, status, f"{name} · {label} · {phases[phase]}", measured))
            break
    return rows


def registered_activity(root):
    """Return exact Kaggle entries verified against local controller and server receipts."""
    root = Path(root).resolve()
    work = root.parent / "work/kaggle_parallel_vision"
    dist = root / "dist/kaggle_parallel_vision"
    entries = []
    for path in sorted(work.glob("t11-confidence-r10-*/t11_confidence_r10_controller.json"), reverse=True):
        directory = path.parent.resolve()
        run_id = directory.name
        if directory.parent != work.resolve() or path.is_symlink():
            continue
        manifest_path = (dist / run_id / "jobs_manifest.json").resolve()
        state_path = (directory / "deployment.json").resolve()
        audit_path = (directory / "server_submission_validation_01.json").resolve()
        if (manifest_path.parent != dist.resolve() / run_id
                or state_path.parent != directory or audit_path.parent != directory):
            continue
        controller, _ = _document(path)
        if controller.get("schema") != "t11_confidence_r10_controller_v1":
            continue
        manifest, manifest_hash = _document(manifest_path)
        state, _ = _document(state_path)
        audit, audit_hash = _document(audit_path)
        if (not manifest_hash or not audit_hash
                or controller.get("jobs_manifest") != {"path": str(manifest_path), "sha256": manifest_hash}
                or controller.get("official_server_audit") != {"path": str(audit_path), "sha256": audit_hash}
                or manifest.get("run_id") != run_id or manifest.get("stage") != "t11_confidence_r10"
                or state.get("jobs_manifest") != str(manifest_path)
                or audit.get("status") != "verified" or audit.get("jobs_manifest_sha256") != manifest_hash):
            continue
        try:
            entry, = watch_research.explicit_entries(manifest_path, state_path, watch_research.research_round_id(manifest))
            proof, = audit["jobs"]
            ref = controller["ref"]
            job, saved = entry["job"], entry["saved"]
            if (job.get("tasks") != ["3class"]
                    or ref != job["kernel_slug"] or ref.split("/", 1)[0] != job["account"]
                    or ref != proof["ref"] or proof["is_private"] is not True or proof["enable_gpu"] is not True
                    or type(controller["expected_version"]) is not int or controller["expected_version"] != 1
                    or type(proof["version"]) is not int or proof["version"] != 1
                    or type(saved["version_number"]) is not int or saved["version_number"] != 1
                    or not saved["source_fingerprint"] or saved["source_fingerprint"] != proof["source_fingerprint"]):
                continue
        except (KeyError, OSError, TypeError, ValueError):
            continue
        entry["activity_label"] = "کنترل اطمینان t11 · سه‌کلاسه · تکرارهای واقعی ونگ"
        entries.append(entry)
    return entries + _registered_final_wang(work)


def _registered_final_wang(work):
    """Recognize current R1 manifests kept alongside their deployments in work."""
    entries = []
    for receipt in sorted(work.glob("final-wang-*/final_wang_controller.json"), reverse=True):
        directory = receipt.parent.resolve()
        if directory.parent != work.resolve() or receipt.is_symlink():
            continue
        manifest_path = directory / "jobs_manifest.json"
        state_path = directory / "deployment.json"
        audit_path = directory / "server_submission_validation_01.json"
        prep_path = directory / "preparation.json"
        if any(path.is_symlink() or path.resolve().parent != directory
               for path in (manifest_path, state_path, audit_path, prep_path)):
            continue
        controller, _ = _document(receipt)
        manifest, manifest_hash = _document(manifest_path)
        prep, prep_hash = _document(prep_path)
        audit, audit_hash = _document(audit_path)
        state, _ = _document(state_path)
        manifest_binding = {"path": str(manifest_path), "sha256": manifest_hash}
        if (controller.get("schema") != "t11_confidence_r10_controller_v1"
                or controller.get("submission_intent") is not True
                or not all((manifest_hash, audit_hash, prep_hash))
                or manifest.get("stage") != "final_wang_full_corpus_paired_R0"
                or manifest.get("run_id") != directory.name
                or prep.get("schema") != "final_wang_candidates_preparation_v1"
                or prep.get("run_id") != directory.name or prep.get("jobs_manifest") != manifest_binding
                or controller.get("preparation") != {"path": str(prep_path), "sha256": prep_hash}
                or controller.get("jobs_manifest") != manifest_binding or state.get("jobs_manifest") != str(manifest_path)
                or controller.get("official_server_audit") != {"path": str(audit_path), "sha256": audit_hash}
                or audit.get("status") != "verified" or audit.get("jobs_manifest_sha256") != manifest_hash):
            continue
        try:
            entry, = watch_research.explicit_entries(manifest_path, state_path, watch_research.research_round_id(manifest))
            proof, = audit["jobs"]
            job, saved = entry["job"], entry["saved"]
            task, = job["tasks"]
            ref = controller["ref"]
            if (task not in _TASKS
                    or job.get("operation") != "Wang_parameter_candidate_R0"
                    or job.get("native_plan", {}).get("coverage", {}).get("repeat_ids") != [0]
                    or job.get("raw_human_records_included") is not False
                    or ref != job["kernel_slug"] or ref.split("/", 1)[0] != job["account"]
                    or ref != proof["ref"] or proof["requested_machine"] != "NvidiaTeslaT4"
                    or proof["is_private"] is not True or proof["enable_gpu"] is not True
                    or type(controller["expected_version"]) is not int or controller["expected_version"] != 1
                    or type(proof["version"]) is not int or proof["version"] != 1
                    or type(saved["version_number"]) is not int or saved["version_number"] != 1
                    or not saved["source_fingerprint"] or saved["source_fingerprint"] != proof["source_fingerprint"]):
                continue
        except (KeyError, OSError, TypeError, ValueError):
            continue
        entry["activity_label"] = f"برازش پارامترهای ونگ · {_TASKS[task]} · R1"
        entries.append(entry)
    return entries
