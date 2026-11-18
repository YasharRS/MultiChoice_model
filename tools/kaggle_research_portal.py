"""Loopback research portal with one read-only Kaggle refresh worker."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from hmac import compare_digest
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import mimetypes
from pathlib import Path
import re
import threading
import time
from urllib.parse import parse_qs, unquote, urlsplit

from tools.kaggle_portal_oauth import CALLBACK, STATE_LIFETIME, OAuthError, PortalOAuth
from tools.kaggle_parallel_vision import TERMINAL, registered_profiles, safe_message, state_lock, write_json
from tools import research_dashboard as dashboard
from tools import watch_research
from tools.watch_kaggle_vision import SnapshotMemory

ROOT = Path(__file__).resolve().parents[1]
ACCOUNTS = dashboard.GOAL36_ACCOUNTS
ASSETS = frozenset({
    "index.html", "tree.js", "live.js", "live.css",
    "3class_best_fit_by_class.svg", "4class_best_fit_by_class.svg",
    "goal38_k3_class_noise.svg", "goal38_k4_class_noise.svg",
})
PROFILES = {account: "personal" if account == "yasharrshahir" else account for account in ACCOUNTS}
PROFILE_OWNERS = {profile: account for account, profile in PROFILES.items()}
TREE_KEYS = ("K4", "K4_controls", "K3", "K3_oracle", "K3_direction_radial", "K4_oracle", "joint_K3", "joint_K4")
TREE_STATUSES = {"best", "promising", "failed", "control", "pending", "running", "untested"}
TREE_FIGURES = {"K3": "./goal38_k3_class_noise.svg", "K4": "./goal38_k4_class_noise.svg"}
GOAL47_CLI_REFRESH_SECONDS = 120
GOAL47_LIVE_LOG_AGE_SECONDS = 60
CLI_QUOTA_RETRY_SECONDS = 300
DISCOVERY_INTERVAL = 60
DISCOVERY_WINDOW = 48 * 3600
RATE_LIMITED_ACCOUNT = "yasharrshahir"
STATUS_RETRY_FALLBACK_SECONDS = 180
PROJECT_RUN = re.compile(r"wang-(?:t11-|jfit-|jc3-|goal\d+[-_])")
ORACLE_PREPARATION = "goal38_K3_image_oracle_notebook_preparation_v1"
ORACLE_CONTROLLER = "goal38_K3_image_oracle_controller_v1"
ORACLE_PREPARATIONS = {"3class": ORACLE_PREPARATION, "4class": "goal38_K4_image_oracle_notebook_preparation_v1"}
ORACLE_CONTROLLERS = {"3class": ORACLE_CONTROLLER, "4class": "goal38_K4_image_oracle_controller_v1"}
CONSTRAINED_PHASES = {
    "checking_exact_state": "چهارکلاسه · بررسی وضعیت اجرای جفت‌شده",
    "private_source_upload": "چهارکلاسه · بارگذاری بستهٔ خصوصی آزمون اتصال",
    "submitting_once": "چهارکلاسه · ارسال آزمون اتصال به کگل",
    "monitoring_exact_version": "چهارکلاسه · اجرای جفت‌شدهٔ اتصال روی ونگ",
    "native_artifacts_preserved": "چهارکلاسه · خروجی آزمون اتصال ذخیره شد",
    "technical_failure_preserved": "چهارکلاسه · خروجی‌های اجرای ناموفق ذخیره شد",
    "needs_reconciliation": "چهارکلاسه · بازبینی وضعیت آزمون اتصال",
    "storage_required_before_submission": "چهارکلاسه · فضای دریافت کافی نیست",
}
COMPOSITION_PHASES = {
    "private_source_upload": "چهارکلاسه · آماده‌سازی ورودی خصوصی",
    "submitting_once": "چهارکلاسه · ارسال دو پایلوت به کگل",
    "monitoring_exact_versions": "چهارکلاسه · پیگیری دو نسخهٔ دقیق",
    "native_bank_verified": "چهارکلاسه · خروجی مدار تأیید شد",
    "technical_failure_preserved": "چهارکلاسه · خطای اجرا ثبت و حفظ شد",
    "needs_cause_review": "چهارکلاسه · نیاز به بررسی خطا",
    "storage_required_before_submission": "چهارکلاسه · فضای دریافت کافی نیست",
    "observation_watchdog_preserved_remote_work": "چهارکلاسه · بازبینی وضعیت اجرا لازم است",
}


def utcnow():
    return datetime.now(timezone.utc)


def _stamp(value):
    return value.isoformat() if isinstance(value, datetime) else value


def _text(value, limit=500):
    message = safe_message(str(value or ""), max_length=limit)
    return re.sub(r"[A-Za-z]:[\\/][^\s\"'<>]+", "[local path omitted]", message)


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if math.isfinite(value) else None


def _ref(value, account):
    return value if isinstance(value, str) and re.fullmatch(re.escape(account) + r"/[A-Za-z0-9_-]+", value) else None


def _quota(value):
    return dict(status=_text(value.get("status", "unavailable")),
                checked_at=_stamp(value.get("checked_at")),
                total_hours=_number(value.get("total_hours")),
                used_hours=_number(value.get("used_hours")),
                remaining_hours=_number(value.get("remaining_hours")),
                error=_text(value.get("error")), source=_text(value.get("source")))


def _public_tree_progress(value):
    progress = value.get("tree_progress", {})
    if not isinstance(progress, dict):
        return {}
    result = {}
    for key in TREE_KEYS:
        row = progress.get(key, {})
        if not isinstance(row, dict) or row.get("status") not in TREE_STATUSES:
            continue
        result[key] = dict(status=row["status"], note=_text(row.get("note"), 420))
        if key in TREE_FIGURES and row.get("fitFigure") == TREE_FIGURES[key]:
            result[key]["fitFigure"] = TREE_FIGURES[key]
    return result


def _batch_breakdown(row, batches, ref, version):
    """Export only explicit counts from the same job/version/progress sample."""
    for sample in (row.get("native_progress"), row.get("progress")):
        if not isinstance(sample, dict) or not batches:
            continue
        if (sample.get("ref", ref) != ref or type(sample.get("version_number", version)) is not int
                or sample.get("version_number", version) != version
                or sample.get("batches_done") != batches["done"] or sample.get("batches_total") != batches["total"]):
            continue
        counts = {key: sample[key] for key in ("cached_data_batches", "fresh_data_batches_done") if key in sample}
        if not counts or any(type(n) is not int or not 0 <= n <= batches["done"] for n in counts.values()):
            continue
        if len(counts) == 2 and sum(counts.values()) != batches["done"]:
            continue
        return counts
    return {}


def public_snapshot(value, quotas, cli_statuses, now=None, *, account_names=ACCOUNTS):
    """Project only display fields. Never serialize manifests or deployment state."""
    now = now or utcnow()
    from tools.continuous_wang_portal import STAGE, local_fit_rows

    fit_rows = local_fit_rows(ROOT, now)
    if fit_rows:
        value = value | {"active_goal_stage": STAGE, "portal_local": fit_rows + value.get("portal_local", [])}
    accounts = {account: dict(account=account, role="compute", quota=_quota(quotas.get(account, {})), jobs=[])
                for account in account_names}
    for row in value.get("rows", []):
        account = row.get("account")
        if account not in accounts or row.get("status") == "IDLE":
            continue
        spec = row.get("job_spec", {})
        ref = _ref(spec.get("kernel_slug"), account)
        version = row.get("version")
        version = version if type(version) is int and version > 0 else None
        latest_only = bool(ref and row.get("latest_only"))
        status = _text(row.get("status", "UNKNOWN"), 50)
        gpu = row.get("gpu") or {}
        measured = dashboard.timestamp(gpu.get("measured_at"))
        age = (now - measured).total_seconds() if measured else None
        identity_matches = bool(ref and version and gpu.get("ref", ref) == ref
                                and gpu.get("version", gpu.get("version_number", version)) == version)
        fresh = bool(identity_matches and status == "RUNNING" and row.get("gpu_fresh")
                     and age is not None and 0 <= age <= 90)
        devices = []
        if identity_matches:
            for device in gpu.get("gpus", []):
                devices.append({key: _text(device.get(key)) if key == "name" else _number(device.get(key))
                                for key in ("index", "name", "utilization_percent", "memory_used_bytes", "memory_total_bytes")})
        progress = dashboard.progress(row) if version else None
        batches = ({key: progress.get(key) for key in ("done", "total", "percent", "source")}
                   if progress else None)
        if batches:
            batches.update(_batch_breakdown(row, batches, ref, version))
        artifacts = row.get("artifact_details") or {}
        cli = cli_statuses.get(ref) if version or latest_only else None
        logs = row.get("all_lines") or row.get("lines") or []
        job = dict(id=_text(row.get("job"), 160), ref=ref, version=version,
                   status=status, checked_at=_stamp(row.get("checked_at")),
                   source=_text(row.get("source_label") or ("Kaggle CLI + exact-version API" if version else "local preparation")),
                   url="https://www.kaggle.com/code/" + ref if ref and (version or latest_only) else None,
                   latest_only=latest_only,
                   phase=_text(row.get("progress", {}).get("phase")),
                   stage=_text(row.get("stage_line") or row.get("role"), 850),
                   batches=batches, gpu=dict(fresh=fresh, age_seconds=age,
                       measured_at=_stamp(gpu.get("measured_at")) if identity_matches else None, devices=devices),
                   artifacts=dict(verified_files=_number(artifacts.get("verified_files")), bytes=_number(artifacts.get("bytes"))),
                   logs=[_text(line, 700) for line in logs[-12:]],
                   error=_text(row.get("error", {}).get("message") if isinstance(row.get("error"), dict) else row.get("error")))
        job["cli"] = (dict(status=_text(cli.get("latest_status") or "READ_ERROR", 50), scope="latest",
                           checked_at=_stamp(cli.get("checked_at")), error=_text(cli.get("error"))) if cli else None)
        accounts[account]["jobs"].append(job)
    local = [{key: _text(row.get(key)) if key not in ("attempts_complete", "charged_process_seconds", "inner_fold", "mixing")
              else _number(row.get(key))
              for key in ("task", "status", "stage", "context", "attempts_complete", "charged_process_seconds",
                          "inner_fold", "mixing", "measured_at", "source", "title")}
             for row in value.get("portal_local", [])]
    return dict(schema="local_kaggle_research_portal_v1", updated_at=_stamp(value.get("updated_at", now)),
                stage=_text(value.get("active_goal_stage"), 1200), accounts=list(accounts.values()), local=local,
                tree_progress=_public_tree_progress(value))


def _goal38_active_preparation(root, execution):
    fallback = execution.get("active_native_preparation"), None
    queue = execution.get("native_dispatch_queue")
    if not isinstance(queue, dict):
        return fallback
    registration = queue.get("registration")
    if not isinstance(registration, dict):
        return fallback
    registration_path = dashboard.managed(registration.get("path"), root)
    journal_path = dashboard.managed(queue.get("journal_path"), root)
    if registration_path is None or journal_path is None:
        return fallback
    try:
        payload = registration_path.read_bytes()
        if sha256(payload).hexdigest() != registration.get("sha256"):
            return fallback
        plan = json.loads(payload)
    except (OSError, ValueError):
        return fallback
    if not isinstance(plan, dict):
        return fallback
    output = dashboard.managed(plan.get("output"), root)
    packages = plan.get("packages")
    order = ["4class", "3class"]
    if (plan.get("schema") != "goal38_sequential_native_registration_v1"
            or not execution.get("goal") or plan.get("goal") != execution["goal"]
            or plan.get("order") != order or queue.get("order") != order
            or not isinstance(packages, dict) or set(packages) != set(order)
            or packages != execution.get("native_preparations")
            or output is None or journal_path != output / "queue.json"):
        return fallback
    journal = dashboard.read_json(journal_path)
    if (not isinstance(journal, dict) or journal.get("schema") != "goal38_sequential_native_execution_v1"
            or journal.get("registration") != registration or journal.get("active_task") not in order):
        return fallback
    task = journal["active_task"]
    active = packages[task]
    if not isinstance(active, dict) or journal.get("active_preparation", active) != active:
        return fallback
    path = dashboard.managed(active.get("path"), root)
    if path is None:
        return fallback
    try:
        payload = path.read_bytes()
        if sha256(payload).hexdigest() != active.get("sha256"):
            return fallback
        preparation = json.loads(payload)
    except (OSError, ValueError):
        return fallback
    if (not isinstance(preparation, dict) or preparation.get("schema") != "goal38_descriptive_native_preparation_v1"
            or preparation.get("task") != task):
        return fallback
    return active, task


def _bound_work_payload(root, reference, *, jobs_manifest=False):
    if not isinstance(reference, dict):
        return None
    path = dashboard.managed(reference.get("path"), root)
    try:
        if path is None and jobs_manifest:
            candidate = Path(reference["path"]).resolve()
            if candidate.is_relative_to((Path(root) / "dist/kaggle_parallel_vision").resolve()):
                path = candidate
        if path is not None:
            payload = path.read_bytes()
            if sha256(payload).hexdigest() == reference.get("sha256"):
                return payload
    except (KeyError, OSError, TypeError, ValueError):
        pass
    return None


def _bound_work_document(root, reference, *, jobs_manifest=False):
    payload = _bound_work_payload(root, reference, jobs_manifest=jobs_manifest)
    try:
        value = json.loads(payload) if payload is not None else None
        return value if isinstance(value, dict) else {}
    except ValueError:
        return {}


def _goal38_oracle_review(root, oracle, package, task):
    review = _bound_work_document(root, oracle.get("independent_package_validation"))
    if review.get("preparation") != oracle.get("preparation"):
        return False
    if task == "3class":
        return (review.get("schema") == "goal38_K3_image_oracle_offline_package_verification_v1"
                and review.get("status") == "verified_prepared_not_submitted" and review.get("candidate_paths") == 60)
    return (review.get("schema") == "goal38_K4_image_oracle_package_validation_v1"
            and review.get("status") == "verified_offline_not_submitted" and review.get("isolated_zip_import") is True
            and review.get("raw_human_data_included") is False and package.get("native_paths_planned") == 80)


def _goal38_oracle_submission(root, execution, task="3class"):
    """Admit only the locally reviewed, officially verified v1 to the existing refresh."""
    oracle = execution.get(f"K{task[0]}_input_oracle_package", {})
    registration = oracle.get("preparation")
    package = _bound_work_document(root, registration)
    manifest_binding = package.get("jobs_manifest", {})
    manifest = _bound_work_document(root, manifest_binding, jobs_manifest=True)
    jobs = manifest.get("jobs", [])
    state_path = dashboard.managed(package.get("state", {}).get("path"), root)
    package_path = dashboard.managed((registration or {}).get("path"), root)
    if task == "3class":
        goal = package.get("goal")
    else:
        score = _bound_work_document(root, oracle.get("descriptive_score_registration"))
        if (score.get("schema") != "goal38_K4_image_oracle_score_registration_v1"
                or score.get("preparation") != registration or score.get("candidate_outcomes_read") is not False):
            return None
        goal = _bound_work_document(root, score.get("full_score_registration")).get("goal")
    if (package.get("schema") != ORACLE_PREPARATIONS[task] or package.get("task") != task
            or not goal or goal != execution.get("goal") or package.get("expected_version") != 1
            or not _goal38_oracle_review(root, oracle, package, task)
            or manifest.get("schema") != "parallel_vision_jobs_v1" or not isinstance(jobs, list) or len(jobs) != 1
            or package_path is None or state_path != package_path.with_name("deployment.json")):
        return None
    job, = jobs
    if not isinstance(job, dict):
        return None
    account = "yasharrs"
    ref = _ref(job.get("kernel_slug"), account)
    state = dashboard.read_json(state_path)
    saved = state.get("jobs", {}).get(job.get("job"), {})
    controller = dashboard.read_json(state_path.with_name("image_oracle_controller.json"))
    official_path = state_path.with_name("server_submission_validation_01.json")
    official = dashboard.read_json(official_path)
    official_jobs = official.get("jobs", [])
    fingerprint = package.get("notebook_source_fingerprint")
    if (not ref or ref != package.get("expected_kernel_ref") or job.get("account") != account
            or job.get("profile") != account or job.get("tasks") != [task]
            or job.get("expected_version_number") != 1 or not fingerprint
            or state.get("run_id") != manifest.get("run_id") or job.get("run_id") != manifest.get("run_id")
            or saved.get("ref") != ref or type(saved.get("version_number")) is not int or saved["version_number"] != 1
            or saved.get("source_fingerprint") != fingerprint
            or controller.get("schema") != ORACLE_CONTROLLERS[task] or controller.get("preparation") != registration
            or controller.get("package_review") != oracle.get("independent_package_validation")
            or controller.get("score_registration") != oracle.get("descriptive_score_registration")
            or controller.get("submission_intent") is not True or controller.get("ref") != ref
            or type(controller.get("version")) is not int or controller["version"] != 1
            or official.get("schema") != "official_private_GPU_exact_submission_review_v1"
            or official.get("status") != "verified" or official.get("jobs_manifest_sha256") != manifest_binding.get("sha256")
            or not isinstance(official_jobs, list) or len(official_jobs) != 1):
        return None
    proof, = official_jobs
    if (not isinstance(proof, dict) or proof.get("ref") != ref or type(proof.get("version")) is not int or proof["version"] != 1
            or proof.get("source_fingerprint") != fingerprint or proof.get("is_private") is not True
            or proof.get("enable_gpu") is not True or proof.get("requested_machine") != "NvidiaTeslaT4"
            or proof.get("requested_docker_image") != job.get("required_docker_image")
            or proof.get("docker_image_pinning_type") != "original"
            or proof.get("required_nvcc_version") != job.get("required_nvcc_version") or job.get("required_nvcc_version") != "12.8.93"):
        return None
    recorded_proof = controller.get("official_server_audit")
    if recorded_proof and (dashboard.managed(recorded_proof.get("path"), root) != official_path
                           or _bound_work_document(root, recorded_proof) != official):
        return None
    return dict(preparation=registration, ref=ref, task=task, remote_status=saved.get("status"),
                controller_status=controller.get("status"))


def _goal38_run_progress(root, preparation, rows, *, oracle_task=None, submission_verified=False):
    package = _bound_work_document(root, preparation)
    manifest = _bound_work_document(root, package.get("jobs_manifest"), jobs_manifest=True)
    state_path = dashboard.managed(package.get("state", {}).get("path"), root)
    jobs = manifest.get("jobs", [])
    schema = ORACLE_PREPARATIONS[oracle_task] if oracle_task else "goal38_descriptive_native_preparation_v1"
    if (package.get("schema") != schema or manifest.get("schema") != "parallel_vision_jobs_v1"
            or state_path is None or len(jobs) != 1):
        return None
    job = jobs[0]
    state = dashboard.read_json(state_path)
    saved = state.get("jobs", {}).get(job.get("job"), {})
    ref = job.get("kernel_slug")
    if (not ref or saved.get("ref") != ref or state.get("run_id") != manifest.get("run_id")):
        return None
    version = saved.get("version_number")
    if version is None and saved.get("status") == "PREPARED_NOT_SUBMITTED":
        return dict(status="pending", note="بسته آماده است؛ نسخه‌ای روی کگل ارسال نشده است.")
    if type(version) is not int or version != 1 or (oracle_task and not submission_verified):
        return None
    live = next((row for row in rows if row.get("version") == version
                 and row.get("job_spec", {}).get("kernel_slug") == ref), {})
    status = live.get("status", saved.get("status"))
    if status in ("RUNNING", "COMPILING"):
        batches = dashboard.progress(live)
        note = "نسخهٔ دقیق ۱ در حال اجراست."
        if oracle_task:
            phase = live.get("progress", {}).get("phase")
            phase_prefix = f"goal38_K{oracle_task[0]}_image_oracle_"
            if phase == "parallel_gpu_validation_and_compile":
                return dict(status="running", note="نسخهٔ دقیق ۱ در مرحلهٔ کامپایل و کنترل اولیهٔ GPU است.")
            if phase == phase_prefix + "packed_neutral_anchor":
                note = "نسخهٔ دقیق ۱ در مرحلهٔ بازپخش مرجع است."
            elif phase == phase_prefix + "coarse_share_R0":
                note = "نسخهٔ دقیق ۱ در مرحلهٔ اجرای ورودی تغییریافته است."
        if batches and type(batches["done"]) is int and type(batches["total"]) is int:
            note += f" {batches['done']} از {batches['total']} دسته ثبت شده است."
        return dict(status="running", note=note)
    if status == "COMPLETE":
        name = "image_oracle_controller.json" if oracle_task else "descriptive_native_controller.json"
        expected = ORACLE_CONTROLLERS[oracle_task] if oracle_task else "goal38_descriptive_native_controller_v1"
        controller = dashboard.read_json(state_path.with_name(name))
        inventory = dashboard.read_json(state_path.parent / "artifact_inventory" / (job["job"] + ".json"))
        terminal = _bound_work_document(root, controller.get("terminal")).get("jobs", {}).get(job["job"], {})
        preserved = (controller.get("schema") == expected and controller.get("preparation") == preparation
                     and terminal.get("ref") == ref and terminal.get("version_number") == 1
                     and terminal.get("status") == "COMPLETE"
                     and controller.get("status") == "native_artifacts_preserved"
                     and inventory.get("ref") == ref and inventory.get("version_number") == 1
                     and inventory.get("session_status") == "COMPLETE" and inventory.get("backup_complete") is True
                     and not inventory.get("listing_stale"))
        if preserved:
            return dict(status="pending", note="خروجی نسخهٔ دقیق ۱ ذخیره شد؛ بررسی مستقل نتیجه باقی است.")
        return dict(status="running", note="اجرای کگل پایان یافته است؛ ذخیره و بررسی خروجی ادامه دارد.")
    if status in ("ERROR", "FAILED", "CANCELLED", "CANCEL_ACKNOWLEDGED"):
        return dict(status="failed", note="نسخهٔ دقیق ۱ با خطای اجرا یا لغو پایان یافت.")
    if status in ("QUEUED", "SUBMITTED", "PENDING"):
        return dict(status="pending", note="نسخهٔ دقیق ۱ ارسال شده و در انتظار آغاز اجراست.")
    return dict(status="pending", note="وضعیت نسخهٔ دقیق ۱ در حال بررسی است.")


def _goal38_oracle_scored(root, oracle, task, count):
    registered = oracle.get("local_postprocess", {})
    journal_path = dashboard.managed(registered.get("journal_path"), root)
    prep_path = dashboard.managed((oracle.get("preparation") or {}).get("path"), root)
    if prep_path is None or journal_path != prep_path.with_name("image_oracle_postprocess_01.json"):
        return None
    journal = dashboard.read_json(journal_path)
    recovery = oracle.get("local_score_recovery")
    if recovery is not None:
        previous = journal
        journal = _bound_work_document(root, recovery)
        original = journal.get("original_postprocess")
        if (not isinstance(original, dict) or dashboard.managed(original.get("path"), root) != journal_path
                or _bound_work_document(root, original) != previous
                or previous.get("status") != "postprocess_failure_preserved"
                or any(previous.get(field) != journal.get(field)
                       for field in ("native_bank", "preparation", "registration", "task"))
                or journal.get("schema") != "goal38_image_oracle_score_recovery_v1"):
            return None
    else:
        source = registered.get("source")
        source_path = (Path(root)/"tools/finish_goal38_image_oracle.py").resolve()
        if (not isinstance(source, dict) or source.get("path") != str(source_path) or journal.get("source") != source
                or journal.get("schema") != "goal38_image_oracle_postprocess_v1"):
            return None
        try:
            if sha256(source_path.read_bytes()).hexdigest() != source.get("sha256"):
                return None
        except OSError:
            return None
    if (journal.get("status") != "scored_diagnostic" or journal.get("task") != task
            or journal.get("preparation") != oracle.get("preparation")
            or journal.get("registration") != oracle.get("descriptive_score_registration")):
        return None
    original_bank = journal.get("native_bank")
    scoring_bank = journal.get("scoring_bank", original_bank)
    bank = _bound_work_document(root, original_bank)
    if recovery is not None or scoring_bank != original_bank:
        repair = _bound_work_document(root, journal.get("endpoint_metadata_repair"))
        adapter = registered.get("endpoint_adapter")
        adapter_path = (Path(root)/"tools/repair_goal38_oracle_endpoint_metadata.py").resolve()
        if (not isinstance(adapter, dict) or adapter.get("path") != str(adapter_path)
                or repair.get("source") != adapter or repair.get("status") != "repaired_metadata_only"
                or repair.get("task") != task or repair.get("original_bank") != original_bank
                or repair.get("repaired_bank") != scoring_bank or repair.get("fields_added") != ["task"]
                or repair.get("rows_repaired") != count or repair.get("new_native_paths") != 0
                or repair.get("original_candidate_endpoint") != bank.get("candidate_endpoint")
                or repair.get("protected_endpoint") != bank.get("protected_endpoint")):
            return None
        try:
            if sha256(adapter_path.read_bytes()).hexdigest() != adapter.get("sha256"):
                return None
        except OSError:
            return None
        derived = _bound_work_document(root, scoring_bank)
        provenance = derived.pop("candidate_endpoint_metadata_repair", {})
        if (not bank or not isinstance(provenance, dict)
                or derived.get("candidate_endpoint") != repair.get("repaired_candidate_endpoint")
                or _bound_work_payload(root, derived.get("candidate_endpoint")) is None
                or provenance.get("original_bank") != original_bank
                or {**derived, "candidate_endpoint": bank.get("candidate_endpoint")} != bank):
            return None
    score = _bound_work_document(root, journal.get("score"))
    key = "K"+task[0]
    if (score.get("schema") != f"goal38_{key}_image_oracle_descriptive_score_v1"
            or score.get("scope") != f"same_cohort_target_informed_{key}_R0_diagnostic_only"
            or score.get("status") != "scored_diagnostic" or score.get("bank") != scoring_bank
            or score.get("registration") != journal.get("registration")
            or score.get("original_stimuli") != count or score.get("original_observations") != count * 20
            or score.get("new_observer_fits") != 0 or score.get("candidate_eligible_as_final_model") is not False
            or bank.get("schema") != f"verified_goal38_{key}_image_oracle_R0_v1" or bank.get("status") != "verified"
            or bank.get("preparation") != oracle.get("preparation") or bank.get("native_data_paths") != count):
        return None
    note = f"{count} مسیر تشخیصی با مرجع جفت‌شده تأیید و امتیازدهی شد."
    metrics = [score.get(arm, {}).get("metrics", {}) for arm in ("protected_R0", "candidate")]
    details = []
    for field, label, scale, digits in (("choice_jsd", "توزیع انتخاب", 1, 4),
                                        ("accuracy_mae", "دقت (واحد درصد)", 100, 1),
                                        ("C_mean_mae", "اطمینان", 1, 2)):
        before, after = (_number(metric.get(field)) for metric in metrics)
        if before is not None and after is not None:
            details.append(f"{label} {scale * before:.{digits}f} → {scale * after:.{digits}f}")
    if details:
        note += " خطاها: " + "، ".join(details) + "."
    return dict(status="control", note=note)


def _goal38_tree_progress(root, execution, rows):
    progress = {}
    reviews = execution.get("full_corpus_reviews", {})
    packages = execution.get("native_preparations", {})
    for task, key, count in (("4class", "K4", 720), ("3class", "K3", 540)):
        receipt = _bound_work_document(root, reviews.get(task))
        verified = (receipt.get("schema") == "goal38_descriptive_native_score_review_v1"
                    and receipt.get("status") == "verified" and receipt.get("task") == task
                    and receipt.get("scope") == "same_cohort_full_corpus_descriptive"
                    and receipt.get("held_generalization_established") is False
                    and type(receipt.get("descriptive_accepted")) is bool)
        if verified and receipt.get("native_paths") == count and receipt.get("human_observations") == 20 * count:
            scores = receipt.get("joint_score", {})
            candidate, protected = (_number(scores.get(arm)) for arm in ("candidate", "protected_R0"))
            note = f"{count} مسیر جفت‌شده و {20 * count} مشاهده بررسی مستقل شدند."
            if candidate is not None and protected is not None:
                note += f" خطای مشترک نامزد {candidate:.4f} و مرجع {protected:.4f}."
            metrics = receipt.get("metrics", {})
            metrics_before, metrics_after = (metrics.get(arm, {}) for arm in ("protected_R0", "candidate"))
            detail = []
            for field, label, factor, digits in (
                ("choice_jsd", "JSD", 1, 4), ("accuracy_mae", "خطای دقت (واحد درصد)", 100, 1),
                ("DT_mean_mae_s", "DT (ms)", 1000, 1), ("RT_mean_mae_s", "RT (ms)", 1000, 1),
                ("C_mean_mae", "اطمینان", 1, 2),
            ):
                before, after = (_number(values.get(field)) for values in (metrics_before, metrics_after))
                if before is not None and after is not None:
                    detail.append(f"{label} {factor * before:.{digits}f} → {factor * after:.{digits}f}")
            if detail:
                note += " " + "، ".join(detail) + "."
            accepted = receipt["descriptive_accepted"]
            note += " معیارهای توصیفی پاس شدند." if accepted else " معیارهای توصیفی کامل پاس نشدند؛ مرجع حفظ شد."
            progress[key] = dict(status="promising" if accepted else "failed", note=note)
            if key == "K4":
                progress[key]["fitFigure"] = TREE_FIGURES[key]
                controls = {arm: _number(scores.get(arm)) for arm in ("simple", "noise_only")}
                if all(value is not None for value in controls.values()):
                    progress["K4_controls"] = dict(status="control",
                        note=f"خطای خوانش ساده {controls['simple']:.4f} و کنترل بدون تصویر {controls['noise_only']:.4f}.")
            else:
                figure = _bound_work_document(root, execution.get("full_corpus_figures", {}).get(task))
                if (figure.get("schema") == "goal38_descriptive_native_figures_v1"
                        and figure.get("task") == task and figure.get("scope") == receipt.get("scope")
                        and receipt.get("score") and figure.get("score") == receipt["score"]
                        and _bound_work_payload(root, figure.get("files", {}).get("class_noise_curves.svg"))):
                    progress[key]["fitFigure"] = TREE_FIGURES[key]
        elif verified and receipt.get("native_paths") == 0 and receipt.get("failure") == "native_control_infeasible":
            progress[key] = dict(status="failed", note="کنترل مدار در بررسی مستقل پاس نشد؛ مسیر تصویری قابل امتیاز ثبت نشد.")
        else:
            run = _goal38_run_progress(root, packages.get(task), rows)
            if run:
                progress[key] = run
    for task, key, count, label in (("3class", "K3", 60, "۶۰"), ("4class", "K4", 80, "۸۰")):
        oracle = execution.get(f"{key}_input_oracle_package", {})
        package = oracle.get("preparation")
        if not _goal38_oracle_review(root, oracle, _bound_work_document(root, package), task):
            continue
        scored = _goal38_oracle_scored(root, oracle, task, count)
        if scored:
            progress[key+"_oracle"] = scored
            continue
        submission = _goal38_oracle_submission(root, execution, task)
        state = _goal38_run_progress(root, package, rows, oracle_task=task, submission_verified=submission is not None)
        if state:
            progress[key+"_oracle"] = dict(status=state["status"], note=f"آزمون تشخیصی {label} تصویر. " + state["note"])
    control = execution.get("original_validation_resumption_audit", {}).get("K3_direction_radial_ownTRAIN", {})
    report = _bound_work_document(root, control.get("report"))
    if (report.get("schema") == "goal38_K3_direction_radial_ownTRAIN_mechanism_v1"
            and report.get("registration") == control.get("registration")
            and report.get("status") == "input_mechanism_guards_not_passed"
            and report.get("ownTRAIN_images") == 420 and report.get("held_outcomes_read") is False
            and report.get("new_native_paths") == 0):
        arms = report.get("reports", {}).get("300", {}).get("arms", {})
        before, after = (_number(arms.get(arm, {}).get("winner", {}).get("choice_jsd"))
                         for arm in ("identity", "direction_only"))
        if before is not None and after is not None:
            progress["K3_direction_radial"] = dict(status="failed", note=(
                f"در ۴۲۰ محرک بخش آموزش، خطای برنده‌های ورودی در ۳۰۰ میلی‌ثانیهٔ اول {before:.4f} → {after:.4f}. "
                "کنترل به اجرای ونگ نرسید."))
    return progress


class SnapshotReader:
    def __init__(self, root, round_id, cache, *, discover_live=False):
        self.root = Path(root)
        self.round_id = round_id
        self.cache = Path(cache)
        self.memory = SnapshotMemory()
        self.goal47_cli_statuses = {}
        self.goal47_live_logs = {}
        self.discover_live = discover_live
        self.exact_receipts = {}
        self.account_scans = {}
        self.discovery_statuses = {}
        self.status_retry_path = self.cache.with_suffix(".status-retry.json")
        saved_retry = dashboard.read_json(self.status_retry_path)
        self.status_retry_at = dashboard.timestamp(saved_retry.get("retry_at")) if isinstance(saved_retry, dict) else None
        self.status_lock = threading.Lock()
        self.quotas = dashboard.read_json(self.root.parent / "work/dashboard_live_20261031/account_gpu_quotas.json")
        cli_quotas = dashboard.read_json(self.cache.parent / "portal_cli_quotas.json")
        for account, quota in cli_quotas.items():
            if quota.get("checked_at"):
                self.quotas[account] = quota

    def _status_paused(self):
        return self.status_retry_at is not None and utcnow() < self.status_retry_at

    def _read_status(self, account, read, *args):
        if account != RATE_LIMITED_ACCOUNT:
            return read(*args)
        # Serialize this account's reads so a 429 stops the rest of the batch.
        with self.status_lock:
            if self._status_paused():
                return None
            result = read(*args)
            for error, status_failed in ((result, True), (result.get("error"), True),
                                         (result.get("log_error"), False)):
                if not isinstance(error, dict) or error.get("http") != 429:
                    continue
                delay = error.get("retry_after_seconds")
                if type(delay) is not int or delay < 0:
                    delay = STATUS_RETRY_FALLBACK_SECONDS
                if delay:
                    self.status_retry_at = utcnow() + timedelta(seconds=delay)
                    write_json(self.status_retry_path, {"retry_at": self.status_retry_at.isoformat()})
                    if status_failed:
                        return None
                break
            return result

    def _public_snapshot(self, value, cli_statuses, *, account_names=ACCOUNTS):
        result = public_snapshot(value, self.quotas, cli_statuses, account_names=account_names)
        if self._status_paused():
            for account in result["accounts"]:
                if account["account"] == RATE_LIMITED_ACCOUNT:
                    account["status_retry_at"] = self.status_retry_at.isoformat()
                    break
        return result

    def _watch_entry(self, entry):
        if entry["job"]["account"] == RATE_LIMITED_ACCOUNT:
            return self._live_exact_row(entry, utcnow())
        return watch_research.poll_entry(entry)

    def _goal47_row(self, entry):
        job, saved = entry["job"], entry["saved"]
        version = saved.get("version_number")
        ref = job["kernel_slug"]
        if type(version) is not int or version != 1 or saved.get("ref") != ref or not saved.get("checked_at"):
            observed = self._read_status(job["account"], watch_research.poll_entry, entry)
            if observed is not None:
                return observed
            return dict(job=job["job"], account=job["account"], version=version, deployment=saved,
                        job_spec=job, status="UNKNOWN" if version else saved.get("status", "NOT_SUBMITTED"))
        status = saved.get("status", "UNKNOWN")
        failure = entry.get("observation_error") or saved.get("last_error", {})
        if status not in TERMINAL and failure:
            status = "READ_ERROR"
            failure = dict(failure, message=(
                f"آخرین وضعیت تأییدشده {saved.get('status', 'UNKNOWN')} · " + safe_message(failure.get("message", ""))))
        elif status in TERMINAL:
            failure = {}
        return dict(job=job["job"], account=job["account"], version=version, status=status,
                    checked_at=saved["checked_at"], url="https://www.kaggle.com/code/" + ref,
                    deployment=saved, error=failure,
                    source_label="Saved exact-version Kaggle observation")

    def _goal47_logs(self, entry, row, now):
        age = dashboard.age(row.get("checked_at"), now)
        if row["status"] != "RUNNING" or age is None or age > 90:
            return row
        identity = (entry["job"]["kernel_slug"], row["version"])
        captured_at, logs = self.goal47_live_logs.get(identity, (None, {}))
        elapsed = dashboard.age(captured_at, now)
        if elapsed is None or elapsed >= GOAL47_LIVE_LOG_AGE_SECONDS:
            live = self._read_status(entry["job"].get("account"), watch_research.poll_entry, entry)
            if live is not None:
                logs = {name: live[name] for name in ("all_lines", "lines") if name in live}
                self.goal47_live_logs[identity] = now.isoformat(), logs
        return row | logs

    def _live_exact_row(self, entry, now):
        job, saved = entry["job"], entry["saved"]
        identity = (job["kernel_slug"], saved.get("version_number"))
        previous = self.exact_receipts.get(identity, {})
        if saved.get("status") in TERMINAL:
            observed = self._goal47_row(entry)
        elif previous.get("status") in TERMINAL:
            return previous.copy()
        else:
            fallback = dict(job=job["job"], account=job["account"], version=identity[1], job_spec=job,
                            checked_at=saved.get("checked_at"), deployment=saved)
            observed = self._read_status(job["account"], watch_research.poll_entry, entry)
            if observed is None:
                return previous.copy() if previous else fallback | {
                    "status": saved.get("status") or ("UNKNOWN" if identity[1] else "NOT_SUBMITTED"),
                    "source_label": "Saved exact-version Kaggle observation",
                }
            if observed["status"] == "READ_ERROR":
                return (previous or fallback) | {
                    "status": "READ_ERROR", "error": observed.get("error"),
                    "source_label": "Kaggle exact-version API · last observation retained",
                }
            observed["source_label"] = "Kaggle exact-version API"
            observed.setdefault("checked_at", now.isoformat())
            if observed.get("failure_message"):
                observed["error"] = observed["failure_message"]
        last_logs = previous.get("all_lines") or previous.get("lines")
        if last_logs and not (observed.get("all_lines") or observed.get("lines")):
            observed["all_lines"] = last_logs
        if saved.get("status") not in TERMINAL:
            self.exact_receipts[identity] = observed.copy()
        return observed

    def _goal47_snapshot(self, pointer, read_status, read_quota):
        execution = dashboard.read_json(self.root / "research/GOAL47_EXECUTION_20261113.json")
        if (execution.get("schema") != "goal47_direct_choice_execution_v1"
                or pointer.get("goal") != execution.get("goal")):
            raise ValueError("Goal47 registration differs")
        entries, local = [], []
        for task, row in execution.get("native_screen", {}).items():
            prep = _bound_work_document(self.root, row.get("preparation"))
            official = _bound_work_document(self.root, row.get("official_submission"))
            jobs_ref = prep.get("jobs_manifest", {})
            manifest = _bound_work_document(self.root, jobs_ref, jobs_manifest=True)
            state_path = dashboard.managed(row.get("deployment_path"), self.root)
            if (prep.get("schema") != "goal47_regional_timing_native_preparation_v1"
                    or prep.get("task") != task or prep.get("goal") != pointer.get("goal")
                    or prep.get("panel") != execution.get("panel") or state_path is None
                    or dashboard.managed(prep.get("state", {}).get("path"), self.root) != state_path
                    or official.get("status") != "verified" or official.get("jobs_manifest_sha256") != jobs_ref.get("sha256")
                    or len(manifest.get("jobs", [])) != 1 or len(official.get("jobs", [])) != 1):
                raise ValueError("Goal47 exact prepared and official notebook receipts required")
            entry, = watch_research.explicit_entries(jobs_ref["path"], state_path, watch_research.research_round_id(manifest))
            proof, = official["jobs"]
            job, saved = entry["job"], entry["saved"]
            if (job.get("tasks") != [task] or saved.get("version_number") != 1 or row.get("version") != 1
                    or proof.get("version") != 1 or not proof.get("is_private") or not proof.get("enable_gpu")
                    or proof.get("source_fingerprint") != saved.get("source_fingerprint")
                    or proof.get("ref") != job.get("kernel_slug") or proof.get("ref") != row.get("ref")):
                raise ValueError("Goal47 exact notebook reference, fingerprint or version differs")
            entries.append(entry)
            label = "سه‌کلاسه" if task == "3class" else "چهارکلاسه"
            score = _bound_work_document(self.root, row.get("screen_score"))
            reduction = _number(score.get("choice_loss_relative_reduction"))
            if score.get("status") == "measured_native_screen" and score.get("task") == task and reduction is not None:
                stage = f"{label} · کاهش نسبی خطای انتخاب {100*reduction:+.1f}٪ · یک تکرار واقعی"
                local.append(dict(task=task, status="verified", stage=stage, measured_at=score.get("recorded_at")))
        extra, joint_local, joint_tree = self._joint_conv3_progress()
        local.extend(joint_local)
        entries.extend(extra)
        support = execution.get("k3_local_support_followup", {}).get("submitted_shard", {})
        if support:
            support_manifest = _bound_work_document(self.root, support["manifest"], jobs_manifest=True)
            support_proof = _bound_work_document(self.root, support["official"])
            state = dashboard.managed(support["state"], self.root)
            if (state and support_proof.get("status") == "verified"
                    and support_proof.get("jobs_manifest_sha256") == support["manifest"]["sha256"]
                    and len(support_proof.get("jobs", [])) == len(support_manifest.get("jobs", [])) == 1):
                entry, = watch_research.explicit_entries(support["manifest"]["path"], state,
                                                         watch_research.research_round_id(support_manifest))
                proof, = support_proof["jobs"]
                if (entry["job"]["tasks"] == ["3class"]
                        and entry["saved"].get("version_number") == proof.get("version") == support.get("version") == 1
                        and entry["saved"].get("ref") == proof.get("ref") == support.get("ref")
                        and proof.get("source_fingerprint") == entry["saved"].get("source_fingerprint")
                        and proof.get("is_private") and proof.get("enable_gpu")):
                    observer_path = dashboard.managed(support.get("observer"), self.root)
                    if observer_path is not None and observer_path.parent == state.parent:
                        observer = dashboard.read_json(observer_path)
                        identity = observer.get("identity", {})
                        last_seen = dashboard.timestamp(entry["saved"].get("checked_at"))
                        tried_at = dashboard.timestamp(observer.get("at"))
                        if (observer.get("stage") == "observation_retry_pending"
                                and identity.get("manifest") == support["manifest"]
                                and identity.get("ref") == proof["ref"] and identity.get("version") == 1
                                and last_seen is not None and tried_at is not None and tried_at > last_seen):
                            entry["observation_error"] = observer.get("error")
                    entries.append(entry)
        now = utcnow()
        with ThreadPoolExecutor(max_workers=2) as pool:
            if self.discover_live:
                rows = list(pool.map(self._live_exact_row, entries, [now]*len(entries)))
            else:
                rows = [self._goal47_row(entry) for entry in entries]
                rows = list(pool.map(self._goal47_logs, entries, rows, [now]*len(rows)))
        rows = [watch_research.enrich(row, entry, now, include_saved_output=True)
                for row, entry in zip(rows, entries, strict=True)]
        value = dict(rows=rows, portal_local=local, tree_progress=joint_tree, updated_at=now,
                     active_goal_stage="هدف ۴۷ · پایلوت انتخاب مستقیم ونگ")
        return self._with_cli(value, read_status, read_quota, ACCOUNTS, status_cache=self.goal47_cli_statuses)

    def _joint_conv3_progress(self):
        work = self.root.parent / "work/conv3_wang_joint_fit_20261113_01"
        by_task = {"3class": [], "4class": []}
        entries, local, tree = [], [], {}
        review = dashboard.read_json(work / "goal_review.json")
        recovered = {row["preparation"]["sha256"] for row in review.get("recovered_technical_attempts", [])}
        for path in sorted(work.glob("execution*.json")):
            record = dashboard.read_json(path)
            if (record.get("schema") != "parallel_conv3_wang_joint_fit_v1"
                    or record.get("status") == "superseded_before_submission"):
                continue
            for wave in record["waves"]:
                for row in wave["jobs"]:
                    try:
                        manifest = _bound_work_document(self.root, row["manifest"], jobs_manifest=True)
                        state = dashboard.managed(row["state"], self.root)
                        controller = dashboard.managed(row["controller"], self.root)
                        if state is None or controller != state.with_name("joint_conv3_wang_controller.json"):
                            continue
                        entry, = watch_research.explicit_entries(row["manifest"]["path"], state,
                                                                 watch_research.research_round_id(manifest))
                        if (entry["job"]["job"] != row["job"] or entry["job"]["account"] != row["account"]
                                or entry["job"]["tasks"] != [row["task"]]
                                or entry["job"].get("circuit_variant") not in {
                                    "joint_direct_conv3_rate_and_wang_v1", "joint_direct_conv3_binned_and_wang_v1"}):
                            continue
                        progress = dashboard.read_json(controller)
                        if progress and progress.get("preparation") != row["preparation"]:
                            continue
                        was_recovered = row["preparation"]["sha256"] in recovered
                        by_task[row["task"]].append((entry["saved"].get("status"), progress, was_recovered))
                        if entry["saved"].get("version_number") == 1:
                            entries.append(entry)
                    except (OSError, KeyError, TypeError, ValueError):
                        continue
        active = {"observing_remote", "preserving_remote_artifacts", "verifying_native_paths", "scoring_five_endpoints"}
        for task, key, label in (("3class", "joint_K3", "سه‌کلاسه"), ("4class", "joint_K4", "چهارکلاسه")):
            progress = by_task[task]
            if not progress:
                continue
            scores = []
            for _, row, _ in progress:
                if row.get("stage") == "scored" and row.get("score"):
                    try:
                        result = _bound_work_document(self.root, row["score"])
                        if result.get("schema") == "joint_conv3_wang_behavioral_score_v1" and result.get("task") == task:
                            scores.append(result)
                    except (OSError, KeyError, TypeError, ValueError):
                        continue
            qualified = sum(row.get("phase") == "screen" and row.get("guards", {}).get("all_five_improved") is True
                            for row in scores)
            confirmed = sum(row.get("phase") == "confirm" and row.get("guards", {}).get("all_five_improved") is True
                            for row in scores)
            running = sum(row.get("stage") in active or status in {"SUBMITTED", "QUEUED", "RUNNING"}
                          for status, row, _ in progress)
            discarded = sum(row.get("stage") == "remote_failed_preserved" and resolved for _, row, resolved in progress)
            needs_review = sum(row.get("stage") in {"requires_review", "remote_failed_preserved"} and not resolved
                               for _, row, resolved in progress)
            eligible = sum(status.get("status") in {"measured_joint_objectives", "measured_incomplete_continuous_conditions"}
                           for status in scores)
            stopped = sum(status.get("status") == "nominal_control_ineligible" for status in scores)
            note = (f"{label} · {len(progress) - discarded} آزمون، {running} در حال پیگیری، "
                    f"{eligible} امتیاز رفتاری، {stopped} رد در کنترل پایه، {qualified} بهبود در هر پنج سنجه")
            if confirmed:
                note += f"، {confirmed} تکرار سه‌گانهٔ موفق"
            if discarded:
                note += f"، {discarded} خطای فنی بازیابی‌شده"
            if needs_review:
                note += f"، {needs_review} نیازمند بازبینی"
            delivery_labels = {"binned_Conv3_weighted_AMPA": "اسپایکی", "rate_matched_per_target_Poisson": "کنترل نرخ"}
            binned = []
            for score in scores:
                if score.get("phase") != "screen" or "arm_measurements" not in score:
                    continue
                bank = _bound_work_document(self.root, score.get("bank"))
                delivery = delivery_labels.get(bank.get("stimulus_delivery"))
                if delivery is None:
                    continue
                before = score["arm_measurements"]["reference"]["metrics"]
                after = score["arm_measurements"]["candidate"]["metrics"]
                fields = ("choice_jsd", "accuracy_mae", "DT_mean_mae_s", "RT_mean_mae_s", "C_mean_mae")
                lower = sum(before.get(field) is not None and after.get(field) is not None and after[field] < before[field]
                            for field in fields)
                binned.append(f"{delivery} {lower}/۵")
            if binned:
                note += " · " + "، ".join(binned) + " سنجه بهتر"
            local.append(dict(task=task, status="running" if running else "verified" if scores else "pending", stage=note))
            status = ("running" if running else "promising" if qualified else
                      "failed" if len(scores) + needs_review + discarded == len(progress) else "pending")
            tree[key] = dict(status=status, note=note)
        return entries, local, tree

    def _descriptive_restart(self, record, read_status, read_quota):
        package_ref = record.get("active_native_preparation")
        prep = _bound_work_document(self.root, package_ref)
        manifest = _bound_work_document(self.root, prep.get("jobs"), jobs_manifest=True)
        verified = _bound_work_document(self.root, record.get("independent_review"))
        state = dashboard.managed(prep.get("state"), self.root)
        official = _bound_work_document(self.root, record.get("official_submission"))
        if (verified.get("status") != "verified_descriptive_prototype"
                or prep.get("schema") != "goal38_pool_common_fixture_precision_retry_v1"
                or state is None or official.get("status") != "verified" or len(manifest.get("jobs", [])) != 1):
            raise ValueError("Exact verified prototype and technical notebook required")
        job, = manifest["jobs"]
        if job["kernel_slug"] != official["jobs"][0]["ref"] or official["jobs"][0]["version"] != 1:
            raise ValueError("Technical notebook identity changed")
        snap = watch_research.dashboard_context(watch_research.snapshot(
            self.round_id, self.root, self.memory, jobs_path=prep["jobs"]["path"], state_path=state,
            read_entry=self._watch_entry), self.root)
        controller = dashboard.read_json(state.with_name("precision_controller.json"))
        if controller.get("preparation") != package_ref:
            raise ValueError("Technical controller no longer matches its preparation")
        snap["active_goal_stage"] = "هدف ۳۸ · نسخهٔ اولیهٔ هر دو مسئله تأیید شد"
        snap["portal_local"] = []
        for task in ("3class", "4class"):
            values = verified["results"][task]["fitted"]["trajectory_and_noise"]
            if not values["passed_all"]:
                raise ValueError("Independent endpoint checks did not pass")
            score = 100. * values["metrics"]["accuracy_mae"]
            snap["portal_local"].append(dict(task=task, status="verified",
                stage=f"نسخهٔ توصیفی · خطای دقت {score:.2f} واحد درصد · پنج معیار در محدوده",
                measured_at=verified.get("recorded_at")))
        if record.get("original_fold_review"):
            review = _bound_work_document(self.root, record["original_fold_review"])
            if review.get("status") != "independently_recounted_original_held_folds" or review.get("metrics_replayed") != 300:
                raise ValueError("Exact original-fold review required")
            snap["active_goal_stage"] = "هدف ۳۸ · مقایسه روی تصویر و فرد کنارگذاشته‌شده"
            for task in ("3class", "4class"):
                source = review["tasks"][task]["by_grouping"]["source"]
                prior = 100 * source["native_winner"]["mean_errors"]["accuracy_mae"]
                candidate = source["trajectory_and_noise"]
                current = 100 * candidate["mean_errors"]["accuracy_mae"]
                count = candidate["folds_within_endpoint_limits"]["choice_jsd"]
                snap["portal_local"].append(dict(task=task, status="verified",
                    stage=f"تصاویر کنارگذاشته‌شده · خطای دقت از {prior:.2f} به {current:.2f} واحد درصد · توزیع انتخاب {count}/5 بخش در محدوده",
                    measured_at=review.get("recorded_at")))
        if record.get("clock_attribution_review"):
            attribution = _bound_work_document(self.root, record["clock_attribution_review"])
            if (attribution.get("status") != "independently_verified_clock_attribution"
                    or attribution.get("choice_metrics_replayed") != 160
                    or attribution.get("observation_metrics_replayed") != 240):
                raise ValueError("Exact clock and report comparison required")
            snap["active_goal_stage"] = "هدف ۳۸ · مقایسهٔ شواهد مستقیم و فعالیت ونگ"
            for task in ("3class", "4class"):
                choices = attribution["tasks"][task]["choice"]["source"]
                wang = 100 * choices["wang_fixed_1000ms"]["mean_errors"]["accuracy_mae"]
                direct = 100 * choices["direct_fixed_1000ms"]["mean_errors"]["accuracy_mae"]
                snap["portal_local"].append(dict(task=task, status="verified",
                    stage=f"پنجرهٔ همسان · خطای دقت ونگ {wang:.2f} و خوانش مستقیم {direct:.2f} واحد درصد",
                    measured_at=attribution.get("recorded_at")))
        now = utcnow()
        q_age = dashboard.age(self.quotas.get("yasharrs", {}).get("checked_at"), now)
        if q_age is None or q_age > 120:
            try:
                q = read_quota("yasharrs", "yasharrs")
            except Exception as error:
                q = dict(status="unavailable", error=_text(error))
            if q.get("status") == "available":
                self.quotas["yasharrs"] = q
        try:
            latest = self._read_status(job.get("account"), read_status, job)
        except Exception as error:
            latest = dict(status="READ_ERROR", error=_text(error))
        return self._public_snapshot(snap, {job["kernel_slug"]: latest})

    def __call__(self):
        from tools.kaggle_portal_cli import read_status, read_quota

        pointer = dashboard.read_json(self.root / "research/CURRENT_HUMAN_FIT_GOAL.json")
        if pointer.get("revision") == 47:
            return self._goal47_snapshot(pointer, read_status, read_quota)
        restart = dashboard.read_json(self.root / "research/GOAL38_DESCRIPTIVE_READOUT_RESUMPTION_20261111.json")
        if restart.get("schema") == "goal38_descriptive_prototype_resumption_v1":
            return self._descriptive_restart(restart, read_status, read_quota)

        goal38 = dashboard.read_json(self.root / "research/GOAL38_EXECUTION_20261111.json")
        active_goal38 = (pointer.get("revision") == 38
                         and goal38.get("schema") == "goal38_full_corpus_prototype_execution_v1"
                         and pointer.get("goal") == goal38.get("goal"))
        oracle = None
        if active_goal38:
            candidates = [_goal38_oracle_submission(self.root, goal38, task) for task in ("4class", "3class")]
            observed = [row for row in candidates if row]
            live = {"RUNNING", "COMPILING", "QUEUED", "SUBMITTED", "PENDING"}
            oracle = next((row for row in observed if row["remote_status"] in live), None) or next(iter(observed), None)
        if oracle:
            active_prototype, prototype_task = oracle["preparation"], None
        else:
            active_prototype, prototype_task = (_goal38_active_preparation(self.root, goal38) if active_goal38
                                                else (None, None))
        if active_goal38 and not active_prototype:
            value = dict(active_goal_stage=goal38.get("portal_stage"), updated_at=goal38.get("updated_at"),
                         portal_local=goal38.get("portal_local_rows", []),
                         tree_progress=_goal38_tree_progress(self.root, goal38, []))
            launch = dashboard.read_json(Path(goal38["old_K4_pilot"]["path"]))
            controller = dashboard.read_json(Path(goal38["old_K4_artifact_controller"]["path"]))
            if controller.get("exact_status") == "COMPLETE" and launch.get("ref") == controller.get("ref"):
                bank = dashboard.read_json(Path(goal38.get("previous_pilot_native_bank", {}).get("path", "")))
                value["rows"] = [dict(account="ibrainbytes", job="wang-g37-k4b", version=1, status="COMPLETE",
                                      job_spec=dict(kernel_slug=launch["ref"]), checked_at=controller.get("updated_at"),
                                      source_label="Archived exact-version API",
                                      stage_line="پایلوت قبلی چهارکلاسه · خروجی ذخیره و مقایسه شد",
                                      artifact_details=dict(verified_files=bank.get("published_files_rehashed")))]
            return self._public_snapshot(value, {})

        execution = dashboard.read_json(self.root / "research/GOAL37_EXECUTION_20261111.json")
        goal37 = execution.get("schema") == "goal37_reproducible_fitting_execution_v1"
        constrained = execution.get("K4_constrained_native_preparation") if goal37 else None
        native = active_prototype or ((constrained or execution.get("sensory_composition_native_preparation")
                                       or execution.get("native_preparation")) if goal37 else None)
        keywords = {}
        composition_state = None
        constrained_state = None
        prototype_state = None
        if native:
            path = Path(native["path"]).resolve()
            if not path.is_relative_to(self.root.parent / "work") or dashboard.read_json(path).get("schema") not in (
                    "goal37_temporal_offline_preparation_v1", "goal37_recurrence_offline_preparation_v1",
                    "goal37_sensory_composition_offline_preparation_v1", "goal37_k4_constrained_native_preparation_v1",
                    "goal38_descriptive_native_preparation_v1", *ORACLE_PREPARATIONS.values()):
                raise ValueError("Registered portal preparation differs")
            from tools.protected_kinetic_api import sha
            prep = dashboard.read_json(path)
            if sha(path) != native["sha256"] or sha(prep["jobs_manifest"]["path"]) != prep["jobs_manifest"]["sha256"]:
                raise ValueError("Goal37 portal manifest binding changed")
            keywords = dict(jobs_path=prep["jobs_manifest"]["path"], state_path=prep["state"]["path"])
            if prep["schema"] in ("goal37_sensory_composition_offline_preparation_v1",
                                  "goal37_k4_constrained_native_preparation_v1", "goal38_descriptive_native_preparation_v1"):
                deployment = Path(prep["state"]["path"]).resolve()
                if not deployment.is_relative_to(self.root.parent / "work"):
                    raise ValueError("Goal37 pilot deployment escaped project work")
                if prep["schema"] == "goal38_descriptive_native_preparation_v1":
                    prototype_state = deployment
                elif prep["schema"] == "goal37_k4_constrained_native_preparation_v1":
                    constrained_state = deployment
                else:
                    composition_state = deployment
        value = watch_research.dashboard_context(
            watch_research.snapshot(self.round_id, self.root, self.memory, read_entry=self._watch_entry, **keywords),
            self.root)
        if goal37:
            value["active_goal_stage"] = execution.get("portal_stage") or "Goal37 | اصلاح زمان‌بندی سه‌کلاسه و اتصال دوهدفهٔ چهارکلاسه"
            cpu = self.root.parent / "work/pooled_human_fit_20261111_v37/cpu_execution_01/products/K4_dual_TRAIN"
            progress, state = dashboard.read_json(cpu / "progress.json"), dashboard.read_json(cpu / "run.json")
            if progress:
                progress.update(status=state.get("status", progress.get("status")),
                                attempts_complete=len(state.get("attempts", {})),
                                charged_process_seconds=state.get("charged_process_seconds"))
                value["portal_local"] = [progress]
            loop_spec = execution.get("recurrence_loop", {})
            if loop_spec.get("path"):
                loop_path = Path(loop_spec["path"]).resolve()
                if not loop_path.is_relative_to(self.root.parent / "work"):
                    raise ValueError("The registered local fit status escaped project work")
                loop = dashboard.read_json(loop_path)
                if loop.get("schema") == "goal37_finite_native_recurrence_loop_v1":
                    value["portal_local"] = [dict(task="both", status=loop.get("status"),
                        stage=loop.get("stage"), attempts_complete=loop.get("new_native_point_reviews", 0),
                        measured_at=loop.get("updated_at"))]
            if composition_state:
                composition = dashboard.read_json(composition_state.with_name("composition_controller.json"))
                if (composition.get("schema") == "goal37_finite_sensory_composition_execution_v1"
                        and composition.get("preparation") == native):
                    value["active_goal_stage"] = COMPOSITION_PHASES.get(
                        composition.get("status"), value["active_goal_stage"])
                    saved = dashboard.read_json(composition_state).get("jobs", {})
                    for row in value.get("rows", []):
                        attempt = saved.get(row.get("job"), {})
                        last_error = attempt.get("last_error", {})
                        if (attempt.get("ref") == row.get("job_spec", {}).get("kernel_slug")
                                and row.get("version") is None and last_error.get("action") == "submit"):
                            row.update(status="SUBMISSION_UNCONFIRMED", error=last_error)
            if constrained_state:
                pilot = dashboard.read_json(constrained_state.with_name("constrained_connector_controller.json"))
                if (pilot.get("schema") == "goal37_k4_constrained_connector_controller_v1"
                        and pilot.get("preparation") == constrained):
                    value["active_goal_stage"] = CONSTRAINED_PHASES.get(
                        pilot.get("status"), value["active_goal_stage"])
                value["portal_local"] = [dict(task="4class", status="verified",
                    stage="بازبرازش اتصال در پنج بخش TRAIN", attempts_complete=5,
                    measured_at=execution.get("updated_at"))]
        if active_goal38:
            value["active_goal_stage"] = goal38.get("portal_stage")
            value["tree_progress"] = _goal38_tree_progress(self.root, goal38, value.get("rows", []))
            value["portal_local"] = [
                row for row in goal38.get("portal_local_rows", [])
                if not (row.get("task") == prototype_task and row.get("status") == "PREPARED_NOT_SUBMITTED")
            ]
            if oracle:
                value["rows"] = [row for row in value.get("rows", [])
                                 if type(row.get("version")) is int and row["version"] == 1
                                 and row.get("job_spec", {}).get("kernel_slug") == oracle["ref"]]
                task_label = "سه‌کلاسه" if oracle["task"] == "3class" else "چهارکلاسه"
                value["active_goal_stage"] = f"Goal ۳۸ · آزمون تشخیصی ورودی {task_label}"
                if oracle["controller_status"] == "native_artifacts_preserved":
                    value["active_goal_stage"] += " · خروجی ذخیره شد"
            elif prototype_state:
                controller = dashboard.read_json(prototype_state.with_name("descriptive_native_controller.json"))
                if (controller.get("schema") == "goal38_descriptive_native_controller_v1"
                        and controller.get("preparation") == active_prototype):
                    status = controller.get("status")
                    phases = {
                        "checking_exact_state": "بررسی وضعیت اجرای ثبت‌شده",
                        "private_source_upload": "بارگذاری بستهٔ خصوصی",
                        "submitting_once": "ارسال یک‌باره به Kaggle",
                        "monitoring_exact_version": "اجرای جفت‌شدهٔ کل داده در ونگ",
                        "native_artifacts_preserved": "خروجی ونگ ذخیره شد",
                        "technical_failure_preserved": "خروجی‌های اجرای ناموفق ذخیره شد",
                        "needs_reconciliation": "بازبینی وضعیت اجرا",
                        "storage_required_before_submission": "فضای ذخیره‌سازی لازم است",
                    }
                    if status in phases:
                        value["active_goal_stage"] = "Goal ۳۸ · " + phases[status]
        return self._with_cli(value, read_status, read_quota, ("yasharrs",) if active_goal38 else ACCOUNTS)

    def _scan_profiles(self, read_recent_runs, now):
        try:
            profiles = registered_profiles()
        except (OSError, ValueError, KeyError, TypeError):
            profiles = None
        available = {}
        for profile in sorted(profiles or {}):
            owner = PROFILE_OWNERS.get(profile, profile)
            if re.fullmatch(r"[A-Za-z0-9_-]+", owner):
                available.setdefault(owner, profile)
        for account in self.account_scans.keys() - available.keys():
            del self.account_scans[account]
        pending = {}
        for account, profile in available.items():
            elapsed = dashboard.age(self.account_scans.get(account, {}).get("checked_at"), now)
            if elapsed is None or not 0 <= elapsed < DISCOVERY_INTERVAL:
                pending[account] = profile
        with ThreadPoolExecutor(max_workers=6) as pool:
            scans = {account: pool.submit(read_recent_runs, account, profile) for account, profile in pending.items()}
            for account, future in scans.items():
                try:
                    receipt = future.result()
                except Exception as exc:
                    receipt = {"status": "unavailable", "error": _text(exc)}
                if receipt.get("status") != "available":
                    receipt["runs"] = self.account_scans.get(account, {}).get("runs", [])
                receipt["checked_at"] = receipt.get("checked_at") or now.isoformat()
                self.account_scans[account] = receipt
        reported_accounts = available if profiles is not None else PROFILES
        feeds = {
            "kagitch": {"registered": len(available), "total": len(profiles if profiles is not None else PROFILES),
                        "checked_at": now.isoformat() if profiles is not None else None},
            "cli": [{"account": account, "status": self.account_scans.get(account, {}).get("status", "unavailable"),
                     "checked_at": self.account_scans.get(account, {}).get("checked_at")}
                    for account in reported_accounts],
        }
        return available, feeds

    def _unregistered_jobs(self, rows, profiles, now):
        known = {(row.get("job_spec") or {}).get("kernel_slug") for row in rows if row.get("version")}
        jobs = {}
        for account, receipt in self.account_scans.items():
            for run in receipt.get("runs", []):
                ref = _ref(run.get("ref"), account)
                elapsed = dashboard.age(run.get("last_run_at"), now)
                if (ref and ref not in known and PROJECT_RUN.match(ref.split("/", 1)[1])
                        and elapsed is not None and elapsed <= DISCOVERY_WINDOW):
                    jobs[ref] = dict(kernel_slug=ref, account=account, profile=profiles[account],
                                     last_run_at=run["last_run_at"])
        return jobs

    def _with_cli(self, value, read_status, read_quota, quota_accounts, *, status_cache=None):
        now = utcnow()
        discovered = {}
        profiles = PROFILES
        if self.discover_live:
            from tools.kaggle_portal_cli import read_recent_runs
            from tools.research_portal_live import local_activity, registered_activity

            profiles, feeds = self._scan_profiles(read_recent_runs, now)
            quota_accounts = profiles
            rows = list(value.get("rows", []))
            known = {((row.get("job_spec") or {}).get("kernel_slug"), row.get("version")) for row in rows}
            entries = []
            registered = registered_activity(self.root)
            if any(entry["job"].get("stage") == "final_wang_full_corpus_paired_R0"
                   for entry in registered):
                value = value | {"active_goal_stage": "هدف ۴۹ · برازش پارامترهای ونگ به کل داده"}
            for entry in [*registered, *watch_research.submitted(self.root)]:
                job, saved = entry["job"], entry["saved"]
                ref, account = job.get("kernel_slug"), job.get("account")
                identity = (ref, saved.get("version_number"))
                elapsed = dashboard.age(entry.get("stamp"), now)
                if (identity in known or account not in profiles or not _ref(ref, account)
                        or (not entry.get("activity_label") and
                            (saved.get("status") in TERMINAL or elapsed is None or elapsed > DISCOVERY_WINDOW))):
                    continue
                known.add(identity)
                entries.append(entry)
            with ThreadPoolExecutor(max_workers=6) as pool:
                exact = list(pool.map(self._live_exact_row, entries, [now]*len(entries)))
            for row, entry in zip(exact, entries, strict=True):
                row = watch_research.enrich(row, entry, now, include_saved_output=True)
                if entry.get("activity_label"):
                    row["role"] = entry["activity_label"]
                rows.append(row)
            local = local_activity(self.root)
            value = value | {"rows": rows, "portal_local": local + value.get("portal_local", [])}
            discovered = self._unregistered_jobs(rows, profiles, now)
        pending_quota = []
        for account in quota_accounts:
            receipt = self.quotas.get(account, {})
            observed = dashboard.age(receipt.get("checked_at"), now)
            attempted = dashboard.age(receipt.get("last_attempt_at"), now)
            if (observed is None or observed > 120) and (attempted is None or attempted > CLI_QUOTA_RETRY_SECONDS):
                pending_quota.append(account)
        jobs = {row["job_spec"]["kernel_slug"]: row["job_spec"] for row in value.get("rows", [])
                if type(row.get("version")) is int and row["version"] > 0
                and row.get("status") not in TERMINAL
                and row.get("account") in profiles and _ref(row.get("job_spec", {}).get("kernel_slug"), row["account"])}
        cli_statuses = {}
        pending_status = {}
        for ref, job in jobs.items():
            receipt = status_cache.get(ref) if status_cache is not None else None
            elapsed = dashboard.age(receipt.get("checked_at"), now) if receipt else None
            interval = DISCOVERY_INTERVAL if self.discover_live else GOAL47_CLI_REFRESH_SECONDS
            if elapsed is not None and 0 <= elapsed < interval:
                cli_statuses[ref] = receipt
            else:
                pending_status[ref] = job
        for ref in self.discovery_statuses.keys() - discovered.keys():
            del self.discovery_statuses[ref]
        new_refs, refresh_refs = [], []
        for ref, job in discovered.items():
            receipt = self.discovery_statuses.get(ref, {})
            if receipt.get("last_run_at") != job["last_run_at"]:
                self.discovery_statuses.pop(ref, None)
                new_refs.append(ref)
                continue
            elapsed = dashboard.age(receipt.get("checked_at"), now)
            if receipt.get("latest_status") not in TERMINAL and (elapsed is None or elapsed >= DISCOVERY_INTERVAL):
                refresh_refs.append(ref)
        new_refs.sort(key=lambda ref: dashboard.timestamp(discovered[ref]["last_run_at"]), reverse=True)
        refresh_refs.sort(key=lambda ref: self.discovery_statuses[ref]["checked_at"])
        pending_status.update({ref: discovered[ref] for ref in [*refresh_refs[:4], *new_refs[:6]]})
        with ThreadPoolExecutor(max_workers=2 if status_cache is not None else 6) as pool:
            statuses = {ref: pool.submit(self._read_status, ref.split("/", 1)[0], read_status, job)
                        for ref, job in pending_status.items()}
            quota_calls = {account: pool.submit(read_quota, account, profiles[account]) for account in pending_quota}
            for ref, future in statuses.items():
                try:
                    receipt = future.result()
                except Exception as exc:
                    receipt = dict(status="READ_ERROR", error=_text(exc))
                if receipt is None:
                    if status_cache is not None and ref in status_cache:
                        cli_statuses[ref] = status_cache[ref]
                    continue
                cli_statuses[ref] = receipt | dict(checked_at=receipt.get("checked_at") or now.isoformat())
                if ref in discovered:
                    self.discovery_statuses[ref] = cli_statuses[ref] | {"last_run_at": discovered[ref]["last_run_at"]}
                elif status_cache is not None:
                    status_cache[ref] = cli_statuses[ref]
            for account, future in quota_calls.items():
                try:
                    current = future.result()
                except Exception as exc:
                    current = dict(status="unavailable", error=_text(exc))
                if current.get("status") == "available":
                    self.quotas[account] = current
                else:
                    self.quotas[account] = dict(self.quotas.get(account, {}), status="unavailable",
                                                error=current.get("error"), last_attempt_at=now.isoformat())
        write_json(self.cache.parent / "portal_cli_quotas.json", self.quotas)
        if self.discover_live:
            cli_statuses.update(self.discovery_statuses)
            rows = list(value["rows"])
            paused = self._status_paused()
            for ref, job in discovered.items():
                receipt = self.discovery_statuses.get(ref)
                if not receipt:
                    if not (paused and job["account"] == RATE_LIMITED_ACCOUNT):
                        continue
                    receipt = {"latest_status": "UNKNOWN"}
                rows.append(dict(job=ref.split("/", 1)[1], account=job["account"], job_spec=job,
                                 status=receipt.get("latest_status") or "READ_ERROR",
                                 checked_at=receipt.get("checked_at"), latest_only=True, source_label="Kaggle CLI",
                                 error=receipt.get("error")))
            account_names = tuple(dict.fromkeys((*ACCOUNTS, *profiles)))
            return self._public_snapshot(value | {"rows": rows}, cli_statuses,
                                         account_names=account_names) | {"feeds": feeds}
        return self._public_snapshot(value, cli_statuses)


class PortalState:
    """One refresh at a time, independent of how many browsers are open."""
    def __init__(self, refresh, interval=30, cache=None, *, next_status_retry=None):
        self.refresh = refresh
        self.interval = max(15, interval)
        self.cache = Path(cache) if cache else None
        self.next_status_retry = next_status_retry
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._last_request = float("-inf")
        self._refreshing = False
        self._error = None
        self._started_at = utcnow().isoformat()
        self._value = dashboard.read_json(self.cache) if self.cache else {}
        self._thread = None

    def snapshot(self):
        with self._lock:
            value = deepcopy(self._value)
            value.update(started_at=self._started_at, refreshing=self._refreshing,
                         error=self._error, refresh_interval_seconds=self.interval)
            value.setdefault("updated_at", None)
            value.setdefault("accounts", [dict(account=account, role="compute", quota={}, jobs=[]) for account in ACCOUNTS])
            return value

    def request_refresh(self):
        with self._lock:
            if self._refreshing or time.monotonic() - self._last_request < 10:
                return False
            self._last_request = time.monotonic()
            self._wake.set()
            return True

    def refresh_once(self):
        with self._lock:
            if self._refreshing:
                return False
            self._refreshing = True
            self._wake.clear()
        try:
            value = self.refresh()
            if self.cache:
                write_json(self.cache, value)
            with self._lock:
                self._value = value
                self._error = None
        except Exception as exc:
            with self._lock:
                self._error = _text(exc)
        finally:
            with self._lock:
                self._refreshing = False
        return True

    def _run(self):
        while not self._stop.is_set():
            started = utcnow()
            self.refresh_once()
            wait = self.interval
            if self.next_status_retry is not None:
                retry_at = self.next_status_retry()
                if retry_at is not None and retry_at > started:
                    wait = min(wait, max(0, (retry_at - utcnow()).total_seconds()))
            self._wake.wait(wait)

    def start(self):
        if self._thread is not None:
            raise RuntimeError("The portal refresh worker is already started")
        self._thread = threading.Thread(target=self._run, name="kaggle-portal-refresh", daemon=True)
        self._thread.start()

    def close(self):
        self._stop.set()
        self._wake.set()


class OAuthSmokeConflict(RuntimeError):
    pass


class PortalHandler(BaseHTTPRequestHandler):
    oauth_cookie = "research_portal_oauth"

    def log_message(self, format, *args):
        pass

    def _allowed_host(self):
        return self.headers.get("Host") in (f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}")

    def _respond(self, body, content_type="application/json; charset=utf-8", code=200, headers=()):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self'; frame-ancestors 'none'; base-uri 'none'")
        for key, value in headers:
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, value, code=200, headers=()):
        self._respond(json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8"), code=code, headers=headers)

    def _oauth_action(self, action, respond=None):
        if self.headers.get_content_type() != "application/json":
            return self._json(dict(error="درخواست اتصال باید در قالب JSON باشد."), 415)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 1 <= length <= 1024:
                raise ValueError("اندازهٔ درخواست معتبر نیست.")
            payload = json.loads(self.rfile.read(length))
        except (ValueError, UnicodeError):
            return self._json(dict(error="قالب درخواست اتصال معتبر نیست."), 400)
        try:
            return (respond or self._json)(action(payload))
        except OAuthSmokeConflict as exc:
            return self._json(dict(error=str(exc)), 409)
        except OAuthError as exc:
            return self._json(dict(error=str(exc)), 400)
        except ValueError as exc:
            return self._json(dict(error=_text(exc)), 400)
        except (OSError, KeyError, TypeError):
            return self._json(dict(error="پرتال نتوانست وضعیت اتصال یا آزمون را ثبت کند."), 500)

    def _oauth_snapshot(self):
        oauth = getattr(self.server, "portal_oauth", None)
        accounts = [{"owner": owner, "connected": False} for owner in ACCOUNTS]
        if oauth is None:
            return dict(configured=False, reason="ثبت کلاینت OAuth نزد Kaggle و تنظیم Client ID لازم است.",
                        accounts=accounts, latest_round=None)
        return dict(configured=True, reason=None, accounts=oauth.accounts_snapshot(),
                    latest_round=self.server.oauth_smoke.snapshot())

    def _oauth_callback(self, query):
        oauth = getattr(self.server, "portal_oauth", None)
        result = "error"
        if oauth is not None and self.headers.get("Host") == urlsplit(oauth.redirect_uri).netloc:
            try:
                params = parse_qs(query, max_num_fields=10)
                (state,) = params.get("state", ())
                cookie = SimpleCookie(self.headers.get("Cookie", ""))
                if not state.isascii() or not compare_digest(state, cookie[self.oauth_cookie].value):
                    raise OAuthError("Invalid OAuth browser state")
                codes = params.get("code", [])
                code = codes[0] if len(codes) == 1 and "error" not in params else None
                oauth.finish(state, code)
                result = "connected"
            except (ValueError, CookieError, KeyError, TypeError):
                pass
        self._respond(b"", code=303, headers=(
            ("Location", f"/?view=live&oauth={result}"),
            ("Set-Cookie", f"{self.oauth_cookie}=; Max-Age=0; Path={CALLBACK}; HttpOnly; SameSite=Lax"),
        ))

    def _oauth_post(self, route):
        oauth = getattr(self.server, "portal_oauth", None)
        if oauth is None:
            return self._json(dict(error=self._oauth_snapshot()["reason"]), 503)
        host = urlsplit(oauth.redirect_uri).netloc
        if self.headers.get("Host") != host or self.headers.get("Origin") != f"http://{host}":
            return self._json(dict(error=f"پرتال را در http://{host} باز کن."), 403)

        def owner(payload):
            if not isinstance(payload, dict) or set(payload) != {"owner"}:
                raise OAuthError("صاحب حساب را انتخاب کن.")
            return payload["owner"]

        def connected_response(value):
            url, state = value
            cookie = f"{self.oauth_cookie}={state}; Max-Age={STATE_LIFETIME}; Path={CALLBACK}; HttpOnly; SameSite=Lax"
            return self._json(dict(url=url), headers=(("Set-Cookie", cookie),))

        def apply(payload):
            if route == "/api/oauth/disconnect":
                oauth.disconnect(owner(payload))
            else:
                if payload != {}:
                    raise OAuthError("درخواست آزمون معتبر نیست.")
                try:
                    if route == "/api/oauth/smoke":
                        if not all(row["connected"] for row in oauth.accounts_snapshot()):
                            raise OAuthError("ابتدا اتصال هر شش حساب را کامل کن.")
                        self.server.oauth_smoke.start()
                    else:
                        self.server.oauth_smoke.refresh()
                except RuntimeError:
                    raise OAuthSmokeConflict("آزمون موجود را بررسی کن. ارسال دوباره برای این نوبت انجام نمی‌شود.") from None
            return self._oauth_snapshot()

        if route == "/api/oauth/connect":
            return self._oauth_action(lambda payload: oauth.begin(owner(payload)), connected_response)
        return self._oauth_action(apply)

    def do_GET(self):
        if not self._allowed_host():
            return self._json(dict(error="Invalid local host"), 403)
        parsed = urlsplit(self.path)
        route = unquote(parsed.path)
        if route == CALLBACK:
            return self._oauth_callback(parsed.query)
        if route == "/api/oauth":
            try:
                return self._json(self._oauth_snapshot())
            except (OAuthError, OSError, ValueError):
                return self._json(dict(error="خواندن اتصال OAuth یا وضعیت آزمون ممکن نشد."), 500)
        if route == "/api/status" and self.server.portal_state is not None:
            return self._json(self.server.portal_state.snapshot())
        name = "index.html" if route == "/" else route.lstrip("/")
        if name not in ASSETS:
            return self._json(dict(error="Not found"), 404)
        path = (self.server.static_root / name).resolve()
        if path.parent != self.server.static_root or not path.is_file():
            return self._json(dict(error="Not found"), 404)
        self._respond(path.read_bytes(), mimetypes.guess_type(name)[0] or "application/octet-stream")

    def do_POST(self):
        origins = (f"http://127.0.0.1:{self.server.server_port}", f"http://localhost:{self.server.server_port}")
        if (not self._allowed_host() or self.headers.get("Origin") not in (*origins, None)
                or self.headers.get("Sec-Fetch-Site") == "cross-site"):
            return self._json(dict(error="Only the local portal may send requests"), 403)
        route = urlsplit(self.path).path
        if route in ("/api/oauth/connect", "/api/oauth/disconnect", "/api/oauth/smoke", "/api/oauth/check"):
            return self._oauth_post(route)
        if route == "/api/refresh" and self.server.portal_state is not None:
            return self._json(dict(accepted=self.server.portal_state.request_refresh()), 202)
        return self._json(dict(error="Not found"), 404)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--interval", type=int, default=30)
    parser.add_argument("--round-id", default="20261031t201300z")
    parser.add_argument("--oauth-client-id", help="Public Kaggle OAuth client ID registered for this localhost port")
    args = parser.parse_args(argv)
    root = args.directory.resolve(strict=True)
    if not (root / "index.html").is_file():
        raise ValueError("Portal assets are unavailable")
    reader = SnapshotReader(ROOT, args.round_id, args.cache, discover_live=True)
    state = PortalState(reader, args.interval, args.cache, next_status_retry=lambda: reader.status_retry_at)
    with state_lock(args.cache):
        server = ThreadingHTTPServer(("127.0.0.1", args.port), PortalHandler)
        server.static_root = root
        server.portal_state = state
        if args.oauth_client_id:
            from tools.kaggle_oauth_smoke import OAuthSmoke

            oauth = PortalOAuth(args.oauth_client_id, f"http://localhost:{args.port}{CALLBACK}", ACCOUNTS)
            server.portal_oauth = oauth
            server.oauth_smoke = OAuthSmoke(args.cache.parent / "oauth_smoke", ACCOUNTS, oauth.access_token)
        hostname = "localhost" if args.oauth_client_id else "127.0.0.1"
        print(f"Local research portal http://{hostname}:{args.port}/?view=live", flush=True)
        state.start()
        try:
            server.serve_forever()
        finally:
            state.close()
            server.server_close()


if __name__ == "__main__":
    main()
