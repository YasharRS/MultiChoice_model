from datetime import datetime, timezone
from hashlib import sha256
import json

from tools.continuous_wang_portal import local_fit_rows


def test_distinguishes_archive_pending_and_measured_current_runs(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    status = tmp_path / "work" / "continuous_wang_20261116_v50" / "controller" / "status.json"
    status.parent.mkdir(parents=True)
    status.write_text(json.dumps({
        "schema": "continuous_wang_controller_v1",
        "tasks": {
            "3class": dict(measured_R1_count=14, pending_R1_count=3, best_measured_R1_J=1.0824,
                           jobs=[dict(kaggle="QUEUED")] * 3),
            "4class": dict(measured_R1_count=16, pending_R1_count=1, best_measured_R1_J=1.21,
                           latest_R1_J=1.23, jobs=[dict(status="R1_cost_received"), dict(kaggle="RUNNING")]),
        },
    }), encoding="utf-8")
    t11, w0 = local_fit_rows(root, datetime.now(timezone.utc))
    assert t11["attempts_complete"] == 0 and "14 آرشیوی" in t11["stage"] and "3 در صف GPU" in t11["stage"]
    assert w0["attempts_complete"] == 1 and "15 آرشیوی" in w0["stage"] and "1.2300" in w0["stage"]
    assert t11["status"] == w0["status"] == "pending"


def test_hosted_ready_card_changes_only_with_bound_exact_observation(tmp_path):
    root, work = tmp_path / "repo", tmp_path / "work"
    (root / "research").mkdir(parents=True)
    work.mkdir()
    manifest = work / "handshake.json"
    manifest.write_text(json.dumps({"tasks": [{"task": "3class"}, {"task": "4class"}]}), encoding="utf-8")
    digest = sha256(manifest.read_bytes()).hexdigest()
    (root / "research" / "CONTINUOUS_WANG_HOSTED_HANDOFF_20261116.json").write_text(json.dumps({
        "schema": "continuous_wang_hosted_handoff_registration_v1",
        "execution": {"t11_account": "yasharrs", "W0_account": "hmohammadi03"},
        "handoff": {"path_relative_to_work": manifest.name, "sha256": digest},
    }), encoding="utf-8")
    t11, w0 = local_fit_rows(root, datetime.now(timezone.utc))
    assert t11["status"] == w0["status"] == "pending"
    assert "hmohammadi03" in w0["title"]

    status = work / "continuous_wang_20261116_v50" / "hosted_watch_01" / "status.json"
    status.parent.mkdir(parents=True)
    status.write_text(json.dumps({"schema": "continuous_wang_hosted_watch_v1", "handoff": {"sha256": digest},
                                  "tasks": {"4class": {"owner": "yshahir", "version": 1, "status": "RUNNING",
                                                       "gpu_samples": [], "provisional_scores": [{"J": 1.25}]}}}),
                      encoding="utf-8")
    _, w0 = local_fit_rows(root, datetime.now(timezone.utc))
    assert w0["title"] == "W0 چهارکلاسه · yshahir"
    assert w0["status"] == "running" and "منتظر نمونهٔ GPU" in w0["stage"]
    assert "هزینهٔ موقت 1.2500" in w0["stage"]

    retry = status.parent.parent / "hosted_watch_02" / "status.json"
    retry.parent.mkdir()
    ref = "yasharrs/t11-private"
    retry.write_text(json.dumps({"schema": "continuous_wang_hosted_watch_v1", "handoff": {"sha256": digest},
                                 "tasks": {"3class": {"version": None, "status": "awaiting_new_saved_version",
                                                      "requested_ref": ref}}}),
                     encoding="utf-8")
    t11, _ = local_fit_rows(root, datetime.now(timezone.utc))
    assert "منتظر ذخیرهٔ نسخهٔ اجرایی بعدی" in t11["stage"]

    legacy = retry.parent.parent / "controller" / "status.json"
    legacy.parent.mkdir()
    legacy.write_text(json.dumps({"schema": "continuous_wang_controller_v1", "tasks": {
        "3class": {"jobs": [dict(status="R1_cost_received")] * 3},
        "4class": {"jobs": [dict(status="R1_cost_received"), dict(status="native_controls_infeasible"),
                            dict(status="native_controls_infeasible")]},
    }}), encoding="utf-8")
    t11, w0 = local_fit_rows(root, datetime.now(timezone.utc))
    assert "3 امتیاز تأییدشده، 0 رد" in t11["stage"]
    assert "1 امتیاز تأییدشده، 2 رد" in w0["stage"]
    assert t11["attempts_complete"] == w0["attempts_complete"] == 0

    (root / "research" / "CONTINUOUS_WANG_HOSTED_V2_REVIEW_20261117.json").write_text(json.dumps({
        "schema": "continuous_wang_hosted_v2_saved_snapshot_review_v1", "tasks": {
            "3class": dict(ref=ref, version=2, attempts={"R1": {"costs": [{"J": 1.23}, {"J": 1.101344}]}}),
            "4class": dict(ref="yshahir/different", version=2, attempts={"R1": {"costs": [{"J": 1.25}]}}),
        },
    }), encoding="utf-8")
    t11, w0 = local_fit_rows(root, datetime.now(timezone.utc))
    assert "نسخهٔ 2 بازبینی شد، بهترین هزینهٔ تک‌تکراری 1.1013" in t11["stage"]
    assert "بازبینی شد" not in w0["stage"]
    assert t11["attempts_complete"] == 0

    newest = status.parent.parent / 'hosted_watch_03' / '3class'
    target = newest / 'artifact_inventory' / 'hosted-3class.json'
    target.parent.mkdir(parents=True)
    (newest / 'exact_saved_run.json').write_text(json.dumps(dict(task='3class', owner='yasharrs', ref=ref,
        version=3, private_gpu=True, handoff={'sha256': digest})), encoding='utf-8')
    data = dict(schema='vision_artifact_inventory_v1', job='hosted-3class', ref=ref, account='yasharrs',
                version_number=3, listing_stale=False, downloaded_files=175, available_files=1226,
                backup_complete=False, files=['large inventory attachment' * 40960])
    target.write_text(json.dumps(data), encoding='utf-8')
    assert target.stat().st_size > 1024 * 1024
    t11, w0 = local_fit_rows(root, datetime.now(timezone.utc))
    assert 'نسخهٔ 3 دریافت فایل‌ها 175/1226' in t11['stage'] and t11['status'] == 'pending'
    assert '175/1226' not in w0['stage']
    target.write_text(json.dumps(dict(data, version_number=2)), encoding='utf-8')
    t11, _ = local_fit_rows(root, datetime.now(timezone.utc))
    assert '175/1226' not in t11['stage']

    (root / 'research' / 'CONTINUOUS_WANG_HOSTED_V3_REVIEW_20261117.json').write_text(json.dumps({
        'schema': 'continuous_wang_hosted_saved_snapshot_review_v1', 'tasks': {
            '3class': dict(ref=ref, version=3, attempts={'R1': {'costs': [{'J': 1.09}]}}),
        },
    }), encoding='utf-8')
    (newest.parent / 'status.json').write_text(json.dumps({
        'schema': 'continuous_wang_hosted_watch_v1', 'handoff': {'sha256': digest},
        'tasks': {'3class': dict(ref=ref, owner='yasharrs', version=3, status='COMPLETE')},
    }), encoding='utf-8')
    t11, _ = local_fit_rows(root, datetime.now(timezone.utc))
    assert 'نسخهٔ 3 بازبینی مستقل شد' in t11['stage'] and '1.0900' in t11['stage']
    assert 'نسخهٔ 2 بازبینی شد' not in t11['stage']
