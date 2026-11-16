from datetime import datetime, timezone
from hashlib import sha256
import json

import pytest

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


def write_receipt(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(value).encode()
    path.write_bytes(content)
    return dict(path=str(path.resolve()), sha256=sha256(content).hexdigest())


@pytest.fixture
def hosted_finalizer(tmp_path):
    root, work = tmp_path / "repo", tmp_path / "work"
    run = work / "continuous_wang_20261116_v50"
    watcher = run / "hosted_watch_05"
    folder = run / "hosted_review_v4_01"
    capsule = {"path": str(work / "source.bin"), "sha256": "a" * 64}
    objective = {"path": str(work / "objective.json"), "sha256": "b" * 64}
    handoff = write_receipt(run / "handoff.json", dict(
        objective=objective, tasks=[dict(task="3class", input_capsule=capsule), dict(task="4class")]))
    write_receipt(root / "research" / "CONTINUOUS_WANG_HOSTED_HANDOFF_20261116.json",
        dict(schema="continuous_wang_hosted_handoff_registration_v1",
             handoff=dict(path_relative_to_work=str((run / "handoff.json").relative_to(work)),
                          sha256=handoff["sha256"])))
    ref, task = "yasharrs/t11-private", "3class"
    pin = write_receipt(watcher / task / "exact_saved_run.json",
        dict(task=task, ref=ref, version=4, owner="yasharrs", private_gpu=True, handoff=handoff))
    write_receipt(watcher / "status.json", dict(schema="continuous_wang_hosted_watch_v1", handoff=handoff,
        tasks={task: dict(ref=ref, owner="yasharrs", version=4, status="COMPLETE")}))
    proof = dict(schema="continuous_wang_hosted_independent_review_v1", task=task, kaggle_ref=ref, kaggle_version=4,
                 input_capsule=capsule, package_sha256=capsule["sha256"],
                 local_objective_registration=objective, objective=objective["sha256"],
                 whole_version_preserved=True,
                 measured_reports=[
                     dict(repeat_ids=[0], J=1.105, status="scored", actual_native_objective=True, complete_coverage=True),
                     dict(repeat_ids=[0], J=.5, status="native_control_ineligible", actual_native_objective=False,
                          complete_coverage=False),
                     dict(repeat_ids=[0, 1, 2], J=.6, status="scored", actual_native_objective=True, complete_coverage=True),
                 ])
    independent = write_receipt(folder / task / "review.json", proof)
    extension = write_receipt(folder / task / "save_extension.json", dict(
        schema="continuous_wang_save_snapshot_extension_v1", status="verified_append_only_optimizer_and_native_evidence",
        task=task, ref=ref, child_version=4, child_review=independent, child_exact=pin))
    status = dict(schema="continuous_wang_hosted_snapshot_finalizer_v1",
                  inputs=dict(handoff=handoff, child_watch=str(watcher), version=4),
                  tasks={task: dict(status="independently_verified", independent=independent, continuation=extension)})
    return root, folder / "status.json", status, proof


def test_active_hosted_finalizer_replays_and_verifies_exact_task(hosted_finalizer):
    root, path, status, _ = hosted_finalizer
    task = status["tasks"]["3class"]
    verified = dict(task)
    task["status"] = "replaying_native_evidence"
    write_receipt(path, status)
    t11, w0 = local_fit_rows(root, datetime.now(timezone.utc))
    assert "نسخهٔ 4 · بازپخش شواهد برای بازبینی مستقل" in t11["stage"]
    assert "بازپخش شواهد" not in w0["stage"]
    assert t11["status"] == "pending"
    task["status"] = "requires_review"
    write_receipt(path, status)
    t11, _ = local_fit_rows(root, datetime.now(timezone.utc))
    assert "تأیید مستقل به بررسی نیاز دارد" in t11["stage"]
    assert "بازپخش شواهد" not in t11["stage"]
    status["tasks"]["3class"] = verified
    write_receipt(path, status)
    t11, w0 = local_fit_rows(root, datetime.now(timezone.utc))
    assert "نسخهٔ 4 بازبینی مستقل شد" in t11["stage"]
    assert "بهترین هزینهٔ تک‌تکراری 1.1050" in t11["stage"]
    assert "بازبینی مستقل شد" not in w0["stage"]
    assert t11["status"] == "pending" and t11["attempts_complete"] == 1


@pytest.mark.parametrize("mismatch", ["receipt_digest", "pin_digest", "handoff", "child_watch", "version", "review_ref"])
def test_hosted_finalizer_ignores_unbound_or_foreign_evidence(hosted_finalizer, mismatch):
    root, path, status, proof = hosted_finalizer
    task = status["tasks"]["3class"]
    if mismatch == "receipt_digest":
        task["independent"]["sha256"] = "0" * 64
    elif mismatch == "pin_digest":
        attached = path.parent / "3class" / "save_extension.json"
        extension = json.loads(attached.read_bytes())
        extension["child_exact"]["sha256"] = "0" * 64
        task["continuation"] = write_receipt(attached, extension)
    elif mismatch == "handoff":
        status["inputs"]["handoff"]["sha256"] = "0" * 64
    elif mismatch == "child_watch":
        status["inputs"]["child_watch"] = str(root / "hosted_watch_05")
    elif mismatch == "version":
        status["inputs"]["version"] = 3
    else:
        proof["kaggle_ref"] = "other/foreign"
        task["independent"] = write_receipt(path.parent / "3class" / "review.json", proof)
        attached = path.parent / "3class" / "save_extension.json"
        extension = json.loads(attached.read_bytes())
        extension["child_review"] = task["independent"]
        task["continuation"] = write_receipt(attached, extension)
    write_receipt(path, status)
    t11, _ = local_fit_rows(root, datetime.now(timezone.utc))
    assert "بازبینی مستقل شد" not in t11["stage"]
    assert "1.1050" not in t11["stage"]
