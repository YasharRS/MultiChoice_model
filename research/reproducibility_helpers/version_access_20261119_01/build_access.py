"""Create a read-only access index; never fits, submits, or modifies model assets."""
import hashlib
import html
import json
from pathlib import Path

B = Path(r"C:\Users\YRS\Documents\ChatGPT\Multi alternative decision making project")
OLD = Path(r"C:\Users\YRS\Documents\ChatGPT\Multi Alternative Decision-Making")
R = OLD / "Multichoice_goal38_restart"
O = B / "output/filtered_wang_fit_20261118_01"
DEST = O / "version_access_01"


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def small_pin(path):
    p = Path(path)
    item = {"path": str(p), "exists_local": p.is_file()}
    if p.is_file():
        item["bytes"] = p.stat().st_size
        if p.stat().st_size <= 2_000_000:
            item["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    return item


def inventory_files(obj):
    if isinstance(obj, dict):
        if "local_path" in obj and isinstance(obj["local_path"], str):
            yield obj
        else:
            for value in obj.values():
                yield from inventory_files(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from inventory_files(value)


def link(pin, label):
    return '<a href="{}">{}</a>'.format(
        html.escape(Path(pin["path"]).as_uri(), quote=True), html.escape(label)
    )


def main():
    specs = [
        ("supplied_K3", "نسخهٔ ارسالی شما — سه‌کلاسه", "K3j2/3class/intrinsic_native_review_01/verified_bank.json",
         "Original t11 connector with shared class gains [1, exp(.05), exp(-.05)]. Working identity 15f76e... is composite, NOT the full rank-one experimental head."),
        ("latest_K3", "نسخهٔ جدید — سه‌کلاسه", "K3_half_tau24_collector_recovery_02/native_review_01/verified_bank.json",
         "Base connector plus half-amplitude shared rank-one correction; same class gains; excitatory membrane time constant 24 ms. Half correction does NOT mean halving all weights."),
        ("supplied_W0", "نسخهٔ ارسالی شما — چهارکلاسه", "W0j2/4class/intrinsic_native_review_01/verified_bank.json",
         "Frozen W0 connector; all class multipliers 1. Candidate physiological parameters are in the selected native record."),
        ("latest_W0", "نسخهٔ جدید — چهارکلاسه", "W0_post_R3_GP_retry_finalizer_01/native_review_01/verified_bank.json",
         "Same W0 connector and input as supplied_W0; different physiological Wang parameter point."),
    ]
    rows = []
    for key, label, relative, note in specs:
        path = O / relative
        bank = load(path)
        candidate = bank["records"][1]
        inventory_pin = bank["inventory"]
        inv = load(inventory_pin["path"])
        files = list(inventory_files(inv.get("files", inv)))
        missing = [x["local_path"] for x in files if not Path(x["local_path"]).is_file()]
        deployment = small_pin(bank["deployment"]["path"])
        notebook = small_pin(Path(deployment["path"]).with_name("fit.ipynb"))
        rows.append({
            "key": key, "label": label, "method": note,
            "bank": small_pin(path), "selected_record_id": candidate.get("id"),
            "selected_record_index": 1, "physical_trial_identity": candidate.get("physical_trial_identity"),
            "parameters": candidate.get("intrinsic_parameters"),
            "class_gain_spec": candidate.get("class_gain_spec"),
            "endpoints": candidate["endpoints"], "source_identity": bank.get("source_identity"),
            "deployment": deployment, "runner_notebook": notebook,
            "producer": bank.get("source"), "inventory": inventory_pin,
            "listed_local_files": len(files), "present_listed_files": len(files) - len(missing),
            "missing_listed_files": missing, "backup_complete_recorded": inv.get("backup_complete"),
            "native_output_directory": inv.get("local_directory"),
        })
    shared_root = OLD / "work/kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z"
    shared = {
        "t11_original_input_capsule": OLD / "work/continuous_wang_20261116_v50/independent_Kaggle_notebooks_02/t11_wang_fit_v50_input.bin",
        "W0_original_input_capsule": OLD / "work/continuous_wang_20261116_v50/independent_Kaggle_notebooks_02/W0_wang_fit_v50_input.bin",
        "K3_base_connector": OLD / "work/kaggle_parallel_vision/20261031t201300z-incumbent-wang-20261103t103824z/portable/human_evidence/source_0/head.npy",
        "W0_base_connector": OLD / "work/iterative_human_fit/20261031t201300z/frozen_case_capsules/4class-trained/mapping.npz",
        "K3_half_connector": O / "shared_K3_rank_one_half_preparation_01/inputs/candidate_shared_head.npy",
        "K3_half_evidence": O / "shared_K3_rank_one_half_preparation_01/inputs/candidate_DATA_evidence.npy",
        "K3_half_input_manifest": O / "shared_K3_rank_one_half_preparation_01/inputs/export_manifest.json",
        "K3_original_evidence": O / "shared_K3_connector_native_input_01/original_technical_evidence.npz",
        "K3_working_reference_identity": O / "K3_exploratory_working_reference_01/working_reference.json",
        "W0_connector_lock": O / "W0_intrinsic_head_lock_01/bridge_lock.json",
        "K3_frozen_SNN_weights": shared_root / "input_weights/3class/checkpoint-616ebd934558704b008775f0004190416cc52743733284bab47b030aded5a966.net",
        "W0_frozen_SNN_weights": shared_root / "input_weights/4class/checkpoint-295e4889600b15f6f86ed8dee88c305fce7e50600f6c3e4242073087acf0d54b.net",
        "K3_RFF_basis": shared_root / "3class_portable/evidence_inputs/mapping.npz",
        "W0_RFF_basis": shared_root / "4class_portable/evidence_inputs/mapping.npz",
        "K3_features": OLD / "work/pooled_human_fit_20261101/human_spike_bridge_inputs_01/3class/frozen_phi.npy",
        "W0_features": OLD / "work/pooled_human_fit_20261101/human_spike_bridge_inputs_01/4class/frozen_phi.npy",
        "K3_confidence_maps": O / "interim_R3_confidence_01/3class_maps.json",
        "W0_confidence_maps": O / "interim_R3_confidence_01/4class_maps.json",
        "K3_filtered_behavior_private_local": B / "output/behavioral_DT3_C1_20261118_01/data/behavioral_3class_DT3_C1.csv",
        "W0_filtered_behavior_private_local": B / "output/behavioral_DT3_C1_20261118_01/data/behavioral_4class_DT3_C1.csv",
        "K3_fitting_target": O / "3class/target.json",
        "W0_fitting_target": O / "4class/target.json",
        "error_comparison": O / "two_versions_error_and_readiness_02/comparison.json",
        "supplied_figures_directory": O / "latest_joint_native_figures_02/manifest.json",
        "latest_figures_report": O / "requested_best_complete_panels_01/report.json",
    }
    shared = {k: small_pin(v) for k, v in shared.items()}
    assert not any(x["missing_listed_files"] for x in rows)
    assert all(x["exists_local"] for x in shared.values())
    assert all(x["runner_notebook"]["exists_local"] for x in rows)
    report = {
        "schema": "four_raw_wang_versions_local_access_v1", "checked_date": "2026-11-19",
        "repository": "https://github.com/YasharRS/MultiChoice_model/tree/codex/goal38-prototype-restart-20261111",
        "versions": rows, "shared_assets": shared,
        "scope": {
            "new_model_runs": 0, "kaggle_submissions": 0, "goal_created_or_resumed": False,
            "large_payloads_copied": False,
            "inventory_check": "Physical file presence only in this index; existing SHA pins retained; no new hash pass over all large payloads.",
            "saved_endpoints_to_plots_previously_reproduced": True,
            "clean_machine_end_to_end_reproduction_tested": False,
            "full_SNN_training_repeated": False,
            "git_clone_contains_all_assets": False,
            "private_Kaggle_remote_assets_freshly_verified": False,
            "raw_human_rows_in_this_index": False,
        },
        "method_correction": "K3j2 composite working identity 15f76e... is original t11 evidence plus class gains; it is not the separate full rank-one experimental connector. Numerical errors in the prior comparison are unchanged.",
        "interpretation": "Both use actual raw Wang decisions. Latest is preferred by accuracy+DT cost, not confidence. Supplied versions have lower frozen-map confidence error; neither version dominates every endpoint or is an accepted final fit.",
    }
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / "access.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    sections = []
    for row in rows:
        links = " · ".join(link(row[k], label) for k, label in [
            ("bank", "پارامترها و هویت مدل"), ("runner_notebook", "نوت‌بوک ثبت‌شده"),
            ("endpoints", "خروجی خام تصمیم‌ها"), ("inventory", "فهرست تمام فایل‌های اجرا"),
            ("deployment", "تنظیمات و ورودی‌های اجرا")])
        sections.append('<section><h2>{}</h2><p>{}</p><p>{}</p><p>فایل‌های موجود: {} از {}</p><details><summary>پارامترهای خود ونگ</summary><pre dir="ltr">{}</pre></details></section>'.format(
            html.escape(row["label"]), html.escape(row["method"]), links,
            row["present_listed_files"], row["listed_local_files"],
            html.escape(json.dumps(row["parameters"], ensure_ascii=False, indent=2))))
    assets = "".join('<li>{} — {} bytes</li>'.format(link(v, k), v.get("bytes", "?")) for k, v in shared.items())
    page = '''<!doctype html><html lang="fa" dir="rtl"><meta charset="utf-8"><title>دسترسی به چهار نسخهٔ ونگ</title>
<style>body{font:17px/1.8 Tahoma,sans-serif;max-width:1050px;margin:32px auto;padding:0 20px;background:#f7f8fa;color:#17283b}section{background:white;border:1px solid #ddd;border-radius:10px;padding:18px;margin:18px 0}h1{font-size:27px}h2{font-size:21px}a{color:#006b91}pre{font-size:13px;overflow:auto;background:#f4f5f7;padding:12px}li{overflow-wrap:anywhere}p{overflow-wrap:anywhere}</style>
<h1>فایل‌های نسخهٔ ارسالی شما و نسخهٔ جدید</h1>
<p>هر چهار حالت خروجی واقعی مدار ونگ‌اند. جدیدها بر اساس هزینهٔ دقت و DT انتخاب شده‌اند؛ اطمینان در این هزینه نیست. نسخهٔ ارسالی شما اطمینان بهتری دارد. هیچ‌کدام در همهٔ معیارها برنده یا فیت نهایی پذیرفته‌شده نیست.</p>
<p><b>GitHub همهٔ فایل‌ها را ندارد.</b> این فهرست به فایل‌های موجود روی همین رایانه لینک می‌دهد. بازسازی نمودارها از خروجی ذخیره‌شده بررسی شده؛ بازتولید کامل روی رایانهٔ تازه و آموزش دوبارهٔ SNN آزمایش نشده است. نوت‌بوک‌ها نسخهٔ ثبت‌شدهٔ اجرا هستند؛ برای اجرای تازه به ورودی‌های خصوصی و محیط GPU سازگار نیاز دارند.</p>
<p>اصلاح توضیح قبلی: K3j2 اتصال اصلی t11 با ضرایب مشترک کلاس‌هاست؛ هویت مرکب 15f76e… به‌معنی اتصال آزمایشیِ رتبه‌یک کامل نیست. نسخهٔ جدید K3 نصفِ اصلاح رتبه‌یک را اضافه می‌کند. اعداد خطا تغییر نکرده‌اند.</p>
''' + "".join(sections) + '<h2>وزن‌ها، ویژگی‌ها، ورودی‌ها و گزارش‌ها</h2><ul>' + assets + '</ul><p>تاریخ بررسی: ۱۹ نوامبر ۲۰۲۶. هیچ برازش یا ارسال تازه‌ای انجام نشد.</p></html>'
    (DEST / "access.html").write_text(page, encoding="utf-8")
    pointer = {"schema": report["schema"], "access_index": small_pin(DEST / "access.html"),
               "machine_index": small_pin(DEST / "access.json"), "method_correction": report["method_correction"],
               "git_clone_contains_all_assets": False, "clean_machine_reproduction_tested": False}
    (R / "research/RAW_WANG_VERSION_ACCESS_20261119.json").write_text(json.dumps(pointer, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    archive = R / "research/reviews/version_access_20261119_01"
    archive.mkdir(parents=True, exist_ok=True)
    for name in ("access.json", "access.html"):
        (archive / name).write_bytes((DEST / name).read_bytes())
    print(json.dumps({"index": str(DEST / "access.html"), "counts": [(r["key"], r["present_listed_files"]) for r in rows], "all_shared_assets_present": True}))


if __name__ == "__main__":
    main()
