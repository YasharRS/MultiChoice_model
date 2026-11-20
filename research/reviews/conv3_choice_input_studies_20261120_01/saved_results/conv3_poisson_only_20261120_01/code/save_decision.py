"""Persist the user's Poisson-only decision and an independently verified snapshot.

No network is imported, built, launched, or run. Original comparison artifacts
are immutable; the current decision and selected input packet are saved apart.
"""
from datetime import datetime, timezone
from hashlib import file_digest
import importlib.util
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT/"output/poisson_input_comparison_20261120_01"
SAVE = ROOT/"saved_results/conv3_poisson_only_20261120_01"
DECISION_ID = "conv3_positive_weight_zero_bias_poisson_only_20261120_01"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf-8")


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def ref(path):
    path = Path(path)
    return dict(path=str(path), sha256=digest(path), bytes=path.stat().st_size)


def copy_verified(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    assert digest(source) == digest(destination)


def main():
    SAVE.mkdir(parents=True, exist_ok=True)
    assert not (SAVE/"decision.json").exists(), "Do not overwrite a saved decision; use a new version."
    receipt = read(SOURCE/"analysis_receipt.json")
    assert receipt["status"] == "complete_verified"
    assert receipt["new_Wang_builds"] == receipt["new_Wang_runs"] == 0
    status = read(ROOT/"work/poisson_input_comparison_20261120_01/analysis_status.json")
    original_archive = Path(status["archive"])
    assert digest(original_archive) == status["archive_sha256"]
    copy_verified(original_archive, SAVE/"comparison_archive.zip")
    with zipfile.ZipFile(SAVE/"comparison_archive.zip") as z:
        assert z.testzip() is None
    manifest = read(SOURCE/"delivery_manifest.json")
    for item in manifest["files"]:
        assert digest(SOURCE/item["path"]) == item["sha256"], item["path"]
    copy_verified(SOURCE/"delivery_manifest.json", SAVE/"evidence/delivery_manifest.json")
    for name in ("analysis_receipt.json", "comparison_all_conditions.csv", "by_noise_all_conditions.csv",
                 "MonteCarlo_convergence.csv", "count_moment_checks.csv", "numeric_review.json", "figure_QA.json"):
        copy_verified(SOURCE/name, SAVE/"evidence"/name)
    copy_verified(SOURCE/"poisson_vs_gaussian_inputs.pdf", SAVE/"poisson_vs_gaussian_inputs.pdf")
    copy_verified(SOURCE/"handoff/dry_run_compatibility.json", SAVE/"input_packet/dry_run_compatibility.json")
    copy_verified(SOURCE/"handoff/input_generator.py", SAVE/"input_packet/input_generator.py")
    spec = importlib.util.spec_from_file_location("saved_poisson_generator", SAVE/"input_packet/input_generator.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    summaries, packet_checks = {}, []
    for task in ("3class", "4class"):
        info = read(SOURCE/task/"report.json")
        size = info["native_population_size"]
        selected = {mode: next(r for r in info["summaries"] if r["mu0"] == 1 and r["population_size"] == size and r["mode"] == mode)
                    for mode in ("poisson_only", "gaussian_poisson", "mean_matched_poisson")}
        summaries[task] = dict(images=info["images"], classes=info["classes"], native_total_neurons=len(info["classes"])*1000,
            native_selective_pool_size=size, selected_mode="poisson_only", reference_mu0=1,
            primary_repeats_per_image=4096, comparison=selected,
            Gaussian_rectification_mean_drift_percent=info["audits"]["1.0"]["rectification_expected_mean_increase_fraction"]*100,
            model_sha256=info["source_model_sha256"], source_input_sha256=info["source_input_sha256"])
        packet = SAVE/"input_packet"/task
        for name in ("input_capsule.npz", "poisson_only_batch_000.npz"):
            copy_verified(SOURCE/"handoff"/task/name, packet/name)
        for name in ("pooled_zero_bias_weights.npz", "pooled_zero_bias_pools.json"):
            copy_verified(SOURCE/"source_model"/task/name, SAVE/"source_model"/task/name)
        cap = module.load_capsule(packet/"input_capsule.npz")
        ids = np.arange(info["images"])
        rates = module.bin_rates(cap, ids, 0, mode="poisson_only", mu0=1, sigma_hz=0)
        np.testing.assert_array_equal(rates, module.bin_rates(cap, ids, 17, mode="poisson_only", mu0=1, sigma_hz=0))
        np.testing.assert_allclose((rates*module.SECONDS[None, :, None]).sum(1),
                                   cap["weighted_first_event_by_bin"].sum(1), rtol=0, atol=1e-12)
        np.savez_compressed(packet/"poisson_only_rates_all_images.npz", rates_hz_by_visual_bin=rates,
            image_indices_0=ids, classes=cap["classes"], source_id=cap["source_id"],
            bin_edges_ms=module.TICK_EDGES*module.DT_MS, mu0=np.array(1.), sigma_hz=np.array(0.),
            mode=np.array("poisson_only"), already_physical_Hz=np.array(True),
            requires_additional_gain=np.array(False), requires_additional_time_compensation=np.array(False))
        with np.load(packet/"poisson_only_batch_000.npz", allow_pickle=False) as z:
            np.testing.assert_array_equal(z["rates_hz"], module.materialize_schedule(cap, np.arange(20), 0, mode="poisson_only", sigma_hz=0))
            # The historical dual-mode sample stored sigma=0 for this mode.
            assert z["sigma_hz"].item() == 0 and not z["requires_additional_gain"].item()
        packet_checks.append(dict(task=task, all_images=info["images"], shape=list(rates.shape), mode="poisson_only",
            sigma_hz=0, rates_deterministic_across_repeats=True, dose_preserved=True,
            first_native_batch_matches_verified_comparison=True, minimum_rate_hz=float(rates.min()), maximum_rate_hz=float(rates.max()),
            maximum_tick_probability=float(rates.max()*.0001)))
    time_utc = datetime.now(timezone.utc).isoformat()
    policy = read(ROOT/"FIT_POLICY_CURRENT.json")
    old_policy_refs = {name: ref(ROOT/name) for name in ("FIT_POLICY_CURRENT.json", "THRESHOLD_FIT_CURRENT.json", "K3_HYBRID_CURRENT.json", "K3_PARALLEL_CURRENT.json")}
    decision = dict(schema="user_confirmed_visual_input_decision_v1", decision_id=DECISION_ID,
        decision_date="2026-11-20", recorded_at_utc=time_utc, authority="explicit_user_choice",
        user_confirmation="باشه فقط با پواسون پیش بریم. این موارد رو لاگ کن و دخیره کن که از دست نره. قدم بعدی رو چطور پیش بریم؟",
        selected_mode="poisson_only", gaussian_enabled=False, selected_sigma_hz=0,
        mu0_starting_value=1, mu0_is_calibrated_for_Wang=False,
        model=dict(layer="conv3", positive_weights=True, bias=0, neurons_and_weights_frozen=True,
                   shared_model_across_all_noise_levels=True, all_option_pools_read_simultaneously=True,
                   option_or_noise_specific_rate_bias=False, per_noise_runtime_neuron_switching=False),
        input=dict(formula="rate_Hz = mu0 * sum(weighted_first_events_in_bin) / actual_bin_duration_seconds",
                   per_neuron_independent_Poisson_sources=True, time_step_ms=.1, stimulus_on_ms=50,
                   stimulus_off_ms=550, simulation_duration_ms=3000, visual_bins=30,
                   rate_units="Hz per selective Wang neuron", nonselective_sensory_rate=0,
                   rates_are_already_physical_Hz=True, additional_gain_or_time_compensation=False,
                   padded_slots_and_times_outside_stimulus_zero=True),
        scientific_basis="Poisson-only preserves the trained Softmax choice fit with lower Brier; Gaussian improves a different largest-input-frequency proxy and changes the mean through rectification. These are not Wang outputs.",
        tasks=summaries, original_comparison=ref(SOURCE/"analysis_receipt.json"),
        source_archive=ref(original_archive), saved_archive=ref(SAVE/"comparison_archive.zip"),
        saved_input_packet=str(SAVE/"input_packet"), existing_fit_policy=policy,
        related_existing_policy_pointers=old_policy_refs,
        status="selected_input_frozen_technical_interface_verified_native_calibration_pending",
        native_Wang_builds_in_this_branch=0, native_Wang_runs_in_this_branch=0,
        actual_Wang_choice_predictions_available=False, actual_Wang_DT_RT_available=False,
        archived_alternative="Gaussian+Poisson retained solely as historical comparison evidence; excluded from selected packet rates and the proposed next run",
        scope="local durable project record and proposed next steps; no native run or remote publication launched")
    write(SAVE/"decision.json", decision)
    plan = dict(schema="proposed_poisson_only_native_next_steps_v1", decision_id=DECISION_ID,
        status="proposal_not_launched", execution_started=False, remote_jobs_launched=0,
        objective="Calibrate the selected physical Poisson input against native Wang choices, while preserving the fixed Conv3 neurons and weights.",
        invariant="No Gaussian, no bias, no new class/noise-specific neuron groups, no extra gains or duration conversion.",
        stages=[
            dict(stage=1, name="balanced_native_pilot", status="proposed",
                 scope="Balanced subset covering every class and all five noise levels in both tasks; full physical timeline remains 3000 ms.",
                 proposed_images_per_class_noise=4, task_images={"3class":60,"4class":80},
                 independent_neural_repeats_per_image=3,
                 parameter_to_vary="one shared positive mu0 per task, identical for all images/classes/noises within that task",
                 starting_gain_grid=[.25,.5,1,2,4], allow_range_extension_only_if_required=True,
                 other_parameters="Use one explicitly declared native baseline and one fixed decision threshold during gain comparison; keep circuit, background, geometry, offsets and confidence mappings fixed.",
                 checks=["native rate delivery matches saved packet exactly once", "numerical stability", "stimulus sensitivity", "premature decisions", "ties and timeouts", "per-option decisions", "seed independence"],
                 selection_warning="This pilot diagnoses operation and gain range; it does not accept a full behavioral fit."),
            dict(stage=2, name="all_image_choice_comparison", status="proposed",
                 scope="All 540 and 720 images; at least three actual independent neural repeats for each shortlisted gain identity.",
                 outputs=["per-image choice fractions and full confusion", "accuracy and choice bias by class and noise", "equally weighted class-by-noise accuracy MAE", "full human choice-distribution Brier and Pearson r", "ties/timeouts and Monte Carlo uncertainty"],
                 optimization_scope="choices first; no new neuron/weight training and no DT/RT fitting"),
            dict(stage=3, name="confirm_one_frozen_identity_per_task", status="proposed",
                 scope="At least 10 actual independent native neural repeats per image for the final candidate, retaining all images and required circuit controls.",
                 rule="Global decision-threshold fitting, if later needed, follows the existing registered policy and is attributed separately from mu0 changes; no class/noise-specific thresholds.",
                 limitation="A choice-only result is not joint choice+DT acceptance. Final joint acceptance/stopping remains governed by the unchanged FIT_POLICY_CURRENT policy; no confidence or RT fit is implied.")],
        reason_for_next_stage="Input statistics and interface are ready; only actual native dynamics can establish the useful mu0 and circuit choice quality.",
        existing_fit_policy_pointer=old_policy_refs["FIT_POLICY_CURRENT.json"])
    write(SAVE/"next_steps.json", plan)
    (SAVE/"README_FA.txt").write_text(
        "ثبت تصمیم کاربر — فقط پواسون — ۲۰ نوامبر ۲۰۲۶\n\n"
        "انتخاب قطعی این مرحله: فقط پواسون؛ گاوسی خاموش و sigma=0. همان مدل Conv3 با وزن‌های مثبت، بایاس صفر و نورون‌های ثابت استفاده می‌شود.\n"
        "گروه‌های همهٔ گزینه‌ها هم‌زمان خوانده می‌شوند. مدل بین نویزهای ۶۸، ۷۴، ۸۰، ۸۶ و ۹۲ درصد مشترک است؛ نورون یا وزنِ مخصوص نویز در زمان اجرا عوض نمی‌شود.\n"
        "تمام ۵۴۰ تصویر سه‌کلاسه و ۷۲۰ تصویر چهارکلاسه حفظ شدند.\n\n"
        "نتیجهٔ مقایسه در mu0=1، sigma_gaussian=4 Hz و ۴۰۹۶ تکرار به‌ازای تصویر:\n"
        "سه‌کلاسه: r خوانش Softmax فقط پواسون 0.9253478402، گاوسی+پواسون 0.9223270712.\n"
        "چهارکلاسه: r خوانش Softmax فقط پواسون 0.9542001161، گاوسی+پواسون 0.9524118909.\n"
        "سه‌کلاسه: r فراوانی برندهٔ جریان فقط پواسون 0.8271322771، گاوسی+پواسون 0.8794489014.\n"
        "چهارکلاسه: r فراوانی برندهٔ جریان فقط پواسون 0.9430803649، گاوسی+پواسون 0.9515103172.\n"
        "این دو تعریف همبستگی متفاوت‌اند و خروجی انتخاب ونگ نیستند. صفرکردن نرخ‌های منفی گاوسی، میانگین را ۶٫۸۳ و ۷٫۵۸ درصد بالا برد؛ کنترل میانگین همسان در آرشیو محفوظ است.\n\n"
        "mu0=1 مقدار شروع و مرجع مقایسه است، نه بهرهٔ کالیبره‌شدهٔ ونگ. نرخ هر بازه از تقسیم رویداد وزن‌دار بر مدت واقعی بازه و اعمال یک‌بارهٔ mu0 ساخته شده و Hz به‌ازای هر نورون انتخابی است.\n"
        "هر نورون باید اسپایک پواسونی مستقل دریافت کند؛ نرخ‌های فقط پواسون برای یک تصویر بین تکرارها ثابت‌اند و تصادفی‌بودن اسپایک از RNG مستقل مدار می‌آید. نرخ را دوباره گاوسی نکنید و بهره/تقسیم زمانی را تکرار نکنید.\n"
        "dt=0.1 ms، محرک 50..550 ms، طول اجرای آتی 3000 ms. جمعیت‌های انتخابی 360 و 480 و کل نورون‌ها 3000 و 4000 هستند. ورودی حسی NS، جای خالی و بیرون پنجره صفر است.\n\n"
        "وضعیت: قالب، زمان، واحد، حفظ دوز و اتصال به RateSchedule واقعی بررسی شده‌اند. هنوز در این شاخه Wang ساخته/اجرا نشده؛ انتخاب واقعی، DT و RT مدار تولید نشده‌اند.\n"
        "فایل decision.json تصمیم و نتایج دقیق را ثبت می‌کند. input_packet/ بستهٔ انتخاب‌شدهٔ فقط پواسون است و در rates_all_images تمام تصاویر را دارد. source_model/ وزن‌ها و نورون‌های ثابت را حفظ می‌کند.\n"
        "comparison_archive.zip نسخهٔ مستقل و عیناً برابرِ بستهٔ کامل نتایج، کدها، نمودارها، ورودی‌ها و روش گاوسیِ مقایسهٔ تاریخی است. نسخهٔ اولیه در output/ تغییر نکرده است.\n"
        "next_steps.json و NEXT_STEPS_FA.txt پیشنهاد مرحلهٔ بعد را ثبت می‌کنند؛ اجرای آتی شروع نشده است. سیاست‌های قبلی فیت و آستانه تغییر نکرده‌اند.\n"
        "فایل مرجع ادامه در ریشهٔ پروژه VISION_INPUT_CURRENT.json است. PROJECT_DECISIONS.jsonl لاگ ثبت تصمیم است.\n", encoding="utf-8")
    (SAVE/"NEXT_STEPS_FA.txt").write_text(
        "پیشنهاد مرحلهٔ بعد — هنوز اجرا نشده\n\n"
        "۱) آزمون کوچکِ واقعی با مدار ونگ و ورودی فقط پواسون. در هر کلاس×نویز ۴ تصویر متوازن؛ ۶۰ تصویر سه‌کلاسه و ۸۰ تصویر چهارکلاسه، با ۳ تکرار عصبی مستقل برای هر تصویر. طول فیزیکی هر اجرا همان ۳۰۰۰ ms بماند.\n"
        "ابتدا فقط بهرهٔ مشترک mu0 را بررسی کنیم؛ یک عدد برای هر تکلیف، مشترک بین همهٔ تصاویر، کلاس‌ها و نویزها. شبکه، وزن‌ها، نورون‌ها، پس‌زمینه و آستانهٔ اعلام‌شده در این مقایسه ثابت بمانند.\n"
        "شبکه از یک خط پایهٔ صریح و ثبت‌شده شروع شود؛ حالت‌های قدیمیِ در حال بررسی، نتیجهٔ پذیرفته‌شده برای این ورودی جدید فرض نشوند. بازهٔ آغازین ۰٫۲۵، ۰٫۵، ۱، ۲، ۴ نسبت به نرخ‌های این بسته است؛ اگر برای مدار کافی نبود، دامنه بر اساس نتیجه و شرط معتبرماندن احتمال هر گام گسترش یابد. مقیاس‌های کانکتور قدیمی دوباره اعمال نشوند.\n"
        "سلامت تحویل نرخ، پایداری، پاسخ‌پذیری به محرک، تصمیم زودهنگام، تساوی و timeout بررسی شوند. این مرحله قبولی فیت نیست.\n\n"
        "۲) مقایسهٔ گزینه‌های مناسب بهره روی تمام ۵۴۰/۷۲۰ تصویر با حداقل ۳ تکرار واقعی مستقل. ابتدا انتخاب‌ها: توزیع پاسخ هر تصویر، ماتریس خطا، خطای دقت با وزن برابر کلاس×نویز، Brier و r توزیع انتخاب، سوگیری و timeout. در این مرحله DT/RT دوباره فیت نشوند و نورون یا وزن جدید انتخاب نشود.\n\n"
        "۳) یک هویت ثابت برای هر تکلیف قفل و با حداقل ۱۰ تکرار واقعی عصبی به‌ازای هر تصویر و کنترل‌های مدار تأیید شود. تکرار bootstrap یا بازخوانی آستانه، تکرار عصبی جدید نیست.\n"
        "اگر بعداً فیت آستانه لازم شد، فقط یک آستانهٔ مشترک در هر تکلیف و مطابق سیاست ثبت‌شدهٔ قبلی، با انتساب جداگانهٔ اثر آن انجام شود. پذیرش انتخاب به معنی پذیرش DT/RT یا confidence نیست؛ قبولی مشترک انتخاب+DT تابع FIT_POLICY_CURRENT باقی می‌ماند.\n\n"
        "این متن برنامهٔ پیشنهادی است؛ هیچ اجرای مدار، ارسال کار بیرونی یا انتشار آنلاین از آن شروع نشده است.\n", encoding="utf-8")
    packet_readme = SAVE/"input_packet/README_FA.txt"
    packet_readme.write_text(
        "بستهٔ انتخاب‌شده: فقط پواسون، sigma=0، بهرهٔ شروع mu0=1\n"
        "برای هر تکلیف input_capsule.npz، نرخ تمام تصاویر در ۳۰ بازهٔ دیداری و اولین بستهٔ فیزیکی ۲۰تایی موجود است.\n"
        "input_generator.py کپی بدون تغییرِ مولد تأییدشدهٔ مقایسهٔ تاریخی است. در این شاخه فقط mode='poisson_only' و sigma_hz=0 به آن بدهید؛ نرخ گاوسی جزو ورودی منتخب نیست.\n"
        "نرخ‌ها Hz به‌ازای هر نورون انتخابی‌اند. در mu0=1 مستقیماً به stimulus_rates_hz و RateSchedule داده شوند؛ بهره و جبران زمانی دوباره اعمال نشود. برای مقایسهٔ بهره، از کپسول و یک بار اعمال mu0 در مولد استفاده شود.\n"
        "materialize_schedule(capsule, image_indices, repetition_ids, mode='poisson_only', mu0=1, sigma_hz=0) آرایهٔ [30000,B,K] می‌سازد. برای batch بومی ۲۰، B=20 نگه دارید؛ -1 جای خالی و صفر است.\n"
        "WangConfig باید dt=.1 ms، duration=3000 ms، stim_on=50 ms و stim_off=550 ms و N=3000/4000 داشته باشد. نرخ sensory برای NS صفر است؛ packed نرخ sensory را با ستون NS صفر بسته‌بندی می‌کند.\n"
        "هر نورون قطار پواسونی مستقل خود را با نرخ جمعیت مربوط دریافت کند. در تکرارهای فقط پواسون نرخ تصویر تغییر نمی‌کند؛ seed خود مدار و اسپایک برای تکرار عصبی مستقل مدیریت شود.\n"
        "dry_run_compatibility.json رسید آزمایش قالب در مقایسهٔ تاریخیِ هر دو روش است؛ انتخاب فعلی صرفاً فقط پواسون است. این رسید به معنی اجرای شبکه نیست.\n", encoding="utf-8")
    check = dict(status="passed", decision_id=DECISION_ID, packet_checks=packet_checks,
        original_archive_sha256_verified=True, saved_archive_sha256_matches=True,
        all_original_delivery_hashes_unchanged=True, original_comparison_not_modified=True,
        network_builds=0, network_runs=0, remote_publications=0,
        decision_sha256=digest(SAVE/"decision.json"), saving_code_sha256=digest(Path(__file__)))
    write(SAVE/"save_receipt.json", check)
    copy_verified(Path(__file__), SAVE/"code/save_decision.py")
    entries = [dict(path=path.relative_to(SAVE).as_posix(), bytes=path.stat().st_size, sha256=digest(path))
               for path in sorted(SAVE.rglob("*")) if path.is_file() and path.name != "saved_manifest.json"]
    write(SAVE/"saved_manifest.json", dict(decision_id=DECISION_ID, files=entries))
    bundle = SAVE.with_suffix(".zip")
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(SAVE.rglob("*")):
            if path.is_file():
                z.write(path, path.relative_to(SAVE.parent))
    with zipfile.ZipFile(bundle) as z:
        assert z.testzip() is None
    pointer = dict(schema="current_selected_visual_input_pointer_v1", decision_id=DECISION_ID,
        selected_mode="poisson_only", gaussian_enabled=False, sigma_hz=0, mu0_starting_value=1,
        mu0_calibrated_for_Wang=False, all_images=1260,
        decision=ref(SAVE/"decision.json"), readable=ref(SAVE/"README_FA.txt"),
        input_packet=str(SAVE/"input_packet"), proposed_next_steps=ref(SAVE/"next_steps.json"),
        saved_manifest=ref(SAVE/"saved_manifest.json"), save_receipt=ref(SAVE/"save_receipt.json"),
        independent_local_snapshot_archive=ref(bundle), source_comparison=str(SOURCE),
        state="user_selected_input_saved_native_calibration_pending", native_network_runs=0,
        changes_existing_native_fit_policies=False)
    write(ROOT/"VISION_INPUT_CURRENT.json", pointer)
    (ROOT/"PROJECT_NOTES_FA.txt").write_text(
        "مرجع ادامهٔ ورودی بینایی — ۲۰ نوامبر ۲۰۲۶\n"
        "کاربر فقط پواسون را انتخاب کرده است. پیش از ادامهٔ این شاخه VISION_INPUT_CURRENT.json و تصمیمِ ارجاع‌شده را بخوانید.\n"
        "مدل منتخب: Conv3 با نورون‌ها و وزن‌های مثبت ثابت، بایاس صفر، مشترک بین نویزها و خوانش هم‌زمان همهٔ گزینه‌ها. گاوسی خاموش است.\n"
        "تمام ۵۴۰/۷۲۰ تصویر در بستهٔ منتخب موجود است. mu0=1 مقدار شروع است و هنوز برای دینامیک ونگ کالیبره نشده.\n"
        "نتایج دقیق، کد و نمودارها و آرشیو مستقل در saved_results/conv3_poisson_only_20261120_01 ذخیره شده‌اند.\n"
        "در این شاخه Wang اجرا نشده و DT/RT واقعی مدار موجود نیست. برنامهٔ مرحلهٔ بعد پیشنهادی و شروع‌نشده است.\n"
        "پیشنهاد ادامه: آزمون متوازن مدار واقعی و کالیبراسیون فقط mu0؛ سپس مقایسهٔ انتخاب روی همهٔ تصاویر و تأیید تکرارهای مستقل. سیاست‌های قبلی فیت و آستانه همچنان فایل‌های مرجع خود را دارند و این تصمیم آن‌ها را تغییر نمی‌دهد.\n",
        encoding="utf-8")
    log = ROOT/"PROJECT_DECISIONS.jsonl"
    record = dict(event="user_selected_poisson_only_visual_input", recorded_at_utc=time_utc,
        decision_id=DECISION_ID, authority="explicit_user_choice", mode="poisson_only", sigma_hz=0,
        mu0_starting_value=1, mu0_calibrated=False, decision_path=str(SAVE/"decision.json"),
        decision_sha256=digest(SAVE/"decision.json"), pointer=str(ROOT/"VISION_INPUT_CURRENT.json"),
        snapshot_archive_sha256=digest(bundle), next_stage_status="proposed_not_launched", Wang_runs=0)
    with log.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+"\n")
    # Read back every persisted reference after recording, including old policy hashes.
    for name in ("decision", "readable", "proposed_next_steps", "saved_manifest", "save_receipt", "independent_local_snapshot_archive"):
        item = read(ROOT/"VISION_INPUT_CURRENT.json")[name]
        assert digest(item["path"]) == item["sha256"]
    for item in old_policy_refs.values():
        assert digest(item["path"]) == item["sha256"]
    for item in read(SAVE/"saved_manifest.json")["files"]:
        assert digest(SAVE/item["path"]) == item["sha256"]
    assert json.loads(log.read_text(encoding="utf-8").splitlines()[-1])["decision_id"] == DECISION_ID
    write(HERE/"save_status.json", dict(status="complete_verified", selected_mode="poisson_only",
        decision_id=DECISION_ID, directory=str(SAVE), archive=str(bundle), pointer=str(ROOT/"VISION_INPUT_CURRENT.json"),
        archive_bytes=bundle.stat().st_size, files_preserved=len(entries)+1, network_runs=0,
        proposed_next_stage="native_mu0_calibration_not_launched"))
    print(json.dumps(read(HERE/"save_status.json")), flush=True)


if __name__ == "__main__":
    main()
