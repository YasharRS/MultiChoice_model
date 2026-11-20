"""Independently verify identity/choices/readout and deliver compact comparisons."""
import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"
import csv
from hashlib import file_digest
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np

from apply_pure_pools import apply

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT/"output/pure_choice_reselection_20261120_01"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def csv_write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    reports = {task: read(OUT/task/"report.json") for task in ("3class", "4class")}
    summary, by_noise, by_option, counts, search, checks = [], [], [], [], [], []
    for task, report in reports.items():
        assert report["status"] == "complete_verified"
        assert not report["optimization_audit"]["total_size_cap_reached"]
        assert report["optimization_audit"]["no_improving_single_add_remove_or_swap"]
        for path, expected in report["original_source_sha256"].items():
            assert digest(Path(path)) == expected
        provenance = read(ROOT/"output/human_choice_conv3_20261120_01"/task/"input_provenance.json")
        old = read(ROOT/"output/noise_group_competition_20261120_01"/task/"report.json")
        with np.load(old["source_activity"], allow_pickle=False) as z:
            first = z["first_bin"]
        with np.load(OUT/task/"all_image_inputs.npz", allow_pickle=False) as z:
            target = z["human_choice_fraction"]
            source_ids, noise, labels = z["source_id"], z["noise"], z["labels"]
            arrays = {mode: z[mode] for mode in report["metrics"]}
            saved_bins = z["pure_first_event_by_bin"]
        human_counts = np.zeros_like(target, dtype=np.int64)
        subjects, seen = set(), set()
        with Path(provenance["human_dataset"]).open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["valid_choice"].lower() != "true":
                    continue
                i, c = int(row["vision_sample_index"]), int(row["choice_vision"])
                key = (i, row["subject_id"])
                assert key not in seen
                seen.add(key)
                subjects.add(row["subject_id"])
                assert row["source_id"] == source_ids[i]
                assert abs(float(row["noise_level"])-noise[i]) < 1e-12
                assert int(row["true_label_vision"]) == labels[i]
                human_counts[i, c] += 1
        np.testing.assert_allclose(human_counts/human_counts.sum(1, keepdims=True), target, atol=1e-14, rtol=0)
        assert len(subjects) == 20 and (human_counts.sum(1) > 0).all()
        applied = apply(first, OUT/task/"pure_pools.npz", report["checkpoint_sha256"], report["activation_sha256"])
        np.testing.assert_array_equal(applied["summed_input"], arrays["reselected_pure_no_bias"])
        np.testing.assert_array_equal(applied["first_event_counts_by_bin"], saved_bins)
        blank = apply(np.zeros((2, 90000), dtype=np.uint8), OUT/task/"pure_pools.npz",
                      report["checkpoint_sha256"], report["activation_sha256"])
        assert not blank["summed_input"].any()
        try:
            apply(first[:1], OUT/task/"pure_pools.npz", "foreign_checkpoint", report["activation_sha256"])
        except ValueError:
            pass
        else:
            raise AssertionError("Foreign checkpoint was accepted")
        for mode, metrics in report["metrics"].items():
            # Independent library correlation of the actual stored inputs.
            r = float(np.corrcoef(arrays[mode].ravel(), target.ravel())[0, 1])
            assert abs(r-metrics["input_Pearson_r"]) < 2e-12
            summary.append(dict(task=task, mode=mode, images=len(target), input_Pearson_r=r,
                                strict_choice_agreement_percent=100*metrics["strict_choice_agreement"],
                                uniform_random_tie_choice_agreement_percent=100*metrics["uniform_random_tie_choice_agreement"],
                                tied_images=metrics["tied_images"]))
            by_noise.extend(dict(task=task, mode=mode, **cell) for cell in metrics["by_noise"])
            by_option.extend(dict(task=task, mode=mode, **cell) for cell in metrics["by_option"])
        for option, size in report["selected_counts"].items():
            counts.append(dict(task=task, option=option, selected_neurons=size))
        search.extend(dict(task=task, name=result["name"], input_Pearson_r=result["r"],
                           selected_neurons=sum(result["counts"])) for result in report["tested_starts"])
        pure_r = report["metrics"]["reselected_pure_no_bias"]["input_Pearson_r"]
        assert report["metrics"]["same_reselected_support_weighted_Pearson_no_bias"]["input_Pearson_r"] >= pure_r-1e-9
        checks.append(dict(task=task, images=len(target), subjects=len(subjects), human_choice_rows=len(seen),
                           direct_human_choice_target_verified=True, all_image_runtime_replay_exact=True,
                           temporal_counts_exact=True, zero_activity_zero_input=True,
                           foreign_checkpoint_rejected=True, old_source_hashes_unchanged=True,
                           same_objective_weighted_fit_contains_pure_solution=True,
                           local_discrete_add_remove_swap_audit_passed=True))
    csv_write(OUT/"comparison.csv", summary)
    csv_write(OUT/"by_noise.csv", by_noise)
    csv_write(OUT/"by_option.csv", by_option)
    csv_write(OUT/"neuron_counts.csv", counts)
    csv_write(OUT/"search_starts.csv", search)
    labels = {"previous_weighted_no_bias": "وزن‌دار قبلی، بایاس صفر؛ آموزش برای Softmax",
              "previous_support_equal_no_bias": "حذف وزن‌ها از مجموعهٔ قبلی، بدون بازانتخاب",
              "reselected_pure_no_bias": "خالصِ بازانتخاب‌شده؛ ضریب همهٔ نورون‌ها ۱، بایاس صفر",
              "same_reselected_support_weighted_Pearson_no_bias": "وزن‌دار روی همان نورون‌های جدید؛ برازش مستقیم برای همبستگی، بایاس صفر"}
    lines = ["بازانتخاب نورون‌های خالص بر اساس انتخاب انسانی — ۲۰ نوامبر ۲۰۲۶", "",
             "معیار اصلی: همبستگی پیرسون جمع ورودیِ هر تصویر × گزینه با فراوانی انتخاب انسانی.",
             "تمام ۵۴۰ و ۷۲۰ تصویر در برازش استفاده شدند. گروه هر گزینه برای همهٔ نویزها ثابت است.",
             "خوانش خالص جمع اسپایک‌های نخستین با ضریب ۱ است؛ بایاس، تقسیم بر اندازهٔ گروه و وزن آموخته‌شده ندارد.",
             "اسکن ۹۰هزار نورون انجام شد؛ نورون‌های دارای پاسخ ثابت حذف شدند و سلکتیویته نسبت به انتخاب انسانی مثبت است.",
             "هشت نقطهٔ شروع، افزودن/حذف و تعویض بررسی شدند. نتیجه بهترین مجموعهٔ یافت‌شده است؛ بهینهٔ سراسری همهٔ ترکیب‌ها اثبات نشده است.", ""]
    for mode, label in labels.items():
        values = [reports[t]["metrics"][mode]["input_Pearson_r"] for t in ("3class", "4class")]
        lines.append(f"{label}: سه‌کلاسه {values[0]:.6f}؛ چهارکلاسه {values[1]:.6f}")
    lines += ["", "توافق انتخابِ بیشترین ورودی با انتخاب انسانی؛ در تساوی، انتخاب تصادفی یکنواخت میان برندگان:"]
    for mode, label in labels.items():
        values = [100*reports[t]["metrics"][mode]["uniform_random_tie_choice_agreement"]
                  for t in ("3class", "4class")]
        lines.append(f"{label}: سه‌کلاسه {values[0]:.3f}٪؛ چهارکلاسه {values[1]:.3f}٪")
    lines += ["", "تفاوت هدف مهم است: وزن‌های قبلی برای احتمال انتخاب پس از Softmax ساخته شده بودند؛ انتخاب جدید مستقیماً همبستگی ورودی را هدف گرفته است.",
              "مقایسهٔ وزن‌دار روی همان نورون‌های جدید، این تفاوت معیار را کنترل می‌کند. مرکزکردن فقط در محاسبهٔ همبستگی است؛ بایاسی به ورودی اضافه نمی‌شود.",
              "بالاترشدن همبستگی ورودی لزوماً به معنی توافق بیشترِ انتخاب بیشترین ورودی نیست؛ هر دو معیار در comparison.csv آمده‌اند.",
              "این ورودی‌ها خلاصهٔ فعالیت و بی‌بعدند؛ جریان غشایی برحسب pA نیستند. بهرهٔ مثبت مشترک برای تبدیل به نرخ، همبستگی را عوض نمی‌کند.",
              "نمونه‌گیری گاوسی–پواسون و اجرای Wang در این مرحله انجام نشده‌اند. هیچ DT، RT یا اطمینانی هدف برازش نبوده است.",
              "فایل‌های اصلی و نتایج قبلی حفظ شده‌اند. pure_pools.npz و apply_pure_pools.py برای خوانش تصویر جدید به سطح نویز یا پاسخ انسانی نیاز ندارند."]
    (OUT/"README_FA.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
    shutil.copy2(HERE/"apply_pure_pools.py", OUT/"apply_pure_pools.py")
    (OUT/"verification.json").write_text(json.dumps(dict(status="complete_verified", tasks=checks), indent=2)+"\n", encoding="utf-8")
    files = {str(path.relative_to(OUT)).replace("\\", "/"): digest(path)
             for path in sorted(OUT.rglob("*")) if path.is_file() and path.name != "manifest.json"}
    (OUT/"manifest.json").write_text(json.dumps(dict(files_sha256=files,
        includes_all_540_and_720_images=True, original_results_preserved=True,
        source_scripts_sha256={path.name: digest(path) for path in HERE.glob("*.py")}), indent=2)+"\n", encoding="utf-8")
    archive = OUT.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(OUT.rglob("*")):
            if path.is_file():
                z.write(path, path.relative_to(OUT.parent))
    print(json.dumps(dict(status="complete_verified", comparison=summary,
                          selected_counts=counts, archive=str(archive), archive_bytes=archive.stat().st_size)), flush=True)


if __name__ == "__main__":
    main()
