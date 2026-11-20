"""Preserve the distinction between direct-Pearson and Softmax model branches."""
from datetime import datetime, timezone
from hashlib import file_digest
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT/"saved_results/conv3_poisson_readout_diagnosis_20261120_01"


def read(path):
    return Path(path).read_text(encoding="utf-8-sig")


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def main():
    history_path = OUT/"direct_readout_history.json"
    assert not history_path.exists(), "Preserve recorded versions."
    tasks = {}
    for task in ("3class", "4class"):
        path = ROOT/"output/pure_choice_reselection_20261120_01"/task/"report.json"
        info = json.loads(read(path))
        assert info["status"] == "complete_verified"
        assert info["pure_bias"] == 0 and not info["pool_size_normalization"]
        tasks[task] = dict(images=info["images"], source_report=str(path), source_report_sha256=digest(path),
            objective=info["primary_objective"], scope=info["fit_scope"],
            selected_counts=info["selected_counts"],
            pure_raw_input_Pearson_r=info["metrics"]["reselected_pure_no_bias"]["input_Pearson_r"],
            weighted_same_support_raw_input_Pearson_r=info["metrics"]["same_reselected_support_weighted_Pearson_no_bias"]["input_Pearson_r"],
            old_weighted_Softmax_support_raw_input_Pearson_r=info["metrics"]["previous_weighted_no_bias"]["input_Pearson_r"],
            pool_file=str(path.parent/"pure_pools.npz"),
            pool_file_sha256=digest(path.parent/"pure_pools.npz"),
            directly_optimized_through_Poisson_choice=False)
        current = json.loads(read(ROOT/"output/poisson_input_comparison_20261120_01"/task/"report.json"))
        assert "noise_group_competition_20261120_01" in current["source_model"]
        assert "pooled_zero_bias_weights.npz" in current["source_model"]
    result = dict(recorded_at_utc=datetime.now(timezone.utc).isoformat(),
        clarification="Direct no-Softmax neuron selection was completed earlier; the recent Poisson comparison used the different shared weighted Softmax-trained branch.",
        tasks=tasks,
        metric_definition="Pearson across raw summed first-spike inputs for every image x option versus human choice fractions; no Softmax, fitted bias or pool-size normalization in the direct pure branch.",
        limitation="Direct input correlation is not a fit of Poisson winner probabilities or Wang decisions, and does not by itself establish psychometric calibration.",
        selected_mode_unchanged="poisson_only", model_switch_performed=False,
        proposed_comparison="Apply the same Poisson protocol to the direct-Pearson pure and weighted-same-support branches, then compare absolute psychometric errors and full choice distributions alongside correlation. This comparison has not been run.",
        new_Poisson_samples=0, new_Wang_runs=0, model_fits=0)
    history_path.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf-8")
    text = ("سابقهٔ نسخهٔ بدون Softmax — توضیح تکمیلی ۲۰ نوامبر ۲۰۲۶\n\n"
        "نسخهٔ مستقیم موجود است: نورون‌ها با هدف همبستگی پیرسون جمع اسپایک خام هر تصویر×گزینه با فراوانی انتخاب انسان بازانتخاب شدند. همهٔ ۵۴۰/۷۲۰ تصویر و تمام نویزها استفاده شد و گروه‌ها بین نویزها ثابت بودند.\n"
        "نسخهٔ خالص، وزن همهٔ نورون‌ها ۱ و بایاس صفر: r سه‌کلاسه 0.6573685955 و چهارکلاسه 0.6955702023.\n"
        "وزن‌دار روی همان نورون‌های بازانتخاب‌شده، با هدف مستقیم و بایاس صفر: r سه‌کلاسه 0.6731649543 و چهارکلاسه 0.7016872376.\n"
        "این اعداد همبستگی ورودی خام‌اند و با r احتمال پس از Softmax مقایسهٔ مستقیم نمی‌شوند. همبستگی خام به‌تنهایی بازتولید فراوانی انتخاب برندهٔ پواسونی یا سایکومتریک را تضمین نمی‌کند.\n\n"
        "آزمایش پواسونی اخیر از مدل دیگری استفاده کرد: وزن‌دارِ مشترک بین نویزها، با بایاس صفر و آموزش Softmax در noise_group_competition_20261120_01. نسخهٔ مستقیمِ Pearson هنوز در آن آزمایش پواسونی اجرا نشده است.\n"
        "بنابراین توضیح قبلی دربارهٔ آموزش Softmax، مخصوص شاخهٔ استفاده‌شده در مقایسهٔ اخیر بود و نباید نبودِ نسخه‌های بدون Softmax برداشت شود.\n"
        "انتخاب کاربر برای فقط پواسون حفظ شده؛ هیچ مدل ورودی عوض، بازآموزی یا اجرا نشده است. مقایسهٔ پواسونی نسخه‌های مستقیم، گام پیشنهادیِ اجرا‌نشده است.\n"
        "منبع اصلی: output/pure_choice_reselection_20261120_01/README_FA.txt و comparison.csv؛ شناسهٔ نورون‌ها و وزن‌ها در همان پوشه محفوظ‌اند.\n")
    readable = OUT/"DIRECT_READOUT_HISTORY_FA.txt"
    readable.write_text(text, encoding="utf-8")
    pointer_path = ROOT/"VISION_INPUT_CURRENT.json"
    pointer = json.loads(read(pointer_path))
    assert pointer["selected_mode"] == "poisson_only" and not pointer["gaussian_enabled"]
    pointer["direct_no_softmax_alternatives"] = dict(history_path=str(history_path), sha256=digest(history_path),
        readable=str(readable), used_in_recent_poisson_comparison=False, model_switch_performed=False)
    pointer_path.write_text(json.dumps(pointer, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf-8")
    with (ROOT/"PROJECT_NOTES_FA.txt").open("a", encoding="utf-8") as stream:
        stream.write("\nسابقهٔ مهم: نسخهٔ انتخاب مستقیمِ بدون Softmax نیز موجود است؛ r خام خالص سه‌کلاسه/چهارکلاسه 0.6574/0.6956 و وزن‌دارِ همان نورون‌ها 0.6732/0.7017. آزمایش پواسونی اخیر از شاخهٔ وزن‌دارِ آموزش‌دیده با Softmax استفاده کرد و این نسخه‌های مستقیم هنوز با همان پواسون مقایسه نشده‌اند. مرجع: saved_results/conv3_poisson_readout_diagnosis_20261120_01/DIRECT_READOUT_HISTORY_FA.txt.\n")
    with (ROOT/"PROJECT_DECISIONS.jsonl").open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(dict(event="direct_no_softmax_branch_history_clarified", recorded_at_utc=result["recorded_at_utc"],
            history=str(history_path), sha256=digest(history_path), mode_unchanged="poisson_only", model_switch_performed=False,
            new_Wang_runs=0, new_Poisson_samples=0), ensure_ascii=False)+"\n")
    print(json.dumps(dict(status="saved_verified", report=str(readable), tasks=tasks), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
