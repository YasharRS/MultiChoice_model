"""Explain the trained-Softmax versus native-input argmax discrepancy.

Read-only numerical audit of existing samples. No new noise sampling, training,
network execution, figure changes, or changes to the selected Poisson input.
"""
from datetime import datetime, timezone
import csv
from hashlib import file_digest
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT/"output/poisson_input_comparison_20261120_01"
OUT = ROOT/"saved_results/conv3_poisson_readout_diagnosis_20261120_01"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf-8")


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def corr(a, b):
    return float(np.corrcoef(np.asarray(a).ravel(), np.asarray(b).ravel())[0, 1])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT/"diagnosis.json").exists(), "Preserve this audit; use a new version."
    pointer_path = ROOT/"VISION_INPUT_CURRENT.json"
    pointer = read(pointer_path)
    original_pointer = json.dumps(pointer, sort_keys=True)
    assert pointer["selected_mode"] == "poisson_only" and not pointer["gaussian_enabled"]
    source_refs = {}
    table, overall, variance_checks = [], [], []
    for task in ("3class", "4class"):
        info = read(SOURCE/task/"report.json")
        population = info["native_population_size"]
        source = SOURCE/task/"mu0_1_statistics.npz"
        source_refs[str(source)] = digest(source)
        with np.load(source, allow_pickle=False) as z:
            target, labels, noise = z["human_choice_fraction"], z["labels"], z["noise"]
            prefix = f"M{population}_poisson_only_"
            soft = z[prefix+"mean_softmax_probability"]
            leader = z[prefix+"leader_probability"]
            expected_count = z[prefix+"expected_mean"]
            v_pool, v_single = z[prefix+"expected_variance"], z["M1_poisson_only_expected_variance"]
            np.testing.assert_allclose(v_pool, v_single/population, rtol=1e-12, atol=1e-15)
            variance_checks.append(dict(task=task, afferents_per_option=population,
                exact_count_variance_reduction=population, relative_standard_deviation_reduction=float(np.sqrt(population)),
                deterministic_leader_retention=float(z[prefix+"reference_leader_probability"].mean())))
            with np.load(ROOT/"output/weighted_input_behavior_20261120_01"/task/"weighted_inputs.npz", allow_pickle=False) as prior:
                np.testing.assert_array_equal(target, prior["human_choice_fraction"])
                np.testing.assert_allclose(expected_count, prior["neural_final_score"], atol=1e-12, rtol=0)
            fitted = softmax(expected_count, axis=1)
            hard = np.eye(target.shape[1])[expected_count.argmax(1)]
            readouts = dict(trained_softmax=fitted, poisson_population_softmax=soft,
                            poisson_population_leader=leader, deterministic_largest_score=hard)
            cells = []
            for level in np.unique(noise):
                use = noise == level
                human_accuracy = float(target[use][np.arange(use.sum()), labels[use]].mean())
                row = dict(task=task, noise_percent=round(float(level)*100), images=int(use.sum()),
                    population_size=population, human_correct_percent=human_accuracy*100)
                for name, probabilities in readouts.items():
                    row[name+"_correct_percent"] = float(probabilities[use][np.arange(use.sum()), labels[use]].mean())*100
                table.append(row)
                for label in range(target.shape[1]):
                    keep = use & (labels == label)
                    cells.append((keep, float(target[keep, label].mean()), label))
            for name, probabilities in readouts.items():
                pcorrect = probabilities[np.arange(len(labels)), labels]
                human_correct = target[np.arange(len(labels)), labels]
                overall.append(dict(task=task, readout=name, images=len(labels), population_size=population,
                    human_correct_percent=float(human_correct.mean()*100),
                    predicted_correct_percent=float(pcorrect.mean()*100),
                    signed_global_accuracy_error_pp=float((pcorrect.mean()-human_correct.mean())*100),
                    class_noise_accuracy_MAE_pp=float(np.mean([abs(probabilities[keep, label].mean()-h) for keep,h,label in cells])*100),
                    probability_Pearson_r=corr(probabilities, target),
                    multiclass_Brier=float(np.square(probabilities-target).sum(1).mean())))
    for filename, values in (("by_noise.csv", table), ("readout_metrics.csv", overall)):
        with (OUT/filename).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    code_path = ROOT/"work/noise_group_competition_20261120_01/compare_group_readouts.py"
    generator_path = ROOT/"work/poisson_input_comparison_20261120_01/compare_inputs.py"
    code = code_path.read_text(encoding="utf-8")
    assert "difference=softmax(scores,axis=1)-target" in code
    assert "logsumexp(scores,axis=1)-(scores*target).sum(1)" in code
    result = dict(status="verified", recorded_at_utc=datetime.now(timezone.utc).isoformat(),
        issue="A Softmax-trained score was evaluated using the largest population spike-count option, a different choice law.",
        optimization="Positive, zero-bias sparse weights optimized with human-target Softmax cross-entropy plus L2; not trained through the Poisson argmax or Wang dynamics.",
        count_noise="Independent afferents average away Poisson variability; pool-mean variance is exactly the single-afferent variance divided by M on the same finite clock.",
        calibration="High Pearson correlation does not guarantee accurate probability scale or psychometric accuracy. Even the original Softmax underestimates some human low-noise accuracies.",
        data_integrity="Expected Poisson per-neuron counts equal original trained scores; human target arrays identical. Thus the readout mismatch is present without any change to the selected neurons or mean input.",
        selected_mode_remains="poisson_only", input_parameters_changed=False,
        training_code=dict(path=str(code_path), sha256=digest(code_path)),
        comparison_code=dict(path=str(generator_path), sha256=digest(generator_path)),
        sources_sha256=source_refs, variance_checks=variance_checks, metrics=overall,
        next_step="Use one declared choice mechanism for training and evaluation. For Wang, calibrate using actual circuit choices (gain first, fixed head); input Softmax r is only a diagnostic. Report absolute class-by-noise accuracy error and full choice-distribution error, not r alone. No guarantee that mu0 alone suffices.",
        new_samples=0, new_Wang_builds=0, new_Wang_runs=0, model_fits=0)
    write(OUT/"diagnosis.json", result)
    lines = [
        "تشخیص اختلاف سایکومتریک پواسونی — ۲۰ نوامبر ۲۰۲۶",
        "",
        "علت اصلی: آموزش و ارزیابی از دو قانون انتخاب متفاوت استفاده کردند. وزن‌های مثبت و بایاس صفر برای Softmax امتیاز نورونی با هدف فراوانی انتخاب انسان تنظیم شدند. نمودار پواسونی، گزینهٔ دارای بیشترین شمارش کل اسپایک جمعیت را انتخاب می‌کرد؛ این انتخاب قطعی/شبه‌قطعی همان نمونه‌گیری از احتمال Softmax نیست.",
        "با ۳۶۰/۴۸۰ ورودی مستقل در هر گزینه، واریانس میانگین شمارش ۳۶۰/۴۸۰ برابر کوچک‌تر می‌شود و بیشترین امتیاز تقریباً همیشه برنده می‌ماند. این تعداد مربوط به ورودی جمعیت ونگ است و تعداد نورون منتخب Conv3 نیست.",
        "",
        "نمونه‌های دقیق در نویز ۹۲ درصد:"]
    for row in table:
        if row["noise_percent"] == 92:
            lines.append(f"{row['task']}: انسان {row['human_correct_percent']:.2f}٪؛ Softmax پس از نمونه‌گیری {row['poisson_population_softmax_correct_percent']:.2f}٪؛ برندهٔ شمارش پواسونی {row['poisson_population_leader_correct_percent']:.2f}٪.")
    lines.extend(["", "نکتهٔ دوم: همبستگی بالا، کالیبراسیون دقت را تضمین نمی‌کند. Softmax قبلی هم در نویزهای کمتر، بخشی از دقت انسان را کمتر برآورد می‌کرد. منحنی‌های کامل و خطای کلاس×نویز در CSVها ثبت شدند.",
        "از نظر سلامت داده، امید شمارش پواسون به‌ازای هر نورون دقیقاً برابر امتیاز آموزش‌دیده و آرایهٔ هدف انسانی دقیقاً همان آرایهٔ قبلی است. این اختلاف با ثابت‌بودن نورون‌ها و امید ورودی رخ می‌دهد.",
        "",
        "انتخاب فقط پواسون حفظ شده و هیچ نورون، وزن، نرخ یا پارامتر مدار تغییر نکرده است. نتیجهٔ قبلی فقط آمادگی آمار و قالب ورودی را تأیید می‌کرد؛ برازش انتخاب ونگ هنوز انجام نشده است.",
        "برای ادامه، انتخاب واقعی مدار باید هدف کالیبراسیون باشد. ابتدا با سرِ ثابت، بهرهٔ مشترک ورودی آزمایش شود؛ خطای مطلق دقت و خطای کل توزیع انتخاب همراه r گزارش شوند. کافی‌بودن mu0 به‌تنهایی از پیش تضمین نشده است. هیچ شبکه‌ای در این تشخیص اجرا نشد."])
    (OUT/"DIAGNOSIS_FA.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
    shutil.copy2(Path(__file__), OUT/"audit_readouts.py")
    pointer["readout_diagnostic"] = dict(path=str(OUT/"diagnosis.json"), sha256=digest(OUT/"diagnosis.json"),
        readable=str(OUT/"DIAGNOSIS_FA.txt"), state="softmax_to_population_argmax_choice_transfer_not_calibrated")
    assert original_pointer == json.dumps({key:value for key,value in pointer.items() if key != "readout_diagnostic"}, sort_keys=True)
    write(pointer_path, pointer)
    note = "\nتشخیص تکمیلی ۲۰ نوامبر: منحنی بیشینهٔ ورودی پواسونی از قانون انتخاب متفاوت با Softmax آموزش‌دیده استفاده می‌کند؛ همبستگی بالا معادل تطبیق سطح دقت نیست. جزئیات در saved_results/conv3_poisson_readout_diagnosis_20261120_01/DIAGNOSIS_FA.txt. انتخاب فقط پواسون حفظ شده؛ انتقال برازش به انتخاب مدار نیازمند کالیبراسیون واقعی است.\n"
    with (ROOT/"PROJECT_NOTES_FA.txt").open("a", encoding="utf-8") as stream:
        stream.write(note)
    with (ROOT/"PROJECT_DECISIONS.jsonl").open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(dict(event="readout_discrepancy_diagnosed", recorded_at_utc=result["recorded_at_utc"],
            selected_mode_unchanged="poisson_only", diagnosis=str(OUT/"diagnosis.json"), sha256=digest(OUT/"diagnosis.json"),
            Wang_runs=0, model_fits=0), ensure_ascii=False)+"\n")
    for path, expected in source_refs.items():
        assert digest(path) == expected
    print(json.dumps(dict(status="verified", variance_checks=variance_checks,
        metrics=overall, report=str(OUT/"DIAGNOSIS_FA.txt")), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
