"""Verify full-image replay and human targets; deliver the pure Softmax fit."""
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
from scipy.special import logsumexp

from apply_pure_softmax import apply_pure_softmax

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT/"output/pure_softmax_choice_20261120_01"
PRIMARY_MODE = "new_Softmax_selected_pure_zero_bias"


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
    summary, by_noise, by_option, pool_sizes, checks, search_summaries = [], [], [], [], [], []
    primary_reports, model_index = {}, {}
    for task in ("3class", "4class"):
        choices = [(OUT/task, read(OUT/task/"report.json")),
                   (OUT/"expanded_candidates"/task, read(OUT/"expanded_candidates"/task/"report.json")),
                   (OUT/"compound_search"/task, read(OUT/"compound_search"/task/"report.json"))]
        folder, report = min(choices, key=lambda pair: pair[1]["metrics"][PRIMARY_MODE]["cross_entropy_nats"])
        assert report["status"] == "complete_verified"
        assert report["pure_coefficients"] == 1 and report["pure_bias"] == 0
        assert not report["fitted_gain_or_temperature"] and not report["pool_size_normalization"]
        assert not report["optimization_audit"]["total_size_cap_reached"]
        assert report["optimization_audit"]["no_improving_single_add_remove_or_swap"]
        # The larger candidate family starts at the converged smaller solution.
        assert choices[1][1]["metrics"][PRIMARY_MODE]["cross_entropy_nats"] <= choices[0][1]["metrics"][PRIMARY_MODE]["cross_entropy_nats"]+1e-10
        assert choices[2][1]["metrics"][PRIMARY_MODE]["cross_entropy_nats"] <= choices[1][1]["metrics"][PRIMARY_MODE]["cross_entropy_nats"]+1e-10
        for branch_folder, branch_report in choices:
            for path, expected in branch_report["original_source_sha256"].items():
                assert digest(Path(path)) == expected
            assert branch_report["optimizer_sha256"] == digest(HERE/"softmax_pool_optimizer.py")
            runner = {"expanded_candidates": "run_expanded_selection.py",
                      "compound_search": "run_compound_selection.py"}.get(branch_folder.parent.name, "run_softmax_selection.py")
            assert branch_report["runner_sha256"] == digest(HERE/runner)
            if "candidate_code_sha256" in branch_report:
                assert branch_report["candidate_code_sha256"] == digest(HERE/"expanded_candidates.py")
            if "compound_code_sha256" in branch_report:
                assert branch_report["compound_code_sha256"] == digest(HERE/"compound_optimizer.py")
        old = read(ROOT/"output/noise_group_competition_20261120_01"/task/"report.json")
        provenance = read(ROOT/"output/human_choice_conv3_20261120_01"/task/"input_provenance.json")
        with np.load(old["source_activity"], allow_pickle=False) as z:
            first = z["first_bin"]
        with np.load(folder/"all_image_inputs.npz", allow_pickle=False) as z:
            target, labels, noise, source_ids = z["human_choice_fraction"], z["labels"], z["noise"], z["source_id"]
            inputs = {mode: z[mode] for mode in report["metrics"]}
            probabilities = {mode: z[mode+"_probability"] for mode in report["metrics"]}
            temporal = z["pure_first_event_by_bin"]
        human_counts = np.zeros_like(target, dtype=np.int64)
        seen, people = set(), set()
        with Path(provenance["human_dataset"]).open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["valid_choice"].lower() != "true":
                    continue
                i, choice = int(row["vision_sample_index"]), int(row["choice_vision"])
                key = (i, row["subject_id"])
                assert key not in seen
                seen.add(key)
                people.add(row["subject_id"])
                assert row["source_id"] == source_ids[i]
                assert int(row["true_label_vision"]) == labels[i]
                assert abs(float(row["noise_level"])-noise[i]) < 1e-12
                human_counts[i, choice] += 1
        assert len(people) == 20 and (human_counts.sum(1) > 0).all()
        np.testing.assert_allclose(human_counts/human_counts.sum(1, keepdims=True), target, rtol=0, atol=1e-14)
        applied = apply_pure_softmax(first, folder/"pure_softmax_pools.npz",
            checkpoint_sha256=report["checkpoint_sha256"], activation_sha256=report["activation_sha256"])
        np.testing.assert_array_equal(applied["summed_input"], inputs[PRIMARY_MODE])
        np.testing.assert_array_equal(applied["first_event_counts_by_bin"], temporal)
        np.testing.assert_allclose(applied["choice_probability"], probabilities[PRIMARY_MODE], rtol=0, atol=1e-14)
        blank = apply_pure_softmax(np.zeros((2, 90000), dtype=np.uint8), folder/"pure_softmax_pools.npz",
            checkpoint_sha256=report["checkpoint_sha256"], activation_sha256=report["activation_sha256"])
        assert not blank["summed_input"].any()
        np.testing.assert_allclose(blank["choice_probability"], 1/len(report["classes"]), rtol=0, atol=1e-14)
        for wrong in ("checkpoint", "activation"):
            try:
                apply_pure_softmax(first[:1], folder/"pure_softmax_pools.npz",
                    checkpoint_sha256="foreign" if wrong == "checkpoint" else report["checkpoint_sha256"],
                    activation_sha256="foreign" if wrong == "activation" else report["activation_sha256"])
            except ValueError:
                pass
            else:
                raise AssertionError("Foreign visual identity accepted")
        binary = first > 0
        # Independently reconstruct selectivity using only choice targets.
        global_mean = target.T@binary/target.sum(0)[:, None]
        all_means = [global_mean]
        for level in np.unique(noise):
            use = noise == level
            all_means.append(target[use].T@binary[use]/target[use].sum(0)[:, None])
        varied = (binary.sum(0) > 0) & (binary.sum(0) < len(binary))
        global_ids, expanded_ids = [], []
        for c in range(len(report["classes"])):
            margin = np.stack([matrix[c]-np.delete(matrix, c, axis=0).max(0) for matrix in all_means])
            global_ids.append(np.flatnonzero(varied & (margin[0] > 1e-12)))
            expanded_ids.append(np.flatnonzero(varied & (margin.max(0) > 1e-12)))
        for branch_folder, branch_report in choices:
            ids = global_ids if branch_folder.parent == OUT else expanded_ids
            for start in branch_report["tested_starts"]:
                saved = read(branch_folder/"search_starts"/f"{start['name']}.json")["result"]
                selected = [ids[c][support] for c, support in enumerate(saved["supports"])]
                score = np.column_stack([binary[:, group].sum(1) for group in selected])
                exp_score = np.exp(score-score.max(1, keepdims=True))
                probability = exp_score/exp_score.sum(1, keepdims=True)
                ce = float(np.mean(logsumexp(score, axis=1)-(score*target).sum(1)))
                assert abs(ce-start["cross_entropy"]) < 2e-12
                search_summaries.append(dict(task=task, family=branch_folder.parent.name,
                    name=start["name"], cross_entropy_nats=ce,
                    probability_Pearson_r=float(np.corrcoef(probability.ravel(), target.ravel())[0, 1]),
                    Brier=float(np.square(probability-target).sum(1).mean()),
                    selected_neurons=sum(map(len, selected))))
        pools = read(folder/"pure_softmax_pools.json")
        for c, pool in enumerate(pools):
            ids = np.asarray(pool["neuron_ids_0"])
            assert len(ids) == len(np.unique(ids)) == pool["neuron_count"]
            margins = np.stack([matrix[c, ids]-np.delete(matrix, c, axis=0)[:, ids].max(0)
                                for matrix in all_means])
            assert (margins.max(0) > 1e-12).all()
            assert pool["coefficient_for_every_neuron"] == 1 and pool["bias"] == 0
            pool_sizes.append(dict(task=task, option=pool["option"], selected_neurons=len(ids)))
        for mode, metrics in report["metrics"].items():
            score, probability = inputs[mode], probabilities[mode]
            direct_ce = float(np.mean(logsumexp(score, axis=1)-(score*target).sum(1)))
            assert abs(direct_ce-metrics["cross_entropy_nats"]) < 2e-12
            direct_probability = np.stack([np.exp(row-row.max())/np.exp(row-row.max()).sum() for row in score])
            np.testing.assert_allclose(direct_probability, probability, rtol=0, atol=1e-14)
            direct_r = float(np.corrcoef(probability.ravel(), target.ravel())[0, 1])
            assert abs(direct_r-metrics["probability_Pearson_r"]) < 2e-12
            summary.append(dict(task=task, mode=mode, images=len(target),
                probability_Pearson_r=direct_r, input_Pearson_r=metrics["input_Pearson_r"],
                cross_entropy_nats=direct_ce, Brier=metrics["Brier"],
                uniform_tie_choice_agreement_percent=100*metrics["uniform_tie_choice_agreement"],
                strict_choice_agreement_percent=100*metrics["strict_choice_agreement"], tied_images=metrics["tied_images"]))
            by_noise.extend(dict(task=task, mode=mode, **cell) for cell in metrics["by_noise"])
            by_option.extend(dict(task=task, mode=mode, **cell) for cell in metrics["by_option"])
        strict = choices[0][1]["metrics"][PRIMARY_MODE]
        summary.append(dict(task=task, mode="strict_global_selectivity_Softmax_pure_control", images=len(target),
            probability_Pearson_r=strict["probability_Pearson_r"], input_Pearson_r=strict["input_Pearson_r"],
            cross_entropy_nats=strict["cross_entropy_nats"], Brier=strict["Brier"],
            uniform_tie_choice_agreement_percent=100*strict["uniform_tie_choice_agreement"],
            strict_choice_agreement_percent=100*strict["strict_choice_agreement"], tied_images=strict["tied_images"]))
        primary_folder = OUT/"primary"/task
        primary_folder.mkdir(parents=True, exist_ok=True)
        for filename in ("pure_softmax_pools.npz", "pure_softmax_pools.json", "all_image_inputs.npz",
                         "selected_neurons.csv", "report.json", "secondary_weighted_same_support.json"):
            shutil.copy2(folder/filename, primary_folder/filename)
        common_ids = set.intersection(*(set(pool["neuron_ids_0"]) for pool in pools))
        model_index[task] = dict(primary_model=str(primary_folder/"pure_softmax_pools.npz"),
            source_folder=str(folder), selected_counts=report["selected_counts"],
            common_physical_neurons_across_all_option_pools=len(common_ids),
            selection_criterion="Lowest all-image human-choice cross entropy after Softmax; all coefficients 1, bias 0, temperature 1.",
            no_noise_input=True, global_optimum_not_claimed=True)
        primary_reports[task] = report
        checks.append(dict(task=task, images=len(target), subjects=len(people), human_choice_rows=len(seen),
            raw_human_targets_verified=True, all_image_runtime_replay_exact=True,
            probability_formula_independently_verified=True, temporal_events_exact=True,
            all_coefficients_one=True, bias_zero=True, temperature_one=True,
            selectivity_in_global_or_a_noise_stratum_verified=True,
            silent_input_zero_drive_uniform_probability=True, foreign_visual_identities_rejected=True,
            all_original_source_hashes_unchanged=True, all_candidate_local_audit_passed=True))
    csv_write(OUT/"comparison.csv", summary)
    csv_write(OUT/"by_noise.csv", by_noise)
    csv_write(OUT/"by_option.csv", by_option)
    csv_write(OUT/"neuron_counts.csv", pool_sizes)
    csv_write(OUT/"search_starts.csv", search_summaries)
    labels = {"previous_weighted_Softmax_zero_bias": "وزن‌دار قبلی، بایاس صفر",
              "previous_weighted_support_equal_sum_zero_bias": "حذف وزن از نورون‌های قبلی، بدون بازانتخاب",
              "previous_Pearson_selected_pure_zero_bias": "خالصِ قبلی با هدف همبستگی ورودی خام",
              PRIMARY_MODE: "خالصِ جدید با انتخاب نورون برای Softmax، ضریب ۱ و بایاس صفر",
              "same_new_support_weighted_Softmax_zero_bias": "کنترل ثانویه: وزن‌های غیرمنفی روی نورون‌های جدید، بایاس صفر"}
    lines = ["انتخاب خالص نورون‌های Conv3 با هدف احتمال انتخاب Softmax — ۲۰ نوامبر ۲۰۲۶", "",
             "تمام ۵۴۰ تصویر سه‌کلاسه و ۷۲۰ تصویر چهارکلاسه و انتخاب‌های انسانی موجود برای آن‌ها در برازش استفاده شدند.",
             "مدل اصلی: مجموع اسپایک نخستین نورون‌های منتخب با ضریب دقیقاً ۱، بایاس صفر، دمای Softmax برابر ۱.",
             "هیچ وزن آموخته‌شده، بهرهٔ برازش‌شده، تقسیم بر تعداد نورون‌های گروه یا بایاس گزینه‌ای در مدل خالص وجود ندارد.",
             "گروه هر گزینه در همهٔ نویزها ثابت است. نویز فقط در بررسی سلکتیویتهٔ کاندیدها استفاده شده؛ ورودی اجرای مدل نیست.",
             "معیار انتخاب مدل، کمترین cross entropy احتمال انتخاب انسان است؛ ضریب پیرسون و Brier جدا گزارش شده‌اند.",
             "۹۰هزار نورون اسکن شدند. علاوه بر سلکتیویته در مجموع تصاویر، سلکتیویته در حداقل یکی از نویزها هم پذیرفته شد تا همهٔ نورون‌های مرجع وزن‌دار امکان کاندیدشدن داشته باشند.",
             "جست‌وجوی چندشروعی با افزودن، حذف و تعویض انجام شد. برای اصلاح نهایی، افزودن یا حذف هم‌زمان دو نورون در گزینه‌های مختلف هم بررسی شد؛ در افزودن دوتایی، نورون نخست از حداکثر ۱۲۸ الگوی متمایز و نورون دوم از تمام کاندیدها بررسی می‌شود. هیچ بهینهٔ سراسری برای تمام ترکیب‌های ممکن ادعا نمی‌شود.", ""]
    for mode, label in labels.items():
        values = [primary_reports[t]["metrics"][mode] for t in ("3class", "4class")]
        lines.append(f"{label}: همبستگی احتمال سه‌کلاسه {values[0]['probability_Pearson_r']:.6f}، چهارکلاسه {values[1]['probability_Pearson_r']:.6f}؛ CE برابر {values[0]['cross_entropy_nats']:.6f} و {values[1]['cross_entropy_nats']:.6f}.")
    lines += ["", "تمام همبستگی‌های بالا مربوط به احتمال پس از Softmax با فراوانی انتخاب انسانی هستند. همبستگی خود ورودی، ستون جداگانهٔ comparison.csv است.",
              "توافق انتخاب، انتخاب گزینه با بیشترین ورودی است؛ در تساوی، میان گزینه‌های برنده به‌طور یکنواخت تصادفی انتخاب می‌شود.",
              "اسپایک‌های ۳۰ بازهٔ زمانی و هویت نورون‌های فیزیکی در خروجی حفظ شده‌اند. برای اجرای خوانش از primary/{task}/pure_softmax_pools.npz و apply_pure_softmax.py استفاده شود.",
              "کنترل وزن‌دار روی همین نورون‌های جدید یک مدل جداگانه است؛ وزن‌های آن در مدل خالص به‌کار نمی‌روند.",
              "این مرحله اجرای تازهٔ SNN، نمونه‌گیری گاوسی–پواسون یا اجرای Wang ندارد. DT، RT و اطمینان هدف برازش نیستند."]
    (OUT/"README_FA.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
    shutil.copy2(HERE/"apply_pure_softmax.py", OUT/"apply_pure_softmax.py")
    (OUT/"model_index.json").write_text(json.dumps(model_index, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    receipt = dict(status="complete_verified", tasks=checks, primary_models=model_index,
        pure_coefficients=1, pure_bias=0, fixed_softmax_temperature=1, no_fitted_gain=True,
        all_original_images_used=True, no_new_holdout_requirement=True,
        Gaussian_Poisson_Wang_not_run=True, no_DT_RT_confidence_targets=True)
    (OUT/"analysis_receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    files = {str(path.relative_to(OUT)).replace("\\", "/"): digest(path)
             for path in sorted(OUT.rglob("*")) if path.is_file() and path.name != "manifest.json"}
    (OUT/"manifest.json").write_text(json.dumps(dict(files_sha256=files,
        source_scripts_sha256={path.name: digest(path) for path in HERE.glob("*.py")}), indent=2)+"\n", encoding="utf-8")
    archive = OUT.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(OUT.rglob("*")):
            if path.is_file():
                z.write(path, path.relative_to(OUT.parent))
    print(json.dumps(dict(status="complete_verified", comparison=summary, selected_counts=pool_sizes,
                          archive=str(archive), archive_bytes=archive.stat().st_size)), flush=True)


if __name__ == "__main__":
    main()
