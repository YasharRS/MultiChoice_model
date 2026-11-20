"""Verify delivered numbers, source integrity, native input receipt and vector QA."""
import csv
from hashlib import file_digest
from html.parser import HTMLParser
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np
from PIL import Image
import pdfplumber
from pypdf import PdfReader
from pypdf.generic import ContentStream

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT/"output/poisson_input_comparison_20261120_01"
TASKS = ("3class", "4class")
MODES = ("poisson_only", "gaussian_poisson", "mean_matched_poisson")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf-8")


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def corr(a, b):
    return float(np.corrcoef(np.asarray(a).ravel(), np.asarray(b).ravel())[0, 1])


def csv_write(path, data):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, list(data[0]))
        writer.writeheader()
        writer.writerows(data)


class Parser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attributes):
        self.links.extend(value for key, value in attributes if (tag, key) in (("img", "src"), ("a", "href")))


def main():
    receipt = read(OUT/"analysis_receipt.json")
    compatibility = read(OUT/"handoff/dry_run_compatibility.json")
    spec = read(OUT/"figure_specification.json")
    assert receipt["new_Wang_builds"] == receipt["new_Wang_runs"] == receipt["new_model_fits"] == 0
    assert compatibility["network_builds"] == compatibility["network_runs"] == 0
    assert compatibility["status"] == "input_interface_ready"
    assert not compatibility["mu0_calibrated_for_Wang"] and not compatibility["native_dynamics_tested"]
    assert spec["figure_code_sha256"] == digest(HERE/"build_figures.py")
    assert compatibility["validator_code_sha256"] == digest(HERE/"validate_handoff.py")
    assert compatibility["generator_code_sha256"] == digest(HERE/"input_generator.py") == digest(OUT/"handoff/input_generator.py")
    for path, expected in compatibility["target_source_sha256"].items():
        assert digest(path) == expected
    convergence, conditions, model_index = [], [], []
    total_images, original_probabilities = 0, {"3class": .9253732610979236, "4class": .9542858703515181}
    for task in TASKS:
        info = read(OUT/task/"report.json")
        assert info["status"] == "complete_verified"
        assert info["comparison_code_sha256"] == digest(HERE/"compare_inputs.py")
        assert info["generator_code_sha256"] == digest(HERE/"input_generator.py")
        assert info["Wang_network_builds"] == info["Wang_network_runs"] == 0
        assert info["old_weights_and_neurons_unchanged"] and info["no_new_choice_or_timing_fit"]
        for key in ("source_input", "source_model"):
            assert digest(info[key]) == info[key+"_sha256"]
        for path, expected in info["previous_analysis_source_sha256"].items():
            assert digest(path) == expected
        contract = next(t for t in compatibility["tasks"] if t["task"] == task)
        assert contract["all_images_covered"] and contract["same_dose_no_second_gain_or_duration_compensation"]
        assert contract["physical_batches_checked"] == info["images"]//20*2
        assert contract["maximum_default_tick_probability"] < 1
        with np.load(OUT/"handoff"/task/"input_capsule.npz", allow_pickle=False) as cap:
            events = cap["weighted_first_event_by_bin"]
            assert events.shape == (info["images"], 30, len(info["classes"]))
            assert not any(word in key.lower() for key in cap.files for word in ("human", "target", "true_label", "reaction_time", "decision_time"))
            assert cap["bias_is_zero"].item() and not cap["nominal_noise_required"].item()
            assert digest(OUT/"handoff"/task/"input_capsule.npz") == contract["capsule_sha256"]
        for gain in info["mu0_values"]:
            with np.load(OUT/task/f"mu0_{gain:g}_statistics.npz", allow_pickle=False) as z:
                target = z["human_choice_fraction"]
                assert target.shape == (info["images"], len(info["classes"]))
                np.testing.assert_allclose(target.sum(1), 1, rtol=0, atol=1e-12)
                np.testing.assert_array_equal(np.unique(np.rint(z["noise"]*100).astype(int)), [68, 74, 80, 86, 92])
                for noise in np.unique(z["noise"]):
                    for label in range(len(info["classes"])):
                        assert np.sum((z["noise"] == noise) & (z["labels"] == label)) == 36
                pop_sizes = (1, info["native_population_size"]) if gain == 1 else (info["native_population_size"],)
                for population in pop_sizes:
                    for mode in MODES:
                        prefix = f"M{population}_{mode}_"
                        row = next(s for s in info["summaries"] if s["mu0"] == gain and s["population_size"] == population and s["mode"] == mode)
                        p, leader = z[prefix+"mean_softmax_probability"], z[prefix+"leader_probability"]
                        assert np.isfinite(p).all() and np.isfinite(leader).all() and (p >= 0).all() and (leader >= 0).all()
                        np.testing.assert_allclose(p.sum(1), 1, atol=1e-12, rtol=0)
                        np.testing.assert_allclose(leader.sum(1), 1, atol=1e-12, rtol=0)
                        assert abs(corr(p, target)-row["mean_stochastic_softmax_r"]) < 1e-12
                        assert abs(corr(leader, target)-row["input_leading_frequency_r"]) < 1e-12
                        assert abs(np.square(p-target).sum(1).mean()-row["mean_stochastic_softmax_Brier"]) < 1e-12
                        assert abs(np.square(leader-target).sum(1).mean()-row["input_leading_frequency_Brier"]) < 1e-12
                        if mode == "poisson_only":
                            np.testing.assert_allclose(z[prefix+"expected_mean"], events.sum(1)*gain, atol=5e-13, rtol=0)
                            assert abs(row["expected_input_mean_softmax_r"]-original_probabilities[task]) < 1e-12
                        if mode == "mean_matched_poisson":
                            np.testing.assert_array_equal(z[prefix+"expected_mean"], z[f"M{population}_gaussian_poisson_expected_mean"])
                        assert abs(row["mean_count_theory_z"]) < 7
                        assert .95 < row["pooled_variance_observed_over_theory"] < 1.05
                        block = z[prefix+"block_softmax"]
                        block_r = [corr(part, target) for part in block]
                        half_difference = corr(block[:4].mean(0), target)-corr(block[4:].mean(0), target)
                        convergence.append(dict(task=task, mu0=gain, population_size=population, mode=mode,
                            repeats_per_image=row["repeats_per_image"], mean_softmax_r=row["mean_stochastic_softmax_r"],
                            softmax_MC_block_r_SE=float(np.std(block_r, ddof=1)/np.sqrt(8)),
                            softmax_MC_half_r_difference=half_difference,
                            input_leading_r=row["input_leading_frequency_r"],
                            input_leading_MC_block_r_SE=row["MC_block_r_SE"],
                            input_leading_MC_half_r_difference=row["MC_half_r_difference"]))
                        conditions.append(dict(task=task, mu0=gain, population_size=population, mode=mode,
                            observations=info["images"]*row["repeats_per_image"], theory_mean_z=row["mean_count_theory_z"],
                            observed_variance_over_theory=row["pooled_variance_observed_over_theory"]))
        destination = OUT/"source_model"/task
        destination.mkdir(parents=True, exist_ok=True)
        for filename in ("pooled_zero_bias_weights.npz", "pooled_zero_bias_pools.json"):
            source = ROOT/"output/noise_group_competition_20261120_01"/task/filename
            shutil.copy2(source, destination/filename)
        model_index.append(dict(task=task, images=info["images"], classes=info["classes"],
            model_weights=str((destination/"pooled_zero_bias_weights.npz").relative_to(OUT)),
            model_sha256=info["source_model_sha256"], native_pool_size=info["native_population_size"],
            input_capsule=f"handoff/{task}/input_capsule.npz", original_softmax_r=original_probabilities[task],
            same_model_for_all_noises=True, bias=0, retraining=False))
        total_images += info["images"]
    assert total_images == 1260 and len(conditions) == 36
    csv_write(OUT/"MonteCarlo_convergence.csv", convergence)
    csv_write(OUT/"count_moment_checks.csv", conditions)
    write(OUT/"model_index.json", model_index)
    primary = [r for r in convergence if r["mu0"] == 1 and r["population_size"] > 1]
    assert max(abs(r["softmax_MC_half_r_difference"]) for r in primary) < .001
    pdf = Path(spec["pdf"])
    assert digest(pdf) == spec["pdf_sha256"] == digest(OUT/pdf.name)
    reader = PdfReader(pdf)
    assert len(reader.pages) == len(spec["figures"]) == 3
    pages = []
    with pdfplumber.open(pdf) as document:
        for i, (page, figure) in enumerate(zip(reader.pages, spec["figures"])):
            width, height = float(page.mediabox.width)*25.4/72, float(page.mediabox.height)*25.4/72
            assert abs(width-figure["width_mm"]) < .01 and abs(height-figure["height_mm"]) < .01
            fonts = []
            for value in page["/Resources"]["/Font"].get_object().values():
                font = value.get_object()
                child = font.get("/DescendantFonts", [font])[0].get_object()
                descriptor = child["/FontDescriptor"].get_object()
                fonts.append(dict(name=str(font["/BaseFont"]), embedded_truetype="/FontFile2" in descriptor))
            assert all("Arial" in font["name"] and font["embedded_truetype"] for font in fonts)
            sizes = sorted({float(args[1]) for args, operation in ContentStream(page["/Contents"], reader).operations if operation == b"Tf"})
            assert min(sizes) >= 7 and {8., 9., 10.5}.issubset(sizes)
            objects = page["/Resources"].get("/XObject", {})
            objects = objects.get_object() if hasattr(objects, "get_object") else objects
            assert not [key for key, value in objects.items() if value.get_object().get("/Subtype") == "/Image"]
            pg = document.pages[i]
            clipped = [char for char in pg.chars if char["x0"] < -.1 or char["x1"] > pg.width+.1 or char["top"] < -.1 or char["bottom"] > pg.height+.1]
            assert not clipped, clipped[:3]
            svg = (OUT/f"{figure['name']}.svg").read_text(encoding="utf-8")
            assert "<text" in svg and "<image" not in svg
            with Image.open(OUT/f"{figure['name']}.png") as picture:
                dpi = picture.info.get("dpi")
                assert dpi and all(abs(value-500) < .1 for value in dpi)
                pixels = list(picture.size)
            assert (HERE/f"review-{i+1}.png").is_file()
            pages.append(dict(page=i+1, figure=figure["name"], size_mm=[width, height], fonts=fonts,
                text_sizes_pt=sizes, raster_image_objects=0, clipped_characters=0, png_pixels=pixels,
                png_dpi=list(dpi), editable_svg_text=True))
    parser = Parser()
    parser.feed((OUT/"report_fa.html").read_text(encoding="utf-8"))
    assert parser.links and all((OUT/path).is_file() for path in parser.links)
    qa = dict(status="passed", pages=pages, pdf_sha256=digest(pdf),
        final_size_review="All three PDF pages rendered at 144 dpi and visually inspected. Long y-labels and footer spacing revised and re-inspected; glyphs, legends, labels, curve weights and spike marks clear at intended size.")
    write(OUT/"figure_QA.json", qa)
    write(OUT/"protocol.json", dict(modes=list(MODES), primary_mu0=1, sigma_hz=4,
        Gaussian_refresh="independent per image/repetition/option/16.6-or-16.7-ms visual bin; shared within each option population",
        Poisson_sources="conditional independent sources per target neuron; exact 0.1-ms Bernoulli clock",
        zero_gate="entirely empty visual bins; padded slots; all times outside 50..550 ms; nonselective population sensory drive",
        dt_ms=.1, duration_ms=3000, stimulus_on_ms=50, stimulus_off_ms=550,
        original_neurons_and_weights_frozen=True, per_noise_model_selection=False, bias=0,
        gains=[.25, .5, 1, 2, 4], primary_repeats=4096, other_gain_repeats=512,
        mean_matched_control="deterministic exact mean of zero-rectified Gaussian plus native independent Poisson sources",
        native_network_executed=False, native_gain_calibrated=False,
        physical_conversion="mu0 * weighted_first_event / visual_bin_seconds -> already physical Hz per target neuron; apply exactly once",
        target_policy="unchanged controller/background/decision thresholds; no network was constructed",
        source_of_sigma="user-requested comparison at 4 Hz, not fitted as a physiological estimate",
        finite_clock_note="native PoissonGroup emits at most one spike per neuron/tick; aggregate Binomial sampling reproduces this, rather than continuous-Poisson multi-event ticks"))
    receipt.update(status="complete_verified", total_conditions=36,
        all_original_images_used=True, source_hashes_verified=True, probability_readouts_independently_recomputed=True,
        no_new_human_exclusions=True, figures_final_size_reviewed=True, figure_QA="passed", report_links="passed",
        max_primary_population_softmax_half_r_difference=max(abs(r["softmax_MC_half_r_difference"]) for r in primary),
        max_primary_population_leading_half_r_difference=max(abs(r["input_leading_MC_half_r_difference"]) for r in primary),
        full_comparison_and_theory_data_preserved=True, finalizer_code_sha256=digest(Path(__file__)))
    write(OUT/"analysis_receipt.json", receipt)
    code = OUT/"code"
    code.mkdir(exist_ok=True)
    for filename in ("input_generator.py", "compare_inputs.py", "validate_handoff.py", "build_figures.py", "finalize_delivery.py"):
        shutil.copy2(HERE/filename, code/filename)
    (OUT/"README_FA.txt").write_text(
        "مقایسهٔ فقط پواسون و گاوسی + پواسون برای همهٔ ۵۴۰ و ۷۲۰ تصویر\n"
        "گزارش فارسی قابل مشاهده: report_fa.html؛ PDF برداری سه‌صفحه‌ای: poisson_vs_gaussian_inputs.pdf.\n"
        "همان مدل وزن‌دار مثبت و بایاس صفر، مشترک بین نویزها. هیچ نورون یا وزنی دوباره آموزش داده نشد.\n"
        "mu0=1، sigma=4 Hz؛ گاوسی در هر بازهٔ دیداری ۱۶٫۶/۱۶٫۷ ms و به‌صورت مشترک در جمعیت یک گزینه نمونه می‌شود؛ اسپایک‌ها مستقل‌اند.\n"
        "۴۰۹۶ تکرار برای هر تصویر در بهرهٔ اصلی، ۵۱۲ تکرار در هر بهرهٔ حساسیت؛ جمعیت‌های واقعی ۳۶۰/۴۸۰ و کنترل تک‌نورونی بررسی شدند.\n"
        "کنترل پواسون با میانگین همسان، اثر افزایش میانگین بر اثر صفرکردن را از اثر واریانس گاوسی جدا می‌کند.\n"
        "خوانش Softmax و فراوانی بیشینهٔ جریان دو معیار جدا هستند. هیچ‌یک خروجی انتخاب ونگ نیست. همبستگی‌های DT/RT صرفاً رابطهٔ ویژگی ورودی با زمان انسانی‌اند.\n"
        "برای حفظ خوانش قبلی، فقط پواسون خط پایهٔ پیشنهادی است. گاوسی کنترل مقایسه‌ای مفیدی است؛ برتری رفتاری مدار را این آزمایش تعیین نمی‌کند.\n"
        "handoff/ شامل مولد مستقلِ نیازمند NumPy، همهٔ ورودی‌های فشرده، نمونهٔ بستهٔ اول و راهنماست. نرخ‌ها از قبل Hz هستند؛ بهره و تبدیل زمانی دوباره اعمال نشود.\n"
        "سازگاری قالب، زمان، واحد، NS و بسته‌ها با RateSchedule واقعی بررسی شده است. هیچ Wang ساخته یا اجرا نشد؛ mu0 بهینهٔ مدار هنوز کالیبره نشده است.\n"
        "نسخهٔ کدهای تحلیل برای بازبینی در code/ است؛ کدهای اصلی از work/poisson_input_comparison_20261120_01 در فضای کاری اجرا می‌شوند و گزارش‌ها مسیر/هش منابع آن را دارند. source_model/ مدل و اندیس نورون‌های ثابت را نگه می‌دارد.\n"
        "عرض نهایی شکل‌ها ۱۷۳٫۸ mm؛ ارتفاع‌ها ۱۲۱، ۱۲۱، ۱۱۱ mm. Arial در PDF جاسازی شده؛ SVG متن قابل ویرایش و PNG وضوح ۵۰۰ dpi دارد.\n"
        "جزئیات عددی: comparison_all_conditions.csv، by_noise_all_conditions.csv، MonteCarlo_convergence.csv، count_moment_checks.csv، analysis_receipt.json.\n"
        "هیچ فایل یا پیامی به GitHub یا سرویس دیگری ارسال نشد.\n", encoding="utf-8")
    entries = [dict(path=path.relative_to(OUT).as_posix(), bytes=path.stat().st_size, sha256=digest(path))
               for path in sorted(OUT.rglob("*")) if path.is_file() and path.name != "delivery_manifest.json"]
    write(OUT/"delivery_manifest.json", dict(files=entries, pdf_primary_path=str(pdf)))
    bundle = OUT.with_suffix(".zip")
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(OUT.rglob("*")):
            if path.is_file():
                z.write(path, path.relative_to(OUT.parent))
    with zipfile.ZipFile(bundle) as z:
        assert z.testzip() is None
        assert len(z.namelist()) == len(entries)+1
    write(HERE/"analysis_status.json", dict(status="complete_verified", remaining_work=[],
        report=str(OUT/"report_fa.html"), pdf=str(pdf), archive=str(bundle), archive_bytes=bundle.stat().st_size,
        archive_sha256=digest(bundle), Wang_builds=0, Wang_runs=0))
    print(json.dumps(dict(status="complete_verified", figures=3, all_images=total_images, conditions=36,
        primary_softmax_max_half_r_difference=receipt["max_primary_population_softmax_half_r_difference"],
        archive=str(bundle), archive_bytes=bundle.stat().st_size, pdf=str(pdf))), flush=True)


if __name__ == "__main__":
    main()
