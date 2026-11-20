"""Check vector figures, provenance, links and final-size review; bundle results."""
import csv
from hashlib import file_digest
from html.parser import HTMLParser
import json
from pathlib import Path
import shutil
import statistics
import zipfile

from PIL import Image
import pdfplumber
from pypdf import PdfReader
from pypdf.generic import ContentStream

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT/"output/weighted_input_behavior_20261120_01"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf-8")


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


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
    report = read(OUT/"report.json")
    specification = read(OUT/"figure_specification.json")
    assert report["status"] == "complete_verified" and report["new_model_fits"] == report["new_Wang_runs"] == 0
    assert specification["figure_code_sha256"] == digest(HERE/"build_figures.py")
    assert digest(report["dataset_manifest"]) == report["dataset_manifest_sha256"]
    for task, info in report["tasks"].items():
        assert info["analysis_code_sha256"] == digest(HERE/"analyze_weighted_inputs.py")
        for path, expected in info["source_sha256"].items():
            assert digest(path) == expected, path
        assert abs(info["full_choice_probability_Pearson_r"]-{
            "3class": .9253732610979236, "4class": .9542858703515181}[task]) < 1e-12
        assert len(rows(OUT/task/"image_aggregate_comparison.csv")) == info["images"]
    pdf_path = Path(specification["pdf"])
    assert digest(pdf_path) == specification["pdf_sha256"] == digest(OUT/pdf_path.name)
    reader = PdfReader(pdf_path)
    assert len(reader.pages) == len(specification["figures"]) == 4
    page_qa = []
    with pdfplumber.open(pdf_path) as document:
        for i, (page, spec) in enumerate(zip(reader.pages, specification["figures"])):
            width = float(page.mediabox.width)*25.4/72
            height = float(page.mediabox.height)*25.4/72
            assert abs(width-spec["width_mm"]) < .01 and abs(height-spec["height_mm"]) < .01
            fonts = []
            for value in page["/Resources"]["/Font"].get_object().values():
                font = value.get_object()
                child = font.get("/DescendantFonts", [font])[0].get_object()
                descriptor = child["/FontDescriptor"].get_object()
                fonts.append(dict(name=str(font["/BaseFont"]), embedded_truetype="/FontFile2" in descriptor))
            assert all("Arial" in font["name"] and font["embedded_truetype"] for font in fonts)
            sizes = sorted({float(arguments[1]) for arguments, operation in ContentStream(page["/Contents"], reader).operations if operation == b"Tf"})
            assert min(sizes) >= 7. and {8., 9., 10.5}.issubset(sizes)
            objects = page["/Resources"].get("/XObject", {})
            objects = objects.get_object() if hasattr(objects, "get_object") else objects
            images = [key for key, value in objects.items() if value.get_object().get("/Subtype") == "/Image"]
            assert not images
            pg = document.pages[i]
            clipped = [char for char in pg.chars if char["x0"] < -.1 or char["x1"] > pg.width+.1 or
                       char["top"] < -.1 or char["bottom"] > pg.height+.1]
            assert not clipped
            name = spec["name"]
            svg = (OUT/f"{name}.svg").read_text(encoding="utf-8")
            assert "<text" in svg and "<image" not in svg
            with Image.open(OUT/f"{name}.png") as image:
                dpi = image.info.get("dpi")
                assert dpi and all(abs(value-500) < .1 for value in dpi)
                pixels = list(image.size)
            assert (HERE/f"review-{i+1}.png").is_file()
            page_qa.append(dict(page=i+1, figure=name, size_mm=[width, height], fonts=fonts,
                text_sizes_pt=sizes, raster_images=0, clipped_characters=0, png_pixels=pixels, png_dpi=list(dpi),
                editable_vector_text=True))
    parser = Parser()
    parser.feed((OUT/"report_fa.html").read_text(encoding="utf-8"))
    assert parser.links and all((OUT/path).is_file() for path in parser.links)
    shape_rows, summary = [], []
    for task, info in report["tasks"].items():
        table = rows(OUT/task/"psychometric_and_chronometric_by_noise.csv")
        entropy_assoc = {row["endpoint"]: row for row in info["current_time_associations"] if row["feature"] == "input_entropy"}
        summary.append(dict(task=task, images=info["images"], people=info["people"], observations=info["observations"],
            choice_probability_image_option_r=info["full_choice_probability_Pearson_r"],
            psychometric_five_noise_shape_r=info["psychometric_noise_mean_Pearson_r"],
            psychometric_MAE_pp=info["psychometric_noise_mean_MAE_pp"],
            psychometric_class_noise_r=info["psychometric_class_noise_Pearson_r"],
            input_entropy_DT_image_r=entropy_assoc["DT"]["Pearson_r"],
            input_entropy_RT_image_r=entropy_assoc["RT"]["Pearson_r"],
            input_entropy_DT_within_class_noise_r=entropy_assoc["DT"]["within_class_noise_Pearson_r"],
            input_entropy_RT_within_class_noise_r=entropy_assoc["RT"]["within_class_noise_Pearson_r"],
            input_entropy_DT_five_noise_shape_r=entropy_assoc["DT"]["noise_mean_shape_Pearson_r"],
            input_entropy_RT_five_noise_shape_r=entropy_assoc["RT"]["noise_mean_shape_Pearson_r"]))
        for endpoint in ("DT", "RT"):
            observed = [float(row[f"human_{endpoint}_s"]) for row in table]
            entropy = [float(row["input_entropy"]) for row in table]
            gap = [float(row["low_absolute_AMPA_gap_s"]) for row in table]
            centers = [statistics.mean(values) for values in (observed, entropy, gap)]
            scales = [statistics.pstdev(values) for values in (observed, entropy, gap)]
            for j, row in enumerate(table):
                shape_rows.append(dict(task=task, endpoint=endpoint, noise_percent=int(row["noise_percent"]),
                    observed_human_time_s=observed[j], human_time_z=(observed[j]-centers[0])/scales[0],
                    input_entropy=entropy[j], input_entropy_z=(entropy[j]-centers[1])/scales[1],
                    low_absolute_current_gap_s=gap[j], low_absolute_current_gap_z=(gap[j]-centers[2])/scales[2]))
    csv_write(OUT/"diagnostic_summary.csv", summary)
    csv_write(OUT/"standardized_shape_overlay_data.csv", shape_rows)
    write(OUT/"figure_QA.json", dict(status="passed", pages=page_qa,
        final_size_visual_review="All four final PDF pages rendered at 144 dpi and inspected. Footer/axis spacing was revised, re-rendered, and re-inspected; legends, labels, line weights, glyphs, plotted points and axes are clear.",
        pdf_sha256=digest(pdf_path), raster_deliveries_dpi=500))
    code = OUT/"code"
    code.mkdir(exist_ok=True)
    for filename in ("analyze_weighted_inputs.py", "build_figures.py", "finalize_delivery.py"):
        shutil.copy2(HERE/filename, code/filename)
    for task in ("3class", "4class"):
        destination = OUT/"source_model"/task
        destination.mkdir(parents=True, exist_ok=True)
        for filename in ("pooled_zero_bias_weights.npz", "pooled_zero_bias_pools.json"):
            shutil.copy2(ROOT/"output/noise_group_competition_20261120_01"/task/filename, destination/filename)
    receipt = dict(status="complete_verified", tasks=summary, all_original_images_used=True,
        new_choice_or_time_fits=0, new_Wang_runs=0, Gaussian_Poisson_sample_runs=0,
        no_new_human_exclusions=True, source_hashes_verified=True,
        expected_AMPA_not_membrane_pA=True, timing_overlays_are_standardized_shapes_not_predictions=True,
        figure_QA="passed", report_links="passed", pdf=str(pdf_path), pdf_sha256=digest(pdf_path))
    write(OUT/"analysis_receipt.json", receipt)
    (OUT/"README_FA.txt").write_text(
        "کیفیت جریان ورودیِ همان مدل وزن‌دار مشترک بین نویزها و بدون بایاس\n"
        "گزارش قابل‌مشاهده: report_fa.html؛ چهار شکل: input_currents، behavior_overlap، class_psychometrics، timing_associations.\n"
        "PDF چهارصفحه‌ای واقعاً برداری، SVG با متن قابل‌ویرایش و PNG با ۵۰۰ dpi موجودند. عرض نهایی همهٔ شکل‌ها ۱۷۳٫۸ mm؛ ارتفاع‌ها ۱۱۲، ۱۱۸، ۱۰۹ و ۱۱۸ mm.\n"
        "پروتکل، هویت مدل، فرمول ساخت جریان، تمام ردیف‌های میانگین و همبستگی‌ها در report.json و CSVها مستندند.\n"
        "جریان، امید AMPA معادل و بی‌بعد است؛ جریان غشایی pA یا نمونه‌گیری گاوسی–پواسون نیست.\n"
        "هیچ Wang یا مدل زمانی اجرا/برازش نشد. پنل‌های همپوشانی زمان، شکل استانداردشدهٔ میانگین پنج نویز را مقایسه می‌کنند؛ زمان‌های مشاهده‌شده و همبستگی تصویر به تصویر جدا گزارش شده‌اند.\n"
        "هیچ نورون، وزن، دادهٔ انسانی یا مدل قبلی تغییر نکرد. کدهای اصلی تحلیل از پوشهٔ work/weighted_input_behavior_20261120_01 در فضای کاری اجرا شده‌اند؛ نسخهٔ کدها برای بازبینی در code/ و خود مدل ثابت در source_model/ قرار دارد.\n"
        "هیچ فایل یا پیام به GitHub یا سرویس دیگری ارسال نشد.\n", encoding="utf-8")
    entries = [dict(path=str(path.relative_to(OUT)).replace("\\", "/"), bytes=path.stat().st_size, sha256=digest(path))
               for path in sorted(OUT.rglob("*")) if path.is_file() and path.name != "delivery_manifest.json"]
    write(OUT/"delivery_manifest.json", dict(files=entries, pdf_primary_path=str(pdf_path)))
    archive = OUT.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(OUT.rglob("*")):
            if path.is_file():
                z.write(path, path.relative_to(OUT.parent))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
    write(HERE/"analysis_status.json", dict(status="complete_verified", remaining_work=[],
        report=str(OUT/"report_fa.html"), pdf=str(pdf_path), archive=str(archive), archive_bytes=archive.stat().st_size))
    print(json.dumps(dict(status="complete_verified", figures=4, tasks=summary,
        archive=str(archive), archive_bytes=archive.stat().st_size, pdf=str(pdf_path))), flush=True)


if __name__ == "__main__":
    main()
