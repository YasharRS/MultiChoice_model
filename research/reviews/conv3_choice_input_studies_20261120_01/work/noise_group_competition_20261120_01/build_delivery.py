"""Replay the new noise-independent zero-bias model and write the comparison report."""
import csv
from hashlib import file_digest
from html.parser import HTMLParser
import json
from pathlib import Path
import shutil
from zipfile import ZipFile,ZIP_DEFLATED

import numpy as np
from apply_pooled_no_bias import apply_pooled_no_bias

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/"output/noise_group_competition_20261120_01"
NAMES={
    "current_gated_with_bias":"روش قبلی: گروه مخصوص نویز + بایاس",
    "current_gated_drop_bias_no_refit":"همان گروه و وزن‌های قبلی؛ فقط حذف بایاس",
    "all_groups_mean_input_with_bias":"همهٔ گروه‌های نویز؛ میانگین امتیازهای قبلی با بایاس",
    "all_groups_mean_input_without_bias":"همهٔ گروه‌های نویز؛ همان وزن‌ها، بدون بایاس",
    "all_groups_uniform_probability_mixture":"همهٔ گروه‌های نویز؛ میانگین احتمال پنج خوانش",
    "all_groups_max_probability_competition":"همهٔ گروه‌ها؛ رقابت بر اساس بیشترین احتمال گزینه",
    "all_groups_joint_refit_without_bias":"همهٔ گروه‌ها؛ بازبرازش مشترک بدون بایاس و اعلام نویز",
    "gated_joint_refit_without_bias":"گروه مخصوص هر نویز؛ بازبرازش بدون بایاس"
}


def read(path):return json.loads(Path(path).read_bytes())


def write(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf-8")


def digest(path):
    with Path(path).open("rb") as stream:return file_digest(stream,"sha256").hexdigest()


def main():
    lines=[];checks=[];neurons=[]
    reports={task:read(OUT/task/"report.json") for task in ("3class","4class")}
    for task,data in reports.items():
        title="سه‌کلاسه" if task=="3class" else "چهارکلاسه"
        assert digest(data["source_weights"])==data["source_weights_sha256"]
        assert digest(data["source_activity"])==data["source_activity_sha256"]
        assert digest(data["target_source"])==data["target_source_sha256"]
        with np.load(data["source_activity"],allow_pickle=False) as z:
            first=z["first_bin"];checkpoint=z["checkpoint_sha256"].item();activation=z["activation_sha256"].item()
        applied=apply_pooled_no_bias(first,OUT/task/"pooled_zero_bias_weights.npz",
            checkpoint_sha256=checkpoint,activation_sha256=activation)
        with np.load(OUT/task/"pooled_zero_bias_input.npz",allow_pickle=False) as z:
            for key in ("weighted_first_event_by_bin","nonnegative_final_input","human_choice_probability"):
                np.testing.assert_allclose(applied[key],z[key],atol=1e-10,rtol=0)
        blank=apply_pooled_no_bias(np.zeros((1,90000),dtype=np.uint8),OUT/task/"pooled_zero_bias_weights.npz",
            checkpoint_sha256=checkpoint,activation_sha256=activation)
        np.testing.assert_array_equal(blank["nonnegative_final_input"],0.)
        np.testing.assert_allclose(blank["human_choice_probability"],1/len(data["classes"]),atol=1e-12,rtol=0)
        try:
            apply_pooled_no_bias(first[:1],OUT/task/"pooled_zero_bias_weights.npz",checkpoint_sha256="wrong",activation_sha256=activation)
        except ValueError:pass
        else:raise AssertionError("Foreign checkpoint accepted")
        checks.append(dict(task=task,status="passed",all_images_replayed=len(first),
            no_noise_or_true_label_argument=True,zero_neural_activity_has_no_class_preference=True))
        for model,score in data["metrics"].items():
            lines.append(f"<tr><td>{title}</td><td>{NAMES[model]}</td><td>{score['choice_probability_Pearson_r']:.3f}</td><td>{100*score['hard_choice_agreement_with_humans']:.1f}٪</td><td>{score['image_probability_Brier']:.4f}</td><td>{score['image_cross_entropy_nats']:.4f}</td></tr>")
    for task,data in reports.items():
        for name,head in zip(data["classes"],data["pooled_refit"]["heads"]):
            for neuron,value in zip(head["neuron_ids_0"],head["weights"]):
                neurons.append(dict(task=task,option=name,neuron_id_0=int(neuron),channel_0=int(neuron)//225,
                    row_0=int(neuron)%225//15,column_0=int(neuron)%15,weight=float(value)))
    with (OUT/"pooled_no_bias_neurons.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,list(neurons[0]));writer.writeheader();writer.writerows(neurons)
    html="""<!doctype html><html lang="fa" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>مقایسهٔ گروه‌های همهٔ نویزها و اثر بایاس</title><style>
body{font-family:Arial,sans-serif;line-height:1.95;background:#f3f6f8;color:#203b4d;margin:0}main{max-width:1100px;background:white;margin:25px auto;padding:30px;border:1px solid #dce6eb;border-radius:12px}h1{font-size:24px}h2{font-size:19px}table{width:100%;border-collapse:collapse;font-size:13px}td,th{padding:8px 6px;border-bottom:1px solid #dce6eb;text-align:center}th{background:#edf4f6}td:nth-child(2){text-align:right}a{color:#196780}.note{background:#edf4f6;border-right:4px solid #398897;padding:12px 16px}.muted{color:#597280;font-size:13px}code{direction:ltr;unicode-bidi:embed}@media(max-width:750px){main{margin:0;padding:16px}table{font-size:10px}}
</style><main><h1>خواندن هم‌زمان گروه‌های همهٔ نویزها و حذف بایاس</h1><p class="muted">۲۰ نوامبر ۲۰۲۶ | همهٔ ۵۴۰ و ۷۲۰ تصویر | صرفاً انتخاب‌های انسانی | مقایسهٔ برازش روی همین داده‌ها</p>
<h2>منشأ بایاس قبلی</h2><p>بایاس از conv3 یا پارامترهای اصلی Wang نیامده بود. در جست‌وجوی قبلی، یک عرض از مبدأ آماری به خوانش انتخاب اضافه شد: از لگاریتم فراوانی انتخاب گزینه‌ها در هر نویز شروع و همراه وزن‌ها بهینه شد. هدف آن جبران ترجیح پایهٔ گزینه‌ها و اختلاف سطح پاسخ گروه‌ها بود. پس از برازش، برای هر گزینه/نویز ثابت و برای همهٔ تصاویر آن نویز یکسان بود؛ به برچسب واقعی تصویر وابسته نبود.</p>
<p>این مؤلفه یک فرض اضافهٔ خوانش بود و بخشی از فعالیت نورون‌های conv3 محسوب نمی‌شود. جابه‌جایی مشترک امتیازها برای ذخیرهٔ نامنفی، احتمال انتخاب را تغییر نمی‌داد؛ تفاوت بایاس بین گزینه‌ها همچنان مؤثر بود. فایل <code>original_learned_biases.csv</code> در هر تست مقدار دقیق و انتخاب ایجادشده در غیاب فعالیت نورون را نشان می‌دهد.</p>
<h2>هم‌زمانی گروه‌ها چه معنایی دارد؟</h2><p>در روش قبلی، گروه‌های همهٔ گزینه‌ها رقابت می‌کردند، ولی فقط وزن‌های نویزِ اعلام‌شده خوانده می‌شد. در حالت جدید، اجتماع نورون‌های انتخاب‌شده برای پنج نویزِ هر گزینه، بدون دریافت سطح نویز، خوانده می‌شود. هر شناسهٔ فیزیکی یک بار در هر گزینه نگه داشته می‌شود و وزن مشترک آن روی همهٔ تصاویر بازبرازش می‌شود. خروجی همچنان سه یا چهار گزینه است.</p>
<p>جمع‌کردن امتیازهای گروه‌های جداگانه با وزن‌های قبلی با بازبرازش یک نگاشت مشترک فرق دارد. اولی در اینجا با میانگین پنج امتیاز هر گزینه سنجیده شد تا صرفاً پنج‌برابرشدن بهره باعث تفاوت نشود. میانگین‌گیری احتمال‌ها و رقابت بر مبنای بیشترین احتمال نیز جداگانه گزارش شده‌اند.</p>
<h2>نتیجهٔ عددی</h2><p>r همبستگی پیرسون بین احتمال‌های انتخاب مدل و فراوانی انتخاب انسانی در تمام تصویر×گزینه‌هاست؛ همبستگی جریان فیزیکی غشاء نیست. توافق، تطابق گزینهٔ بیشینه با پاسخ افراد است. برای Brier و آنتروپی متقاطع، مقدار کمتر بهتر است.</p>
<table><thead><tr><th>تست</th><th>حالت</th><th>r احتمال انتخاب</th><th>توافق با افراد</th><th>Brier</th><th>آنتروپی متقاطع</th></tr></thead><tbody>"""+"".join(lines)+"""</tbody></table>
<div class="note">با همین نورون‌ها و تنظیمات، خواندن همهٔ گروه‌ها بدون بازبرازش افت ایجاد کرد. بازبرازش مشترکِ بدون بایاس بخش زیادی از این افت را جبران کرد و به توافق حدود ۵۹٫۷٪ و ۸۳٫۵٪ رسید. این مدل به اعلام سطح نویز نیاز ندارد و ورودی آن صرفاً از فعالیت نورون‌ها ساخته می‌شود.</div>
<p>حذف سادهٔ بایاس از وزن‌های قبلی مقایسهٔ کافی نیست، چون وزن‌ها و بایاس با هم آموخته شده بودند. پس از بازبرازشِ بدون بایاس، نسخهٔ مخصوص هر نویز تقریباً همان توافق قبلی را بازسازی کرد. بنابراین بایاس برای دستیابی به آن توافق ضروری نبود؛ نسخهٔ پیشین فقط با حضور آن بهینه شده بود.</p>
<h2>مدل جدید بدون بایاس و اعلام نویز</h2><p>فایل‌های <code>pooled_zero_bias_weights.npz</code> و <code>pooled_zero_bias_pools.json</code> در پوشهٔ هر تست، وزن‌ها و نورون‌های مشترک را نگه می‌دارند. تابع همراه <code>apply_pooled_no_bias.py</code> فقط کد اولین اسپایک conv3 و هویت مدل بینایی را می‌گیرد؛ پارامتر نویز، کلاس واقعی و بایاس ندارد. در ورودی کاملاً ساکت، امتیاز هر گزینه صفر و احتمال‌ها مساوی‌اند.</p>
<p><a href="comparison.csv">تمام امتیازها</a> · <a href="pooled_no_bias_neurons.csv">نورون‌ها و وزن‌های مشترک بدون بایاس</a> · <a href="3class/original_learned_biases.csv">بایاس‌های قبلی سه‌کلاسه</a> · <a href="4class/original_learned_biases.csv">بایاس‌های قبلی چهارکلاسه</a></p>
<p class="muted">بازبرازش فقط روی اجتماع نورون‌های قبلی انجام شد و جست‌وجوی جدید تمام conv3 نبود. جریمه‌های L1 و L2 مطابق مقایسهٔ ثبت‌شده استفاده شدند؛ برتری یا افت همهٔ روش‌های ممکن ادعا نشده است. همهٔ نتایج روی همان تصاویر برازش توصیفی‌اند. این فایل‌ها ورودی وزن‌دار و خوانش Softmax هستند و شبیه‌سازی Wang یا جریان واقعی برحسب pA تولید نشده است. نسخه‌های قبلی تغییر نکردند.</p></main></html>"""
    (OUT/"report_fa.html").write_text(html,encoding="utf-8")
    shutil.copy2(HERE/"apply_pooled_no_bias.py",OUT/"apply_pooled_no_bias.py")
    provenance=OUT/"provenance";provenance.mkdir(exist_ok=True)
    for source in HERE.glob("*.py"):shutil.copy2(source,provenance/source.name)
    write(OUT/"independent_application_review.json",dict(status="passed",checks=checks,
        no_added_bias=True,source_file_hashes_still_match=True,code_sha256=digest(__file__)))
    write(OUT/"delivery_manifest.json",dict(files=[dict(path=p.relative_to(OUT).as_posix(),sha256=digest(p),bytes=p.stat().st_size)
        for p in sorted(OUT.rglob("*")) if p.is_file() and p.name!="delivery_manifest.json"]))
    package=ROOT/"output/noise_group_competition_20261120_01.zip"
    with ZipFile(package,"w",ZIP_DEFLATED,compresslevel=6) as archive:
        for p in sorted(OUT.rglob("*")):
            if p.is_file():archive.write(p,Path(OUT.name)/p.relative_to(OUT))
    with ZipFile(package) as archive:assert archive.testzip() is None
    write(HERE/"analysis_status.json",dict(status="complete_verified",package=str(package),package_bytes=package.stat().st_size,
        package_sha256=digest(package),remaining_work=[]))
    print("Noise-group and bias comparison verified and packaged.",flush=True)


if __name__=="__main__":main()
