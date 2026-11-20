"""Build the reviewed report, vector comparison figure, and combined CSV exports."""
import csv
from hashlib import file_digest
from html import escape
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np

from apply_pool_weights import apply_pools

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/"output/conv3_noise_specific_test_20261120_01"
SOURCE=ROOT/"work/joint_conv3_wang_20261114_v3"
LEVELS=(.68,.74,.80,.86,.92)
FA={"cow":"گاو","dog":"سگ","horse":"اسب","car":"خودرو","cup":"فنجان","pear":"گلابی"}


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf-8")


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def csv_write(path,rows):
    keys=list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,keys)
        writer.writeheader()
        writer.writerows(rows)


def load():
    data={}
    for task in ("3class","4class"):
        folder=OUT/task
        receipt=read(folder/"selection_receipt.json")
        assert receipt["status"]=="complete_verified" and receipt["all_full_layer_single_addition_audits_passed"]
        assert not receipt["any_size_cap_reached"]
        for entry in receipt["files"]:
            assert digest(folder/entry["name"])==entry["sha256"]
        data[task]=dict(pools=read(folder/"per_noise_pools.json"),unions=read(folder/"class_unions.json"),receipt=receipt,
                        provenance=read(folder/"input_provenance.json"))
    return data


def independent_application_check(data):
    checks=[]
    for task,item in data.items():
        folder=OUT/task
        with np.load(SOURCE/f"conv3_first_bin_{task}.npz",allow_pickle=False) as source:
            first=source["first_bin"]
            checkpoint=source["checkpoint_sha256"].item()
            activation=source["activation_sha256"].item()
        with np.load(folder/"pool_activity_all_test.npz",allow_pickle=False) as reference:
            for mode,prefix in (("noise_specific","specific_pool"),("uniform_union","uniform_union")):
                result=apply_pools(first,folder/"pool_weights.npz",checkpoint_sha256=checkpoint,
                    activation_sha256=activation,noise=reference["noise"] if mode=="noise_specific" else None,mode=mode)
                np.testing.assert_array_equal(result["first_event_counts"],reference[prefix+"_first_event_counts"])
                np.testing.assert_allclose(result["fraction_by_bin"],reference[prefix+"_fraction_by_bin"],atol=3e-8,rtol=0)
                checks.append(dict(task=task,mode=mode,images=len(first),status="passed",true_class_labels_supplied=False))
        try:
            apply_pools(first[:1],folder/"pool_weights.npz",checkpoint_sha256="wrong",activation_sha256=activation,noise=.68)
        except ValueError:
            pass
        else:
            raise AssertionError("Wrong checkpoint identity was accepted")
    write(OUT/"application_validation.json",dict(status="passed",checks=checks,
        incompatible_checkpoint_rejected=True,independent_application_code_sha256=digest(HERE/"apply_pool_weights.py")))


def figure(data):
    fonts=[Path("C:/Windows/Fonts")/name for name in ("arial.ttf","arialbd.ttf","ariali.ttf","arialbi.ttf")]
    for font in fonts:
        assert font.is_file()
        font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({"font.family":"Arial","font.size":8,"axes.labelsize":9,
        "xtick.labelsize":8,"ytick.labelsize":8,"pdf.fonttype":42,"ps.fonttype":42,
        "svg.fonttype":"none","text.color":"#203b4d","axes.labelcolor":"#203b4d",
        "xtick.color":"#344f60","ytick.color":"#344f60","axes.linewidth":.6})
    width,height=173.8,111
    fig,axes=plt.subplots(2,3,figsize=(width/25.4,height/25.4),gridspec_kw=dict(hspace=.60,wspace=.17))
    fig.subplots_adjust(left=.105,right=.86,bottom=.16,top=.89)
    cmap=LinearSegmentedColormap.from_list("slate_blue_teal",["#f3f7f9","#c7dbe2","#5a9eac","#14546a"])
    norm=Normalize(.25,1.)
    keys=("single","pool","held")
    titles=("Best single neuron","Selected pool","Held objects")
    for row,task in enumerate(("3class","4class")):
        classes=data[task]["receipt"]["classes"]
        lookup={(g["class_name"],g["noise"]):g for g in data[task]["pools"]}
        for col,key in enumerate(keys):
            ax=axes[row,col]
            values=np.empty((len(classes),5))
            for c,name in enumerate(classes):
                for n,noise in enumerate(LEVELS):
                    g=lookup[name,noise]
                    values[c,n]=(g["best_single_metrics"] if key=="single" else g["metrics"] if key=="pool" else g["held_object_diagnostic"])["worst_rival_auc"]
            mesh=ax.pcolormesh(np.arange(6),np.arange(len(classes)+1),values,cmap=cmap,norm=norm,
                edgecolors="white",linewidth=.7,rasterized=False)
            for c in range(len(classes)):
                for n in range(5):
                    ax.text(n+.5,c+.5,f"{values[c,n]:.2f}",ha="center",va="center",fontsize=7.5,
                        color="white" if values[c,n]>=.82 else "#203b4d")
            ax.set_xlim(0,5)
            ax.set_ylim(len(classes),0)
            ax.set_xticks(np.arange(5)+.5,[str(round(100*v)) for v in LEVELS])
            ax.set_yticks(np.arange(len(classes))+.5,[name.capitalize() for name in classes] if col==0 else [])
            ax.tick_params(axis="both",length=0,pad=4)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_title(titles[col],fontsize=8.5,pad=8)
            ax.text(-.055,1.055,chr(65+row*3+col),transform=ax.transAxes,ha="left",va="bottom",
                fontsize=10.5,fontweight="bold")
            if col==0:
                ax.set_ylabel(f"{len(classes)} classes",fontsize=9,labelpad=7)
            if row==1:
                ax.set_xlabel("Noise (%)",fontsize=9,labelpad=6)
    color_ax=fig.add_axes([.888,.245,.016,.52])
    colorbar=fig.colorbar(mesh,cax=color_ax,ticks=[.25,.5,.75,1.])
    colorbar.solids.set_rasterized(False)
    colorbar.solids.set_edgecolor("face")
    colorbar.ax.tick_params(labelsize=8,length=2,width=.6)
    colorbar.outline.set_linewidth(.6)
    colorbar.set_label("Worst-rival AUROC",fontsize=9,labelpad=6)
    fig.text(.105,.050,"36 images per class and noise; 5 object-held folds refit the complete neuron selection.",fontsize=7.2)
    fig.text(.105,.018,"Selected pools use TEST labels. Held objects apply to pool selection; the SNN saw other object views.",fontsize=7.2)
    for extension in ("pdf","svg","png"):
        fig.savefig(OUT/f"selectivity_comparison.{extension}",dpi=500,facecolor="white")
    plt.close(fig)
    write(OUT/"figure_specification.json",dict(width_mm=width,height_mm=height,intended_manuscript_width_mm=173.8,
        family="Arial",fonts=[dict(path=str(font),sha256=digest(font)) for font in fonts],
        pdf="Vector cells and editable embedded TrueType text",svg="Editable text with Arial font references",
        font_sizes_pt=dict(axis_title=9,tick_and_colorbar_label=8,panel_letter=10.5,cell_label=7.5,notes=7.2),
        raster_preview_dpi=500,source=str(HERE/"build_delivery.py"),source_sha256=digest(__file__)))


def exports_and_html(data):
    summary,unions_flat,details=[],[],[]
    for task,item in data.items():
        for pool in item["pools"]:
            summary.append(dict(task=task,class_name=pool["class_name"],noise_percent=round(pool["noise"]*100),
                neuron_count=pool["neuron_count"],best_single_neuron_id_0=pool["best_single_neuron"]["neuron_id_0"],
                best_single_worst_rival_auc=pool["best_single_metrics"]["worst_rival_auc"],
                pool_worst_rival_auc=pool["metrics"]["worst_rival_auc"],
                held_object_worst_rival_auc=pool["held_object_diagnostic"]["worst_rival_auc"]))
        for union in item["unions"]:
            name=union["class_name"]
            for neuron in union["neurons"]:
                unions_flat.append(dict(task=task,class_name=name,**{k:v for k,v in neuron.items() if k!="selected_at_noise"},
                    selected_at_noise_percent=";".join(str(round(100*v)) for v in neuron["selected_at_noise"]),
                    best_single_at_noise_percent=";".join(str(round(100*float(level))) for level,neuron_id in union["best_single_neuron_id_0_by_noise"].items() if neuron_id==neuron["neuron_id_0"])))
        task_fa="سه‌کلاسه" if task=="3class" else "چهارکلاسه"
        for pool in sorted(item["pools"],key=lambda p:(p["class_id"],p["noise"])):
            cells=[]
            means=pool["metrics"]["mean_fraction_by_image_class"]
            for index,neuron in enumerate(pool["neuron_ids_0"],1):
                coordinates=f"({neuron//225}, {neuron%225//15}, {neuron%15})"
                best="بهترین تک‌نورون" if neuron==pool["best_single_neuron"]["neuron_id_0"] else ""
                cells.append(f"<tr><td>{index}</td><td>{neuron}</td><td dir='ltr'>{coordinates}</td><td>{best}</td></tr>")
            details.append(f"<details><summary>{task_fa} / {FA[pool['class_name']]} / نویز {round(pool['noise']*100)}٪ — {pool['neuron_count']} نورون</summary>"
                f"<p>وزن هر نورون: <span dir='ltr'>1/{pool['neuron_count']}</span>. AUROC مقابل سخت‌ترین رقیب: {pool['metrics']['worst_rival_auc']:.3f}.</p>"
                "<table><thead><tr><th>ترتیب</th><th>شناسه از صفر</th><th>کانال، سطر، ستون از صفر</th><th>نقش</th></tr></thead><tbody>"+"".join(cells)+"</tbody></table></details>")
    csv_write(OUT/"summary_all_classes.csv",summary)
    csv_write(OUT/"class_union_neurons.csv",unions_flat)
    count_rows=[]
    for task,item in data.items():
        label="سه‌کلاسه" if task=="3class" else "چهارکلاسه"
        for union in item["unions"]:
            groups=[g for g in item["pools"] if g["class_name"]==union["class_name"]]
            counts="".join(f"<td>{g['neuron_count']}</td>" for g in groups)
            count_rows.append(f"<tr><td>{label}</td><td>{FA[union['class_name']]}</td>{counts}<td><strong>{union['neuron_count']}</strong></td></tr>")
    metric_tables=[]
    for task,item in data.items():
        label="سه‌کلاسه" if task=="3class" else "چهارکلاسه"
        rows=[]
        for pool in sorted(item["pools"],key=lambda p:(p["class_id"],p["noise"])):
            rows.append(f"<tr><td>{FA[pool['class_name']]}</td><td>{round(pool['noise']*100)}٪</td><td>{pool['neuron_count']}</td>"
                f"<td>{pool['best_single_metrics']['worst_rival_auc']:.3f}</td><td>{pool['metrics']['worst_rival_auc']:.3f}</td><td>{pool['held_object_diagnostic']['worst_rival_auc']:.3f}</td></tr>")
        metric_tables.append(f"<h3>{label}</h3><table><thead><tr><th>کلاس</th><th>نویز</th><th>نورون</th><th>بهترین تک‌نورون</th><th>ترکیب منتخب</th><th>اعتبارسنجی اشیاء</th></tr></thead><tbody>"+"".join(rows)+"</tbody></table>")
    html="""<!doctype html><html lang="fa" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ترکیب نورون‌های conv3 برای هر سطح نویز</title><style>
body{margin:0;background:#f3f6f8;color:#203b4d;font-family:Arial,sans-serif;line-height:1.9}main{max-width:1060px;margin:28px auto;padding:32px;background:white;border:1px solid #dbe6eb;border-radius:12px}h1{font-size:25px;line-height:1.6;margin:0 0 8px}h2{font-size:20px;margin:30px 0 12px}h3{font-size:17px}p{margin:10px 0}a{color:#196780}table{width:100%;border-collapse:collapse;margin:12px 0 22px;font-size:14px}td,th{padding:7px 10px;border-bottom:1px solid #dbe6eb;text-align:center}th{background:#edf4f6;font-weight:bold}td:first-child,th:first-child{text-align:right}img{max-width:100%;height:auto}details{border:1px solid #dbe6eb;border-radius:7px;margin:10px 0;padding:8px 14px}summary{cursor:pointer;font-weight:bold}details table{max-width:650px}.note{border-right:4px solid #3b8193;padding:10px 16px;background:#edf4f6}.muted{color:#536e7e;font-size:13px}.downloads{display:flex;flex-wrap:wrap;gap:10px}.downloads a{padding:5px 12px;background:#edf4f6;border-radius:6px}code{direction:ltr;unicode-bidi:embed} @media(max-width:700px){main{margin:0;padding:18px}table{font-size:11px}td,th{padding:5px 3px}}
</style><main><h1>ترکیب نورون‌های conv3 به تفکیک کلاس و نویز</h1>
<p class="muted">۲۰ نوامبر ۲۰۲۶ | مدل ثابت و آموزش‌دیدهٔ K8 با آستانه‌های کانالی ذخیره‌شده | ۵۴۰ تصویر سه‌کلاسه و ۷۲۰ تصویر چهارکلاسه</p>
<p>فعالیت هر ۹۰هزار نورون مکانی conv3 برای تمام ۱۲۶۰ تصویر نویزی بررسی شد. مبنای تحلیل، خروجی کامل و تأییدشدهٔ اجرای GPU موجود در پروژه است؛ در این تحلیل اجرای کامل جدید انجام نشده است. هش فایل‌های اصلی همهٔ تصاویر و انطباق فعالیت مکانی با خروجی تجمیع‌شدهٔ مرجع دوباره بررسی شدند.</p>
<div class="note">برای هر کلاس و هر نویز یک ترکیب جدا ساخته شده است. مجموعهٔ تجمیعی هر کلاس، اجتماع همین پنج ترکیب است و بهترین تک‌نورون هر پنج سطح نویز را در خود دارد.</div>
<h2>تعداد نورون‌های انتخاب‌شده</h2><table><thead><tr><th>تست</th><th>کلاس</th><th>۶۸٪</th><th>۷۴٪</th><th>۸۰٪</th><th>۸۶٪</th><th>۹۲٪</th><th>اجتماع یکتا</th></tr></thead><tbody>"""+"".join(count_rows)+"""</tbody></table>
<h2>معیار و روش انتخاب</h2><p>پاسخ هر نورون، وقوع یا عدم وقوع اولین اسپایک در ۳۰ بازهٔ ترتیب زمانی است. نامزدهای هر کلاس باید در آن کلاس، از تک‌تک کلاس‌های رقیب میانگین فعالیت بیشتری داشته باشند. ترکیب از بهترین تک‌نورون همان نویز شروع می‌شود و نورون‌های مکمل با جست‌وجوی افزایشی و تعویضی به آن اضافه می‌شوند. الگوهای فعالیت کاملاً یکسان تکرار نشده‌اند.</p>
<p>هدف، بیشینه‌کردن AUROC مقابل سخت‌ترین کلاس رقیب و سپس میانگین AUROC مقابل رقباست. در انتخاب‌های هم‌امتیاز، پاسخ بیشتر به کلاس هدف و سپس شناسهٔ کوچک‌تر اولویت دارد. تعداد نورون‌ها با توقف بهبود امتیاز تعیین شده است. سقف حفاظتی ۱۲۸ نورون در هیچ‌یک از ۳۵ ترکیب نهایی فعال نشده است.</p>
<p>برای هر ترکیب، افزودن همهٔ نامزدهای مثبتِ باقیمانده در کل لایه نیز بررسی شد و هیچ افزودن تک‌نورونی بهتری وجود نداشت. ترکیب‌ها بهترین نتیجهٔ پیدا‌شده در این جست‌وجو هستند؛ بهینه‌بودن سراسریِ همهٔ ترکیب‌های ممکن اثبات نشده است. وزن نورون‌ها برابر و نامنفی است.</p>
<h2>تفکیک کلاس‌ها و اعتبارسنجی</h2><div class="note">ستون «ترکیب منتخب» روی همان TEST مورد استفاده برای انتخاب محاسبه شده و توصیفی است. در اعتبارسنجی پنج‌تکه، کل انتخاب فقط روی اشیاء بخش انتخاب دوباره انجام شد و روی اشیاء کنارگذاشته‌شده سنجیده شد. خود SNN ثابت قبلاً نماهای دیگری از این اشیاء را دیده است؛ این نتیجه، آزمون اشیاء کاملاً جدید برای کل مدل نیست.</div>
<p>عدد ۰٫۵ در AUROC یعنی سطح تصادفی. «فنجان» چهارکلاسه در اعتبارسنجی نیز تفکیک بالایی دارد؛ «اسب» سه‌کلاسه و «گاو» چهارکلاسه افت زیادی نشان می‌دهند. امتیاز بالای حاصل از انتخاب روی خود TEST را نباید به تصاویر جدید تعمیم داد.</p>
<img src="selectivity_comparison.svg" alt="مقایسه AUROC بهترین تک‌نورون، ترکیب منتخب و اعتبارسنجی اشیاء"><p class="muted">شکل برداری در اندازهٔ نهایی ۱۷۳٫۸ × ۱۱۱ میلی‌متر، با Arial. عدد هر خانه حداقل AUROC مقابل کلاس‌های رقیب است.</p>
"""+"".join(metric_tables)+"""<h2>فایل‌های قابل استفاده</h2><div class="downloads"><a href="summary_all_classes.csv">خلاصهٔ ۳۵ ترکیب</a><a href="class_union_neurons.csv">شناسه و عضویت اجتماع نورون‌ها</a><a href="selectivity_comparison.pdf">شکل PDF برداری</a><a href="3class/selected_neurons.csv">نورون‌های سه‌کلاسه</a><a href="4class/selected_neurons.csv">نورون‌های چهارکلاسه</a></div>
<p>در پوشهٔ هر تست، <code>per_noise_pools.json</code> ترکیب‌های هر نویز و بهترین تک‌نورون، <code>class_unions.json</code> اجتماع کلاس‌ها، <code>pool_weights.npz</code> وزن‌های قابل اعمال، و <code>pool_activity_all_test.npz</code> فعالیت هر ترکیب برای همهٔ تصاویر را نگه می‌دارند. فایل‌های اعتبارسنجی، عضویت اشیاء و منشأ ورودی‌ها نیز در همان پوشه موجودند.</p>
<p>برای استفاده از ترکیب مخصوص هر نویز باید سطح نویز معلوم باشد. حالت میانگین مساوی روی کل اجتماع نیز ذخیره شده و به سطح نویز نیاز ندارد؛ کیفیت این حالت در <code>uniform_union_summary.csv</code> جداگانه آمده است. تابع <code>apply_pool_weights.py</code> فقط فعالیت conv3، هویت مدل و در حالت مخصوص نویز، سطح نویز را دریافت می‌کند؛ برچسب کلاس ورودی ندارد. بازسازی هر دو حالت برای تمام ۱۲۶۰ تصویر دوباره بررسی شده است.</p>
<p>شناسهٔ نورون از صفر برابر است با <code>channel × 225 + row × 15 + column</code>. کانال در بازهٔ ۰ تا ۳۹۹ و سطر و ستون در بازهٔ ۰ تا ۱۴ هستند. نسخهٔ شمارش از یک نیز در CSVها موجود است. واحد خروجی سهم نورون‌های دارای اسپایک است؛ بازه‌های زمانی میلی‌ثانیه و شمارش‌ها هرتز نیستند.</p>
<h2>شناسه‌های هر ترکیب</h2><p>هر ردیف را برای مشاهدهٔ نورون‌ها باز کنید.</p>"""+"".join(details)+"""<p class="muted">مدل، آستانه‌ها و نتایج قبلی تغییر نکردند. آموزش SNN، شبیه‌سازی Wang و استفاده از داده‌های رفتاری در این تحلیل انجام نشد. منشأ علمی و هش فایل‌ها در رسیدهای همراه ثبت شده‌اند.</p></main></html>"""
    (OUT/"report_fa.html").write_text(html,encoding="utf-8")
    shutil.copy2(HERE/"apply_pool_weights.py",OUT/"apply_pool_weights.py")
    provenance=OUT/"provenance"
    provenance.mkdir(exist_ok=True)
    for name in ("select_noise_pools.py","build_delivery.py","replay_all_test.py"):
        shutil.copy2(HERE/name,provenance/name)
    benchmark=read(HERE/"replay_progress_3class.json")
    write(OUT/"local_cpu_benchmark.json",dict(**benchmark,status="three_image_comparison_only_not_full_replay",
        used_for_selection=False,interpretation="CPU first-event timing differs from the original GPU archive; authoritative archived GPU events were used."))


if __name__=="__main__":
    data=load()
    independent_application_check(data)
    figure(data)
    exports_and_html(data)
    print(json.dumps(dict(status="delivery_built",classes=7,pools=35,original_images=1260,output=str(OUT))))
