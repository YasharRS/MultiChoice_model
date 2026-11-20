"""Render the measured input/behavior comparison and a Persian review report."""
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
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/"output/conv3_pool_behavior_20261120_01"
FA={"cow":"گاو","dog":"سگ","horse":"اسب","car":"خودرو","cup":"فنجان","pear":"گلابی"}
ARM_FA={"delivered_specific":"همین ترکیب‌های مخصوص نویز","delivered_union":"اجتماع ثابت هر کلاس","object_held_specific":"انتخاب مجدد با کنارگذاشتن اشیاء"}
COLORS=["#c4dce7","#91bdcf","#599caf","#287d91","#124e68"]


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf-8")


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def rows(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def csv_write(path,data):
    keys=list(dict.fromkeys(key for row in data for key in row))
    with Path(path).open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,keys);writer.writeheader();writer.writerows(data)


def axes_style(ax):
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["bottom","left"]].set_color("#9fb2bf")
    ax.tick_params(labelsize=8,length=3,width=.6)
    ax.grid(axis="y",linewidth=.45,color="#dce6eb")
    ax.set_axisbelow(True)


def setup():
    fonts=[Path("C:/Windows/Fonts")/name for name in ("arial.ttf","arialbd.ttf","ariali.ttf","arialbi.ttf")]
    for font in fonts: font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({"font.family":"Arial","font.size":8,"axes.labelsize":9,"axes.titlesize":8.5,
        "xtick.labelsize":8,"ytick.labelsize":8,"axes.linewidth":.6,"lines.linewidth":1,
        "text.color":"#203b4d","axes.labelcolor":"#203b4d","xtick.color":"#365160","ytick.color":"#365160",
        "pdf.fonttype":42,"ps.fonttype":42,"svg.fonttype":"none"})
    return [dict(path=str(font),sha256=digest(font)) for font in fonts]


def input_figure(report):
    fig,axes=plt.subplots(2,4,figsize=(173.8/25.4,109/25.4))
    fig.subplots_adjust(left=.09,right=.982,bottom=.16,top=.93,wspace=.40,hspace=.56)
    letter=0
    for row,task in enumerate(("3class","4class")):
        with np.load(OUT/task/"delivered_specific_inputs.npz",allow_pickle=False) as z:
            noise=z["noise"];labels=z["labels"];classes=z["classes"].tolist()
            edges=(z["tick_edges"]-z["tick_edges"][0])*.1
            average=z["bin_integral_expected_AMPA_state_s"]/(np.diff(edges)[None,:,None]/1000.)
        ymax=max(float(average[(noise==level)&(labels==c),:,c].mean(0).max()) for c in range(len(classes)) for level in (.68,.74,.80,.86,.92))*1000.*1.1
        for c,name in enumerate(classes):
            ax=axes[row,c]
            axes_style(ax)
            for at,level in enumerate((.68,.74,.80,.86,.92)):
                values=average[(noise==level)&(labels==c),:,c].mean(0)*1000.
                ax.stairs(values,edges,color=COLORS[at],linewidth=1.)
            ax.set_xlim(0,500);ax.set_ylim(0,ymax)
            ax.set_xticks([0,250,500]);ax.set_title(name.capitalize(),pad=8)
            ax.text(-.05,1.04,chr(65+letter),transform=ax.transAxes,fontsize=10.5,fontweight="bold")
            letter+=1
            if c==0: ax.set_ylabel(f"{len(classes)} classes\nAMPA drive (x 10^-3)",fontsize=9)
            if row==1: ax.set_xlabel("Time (ms)",fontsize=9)
        if row==0:
            ax=axes[0,3];ax.set_axis_off()
            handles=[Line2D([],[],color=color,linewidth=1.,label=f"{level}%") for color,level in zip(COLORS,(68,74,80,86,92))]
            ax.legend(handles=handles,loc="upper left",frameon=False,title="Noise",fontsize=8,title_fontsize=9,
                      handlelength=2.,labelspacing=.7)
    fig.text(.09,.055,"Delivered pools; mean input to the target-class pool, over 36 target images per noise.",fontsize=7.2)
    fig.text(.09,.020,"Pool-size-normalized first events; 30 bins mapped to 500 ms; isolated expected AMPA drive.",fontsize=7.2)
    return fig


def behavior_figure(report):
    fig,axes=plt.subplots(2,3,figsize=(173.8/25.4,119/25.4))
    fig.subplots_adjust(left=.10,right=.983,bottom=.14,top=.86,wspace=.55,hspace=.67)
    legend=[Line2D([],[],color="#243c4c",marker="o",markersize=3,label="Human"),
            Line2D([],[],color="#3b81a1",marker="s",markersize=3,label="Delivered pools"),
            Line2D([],[],color="#2e918a",marker="^",markersize=3,label="Held pools")]
    fig.legend(handles=legend,loc="upper center",bbox_to_anchor=(.53,.99),ncol=3,frameon=False,fontsize=7.5)
    for row,task in enumerate(("3class","4class")):
        info=report["tasks"][task]
        cells=rows(OUT/task/"class_noise_summary.csv")
        ax=axes[row,0];axes_style(ax)
        levels=np.array([68,74,80,86,92])
        def curve(arm,field):
            return [100*np.mean([float(c[field]) for c in cells if c["arm"]==arm and int(c["noise_percent"])==level]) for level in levels]
        ax.plot(levels,curve("delivered_specific","human_accuracy"),color="#243c4c",marker="o",markersize=3,linewidth=1)
        ax.plot(levels,curve("delivered_specific","input_leader_accuracy"),color="#3b81a1",marker="s",markersize=3,linewidth=1)
        ax.plot(levels,curve("object_held_specific","input_leader_accuracy"),color="#2e918a",marker="^",markersize=3,linewidth=1)
        ax.set_xticks(levels);ax.set_xlim(66,94);ax.set_ylim(0,100);ax.set_yticks([0,50,100])
        ax.set_ylabel(f"{len(info['classes'])} classes\nAccuracy (%)",fontsize=9)
        ax.set_xlabel("Noise (%)",fontsize=9);ax.set_title("Choice",pad=8)
        with np.load(OUT/task/"object_held_specific_inputs.npz",allow_pickle=False) as z:
            share=z["relative_charge_share"];noise=z["noise"]
        ordered=np.sort(share,axis=1);x=ordered[:,-1]-ordered[:,-2]
        image=rows(OUT/task/"image_aggregate_comparison.csv")
        direct=next(m for m in info["direct"] if m["arm"]=="object_held_specific")
        for col,endpoint in ((1,"DT"),(2,"RT")):
            ax=axes[row,col];axes_style(ax)
            y=np.array([float(record[f"human_{endpoint}_s"]) for record in image])
            ax.scatter(x,y,s=7,color="#328391",alpha=.30,edgecolors="none",rasterized=False)
            ax.set_xlabel("Input winner margin",fontsize=9);ax.set_ylabel(f"Mean human {endpoint} (s)",fontsize=9)
            ax.set_title(endpoint+" association",pad=8)
            ax.set_xlim(-.015,max(.15,float(x.max())*1.08))
            r=direct[f"winner_margin_vs_{endpoint}_Pearson_r"]
            adjusted=direct[f"winner_margin_vs_{endpoint}_within_class_noise_r"]
            ax.text(.96,.95,f"r = {r:.2f}\nWithin cell r = {adjusted:.2f}",transform=ax.transAxes,
                ha="right",va="top",fontsize=7.2,bbox=dict(facecolor="white",edgecolor="none",alpha=.9,pad=2))
        for col in range(3):
            axes[row,col].text(-.10,1.065,chr(65+row*3+col),transform=axes[row,col].transAxes,fontsize=10.5,fontweight="bold")
    fig.text(.10,.044,"DT/RT panels: held pools; one dot per image; observed human arithmetic means.",fontsize=7.2)
    fig.text(.10,.014,"Input winner margin = largest minus second-largest relative AMPA charge. These are input diagnostics.",fontsize=7.2)
    return fig


def validate(report):
    checks=[]
    for task,data in report["tasks"].items():
        cells=rows(OUT/task/"class_noise_summary.csv")
        for metric in data["direct"]:
            group=[row for row in cells if row["arm"]==metric["arm"]]
            for key in ("input_leader_accuracy","agreement_with_human_choices"):
                np.testing.assert_allclose(np.mean([float(row[key]) for row in group]),metric[key],atol=1e-12,rtol=0)
            with np.load(OUT/task/f"{metric['arm']}_inputs.npz",allow_pickle=False) as z:
                dose=z["bin_integral_expected_AMPA_state_s"].sum(1)
                np.testing.assert_allclose(dose,z["total_charge_by_channel"],atol=1e-14,rtol=0)
                rates=z["equivalent_input_hz"];width=np.diff(z["tick_edges"])*.1/1000.
                assert (rates>=0).all() and np.isfinite(rates).all()
                assert np.max(np.einsum("ntk,t->nk",rates,width))<=1+1e-12
            checks.append(dict(task=task,arm=metric["arm"],status="passed",checks="cell means replay summary; AMPA integrals replay doses; pool-average event mass <=1"))
        with np.load(HERE/f"{task}_private_probe_predictions.npz",allow_pickle=False) as z:
            actual=z["observed"].mean(1)
            for name,score in data["probe"].items():
                predicted=z[name].mean(1)
                assert (predicted[:,-1]>predicted[:,-2]).all() and (predicted[:,-2]>0).all()
                for at,endpoint in ((-2,"DT"),(-1,"RT")):
                    np.testing.assert_allclose(abs(predicted[:,at]-actual[:,at]).mean(),score[endpoint]["image_MAE_s"],atol=1e-12,rtol=0)
            checks.append(dict(task=task,arm="all_crossfit_probes",status="passed",checks="all held predictions finite; DT>0; RT>DT; independently replayed time MAEs"))
    write(OUT/"numeric_review.json",dict(status="passed",checks=checks,original_analysis_code_sha256=digest(HERE/"analyze_inputs.py")))


def report_html(report):
    direct_rows=[];probe_rows=[];direct_csv=[];probe_csv=[];detail_tables=[]
    for task,info in report["tasks"].items():
        title="سه‌کلاسه" if task=="3class" else "چهارکلاسه"
        ci=info["uncertainty"]["conditional_fixed_predictions_object_and_participant_bootstrap_95_percent"]
        for m in info["direct"]:
            interval=ci[m["arm"]]["agreement"]
            direct_rows.append(f"<tr><td>{title}</td><td>{ARM_FA[m['arm']]}</td><td>{100*m['agreement_with_human_choices']:.1f}٪<small>{100*interval[0]:.1f} تا {100*interval[1]:.1f}٪</small></td><td>{100*m['input_leader_accuracy']:.1f}٪</td><td>{m['winner_margin_vs_DT_Pearson_r']:.3f}</td><td>{m['winner_margin_vs_RT_Pearson_r']:.3f}</td><td>{m['winner_margin_vs_DT_within_class_noise_r']:.3f}</td><td>{m['winner_margin_vs_RT_within_class_noise_r']:.3f}</td></tr>")
            direct_csv.append(dict(**m,choice_agreement_CI95_low=interval[0],choice_agreement_CI95_high=interval[1]))
        for name,label in (("known_noise_mean","فقط سطح نویز"),("input_probe","فقط ویژگی‌های جریان"),("input_plus_noise_probe","جریان + سطح نویز")):
            p=info["probe"][name]
            probe_rows.append(f"<tr><td>{title}</td><td>{label}</td><td>{1000*p['DT']['image_MAE_s']:.1f}</td><td>{p['DT']['image_Pearson_r']:.3f}</td><td>{1000*p['RT']['image_MAE_s']:.1f}</td><td>{p['RT']['image_Pearson_r']:.3f}</td></tr>")
            probe_csv.append(dict(task=task,probe=name,choice_image_Brier=p["choice_image_Brier"],
                DT_MAE_ms=1000*p["DT"]["image_MAE_s"],DT_Pearson_r=p["DT"]["image_Pearson_r"],DT_R2=p["DT"]["image_R2"],
                RT_MAE_ms=1000*p["RT"]["image_MAE_s"],RT_Pearson_r=p["RT"]["image_Pearson_r"],RT_R2=p["RT"]["image_R2"]))
        selected=[row for row in rows(OUT/task/"class_noise_summary.csv") if row["arm"]=="delivered_specific"]
        lines=[]
        for c in selected:
            def f(key): return "—" if c[key] in ("","None") else f"{float(c[key]):.3f}"
            lines.append(f"<tr><td>{FA[c['class_name']]}</td><td>{c['noise_percent']}٪</td><td>{100*float(c['agreement_with_human_choices']):.1f}٪</td><td>{f('winner_margin_vs_DT_r')}</td><td>{f('winner_margin_vs_RT_r')}</td><td>{float(c['human_DT_s']):.3f}</td><td>{float(c['human_RT_s']):.3f}</td></tr>")
        detail_tables.append(f"<details><summary>{title}: هر کلاس و سطح نویز، ترکیب‌های تحویلی</summary><table><thead><tr><th>کلاس</th><th>نویز</th><th>توافق با انتخاب</th><th>r با DT</th><th>r با RT</th><th>DT انسان (s)</th><th>RT انسان (s)</th></tr></thead><tbody>"+"".join(lines)+"</tbody></table></details>")
    csv_write(OUT/"direct_summary.csv",direct_csv);csv_write(OUT/"timing_probe_summary.csv",probe_csv)
    incremental=[]
    for task,info in report["tasks"].items():
        title="سه‌کلاسه" if task=="3class" else "چهارکلاسه"
        for endpoint in ("DT","RT"):
            base=info["probe"]["known_noise_mean"][endpoint]["image_MAE_s"]
            proposed=info["probe"]["input_plus_noise_probe"][endpoint]["image_MAE_s"]
            interval=info["uncertainty"]["probe_increment_over_known_noise"]["intervals_95_percent"][endpoint]["MAE_improvement_s"]
            incremental.append(f"<tr><td>{title}</td><td>{endpoint}</td><td>{1000*(base-proposed):+.2f}</td><td dir='ltr'>[{1000*interval[0]:+.2f}, {1000*interval[1]:+.2f}]</td></tr>")
    human=[]
    for task,info in report["tasks"].items():
        title="سه‌کلاسه" if task=="3class" else "چهارکلاسه"
        hm=info["human_means"]
        human.append(f"<tr><td>{title}</td><td>{info['images']}</td><td>{info['observations']}</td><td>{100*hm['accuracy']:.1f}٪</td><td>{hm['DT_s']:.3f}</td><td>{hm['RT_s']:.3f}</td><td>{100*hm['different_person_same_image_choice_agreement']:.1f}٪</td></tr>")
    html="""<!doctype html><html lang="fa" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>شباهت ورودی ترکیب‌های conv3 به رفتار</title>
<style>body{font-family:Arial,sans-serif;margin:0;background:#f3f6f8;color:#203b4d;line-height:1.95}main{max-width:1150px;margin:25px auto;padding:30px;background:white;border:1px solid #dce6eb;border-radius:12px}h1{font-size:24px;margin:0}h2{font-size:19px;margin:28px 0 12px}p{margin:10px 0}.muted{font-size:13px;color:#597280}.note{background:#edf4f6;border-right:4px solid #398897;padding:12px 16px;margin:14px 0}table{width:100%;border-collapse:collapse;font-size:13px;margin:12px 0 20px}th,td{padding:8px 6px;border-bottom:1px solid #dce6eb;text-align:center}th{background:#edf4f6}td:first-child{text-align:right}small{display:block;font-size:11px;color:#526e7d}img{max-width:100%;height:auto}a{color:#196780}code{direction:ltr;unicode-bidi:embed}details{border:1px solid #dce6eb;padding:10px 14px;margin:12px 0;border-radius:6px}summary{cursor:pointer;font-weight:bold}.downloads{display:flex;gap:10px;flex-wrap:wrap}.downloads a{padding:5px 12px;background:#edf4f6;border-radius:6px}@media(max-width:760px){main{margin:0;padding:16px}table{font-size:10px}td,th{padding:5px 2px}}</style>
<main><h1>جریان ورودی ترکیب‌های conv3 چقدر به رفتار شبیه است؟</h1><p class="muted">۲۰ نوامبر ۲۰۲۶ | ۱۲۶۰ تصویر | ۲۰ نفر در هر تست | مدل K8 ثابت و ترکیب‌های ساخته‌شده در همین گفتگو</p>
<div class="note">برتری جریان ورودیِ همین ترکیب‌های مخصوص نویز با انتخاب افراد در سه‌کلاسه <strong>۴۷٫۵٪</strong> و در چهارکلاسه <strong>۶۳٫۹٪</strong> توافق دارد. با کنارگذاشتن اشیاء هنگام انتخاب نورون، این اعداد به <strong>۳۶٫۹٪</strong> و <strong>۵۷٫۴٪</strong> می‌رسند. ارتباط مستقیم قدرت ورودی با DT و RT، بعد از کنترل کلاس و نویز، نزدیک صفر است.</div>
<h2>داده و تعریف مقایسه</h2><p>دادهٔ رفتاری همان نسخهٔ پاک‌سازی‌شدهٔ فعلی DT3+C1 است؛ هیچ رکورد یا مقدار جدیدی حذف یا تغییر داده نشد. هر ردیف رفتاری با تست، شناسهٔ تصویر اصلی، کلاس، نویز و شمارهٔ تصویر بینایی تطبیق داده شد. برای هر تصویر، میانگین پاسخ‌های معتبر افراد محاسبه شد.</p>
<table><thead><tr><th>تست</th><th>تصویر</th><th>مشاهدهٔ معتبر</th><th>دقت انسان</th><th>DT میانگین (s)</th><th>RT میانگین (s)</th><th>توافق دو فرد روی یک تصویر</th></tr></thead><tbody>"""+"".join(human)+"""</tbody></table>
<p>فعالیت اولین اسپایک هر ترکیب بر تعداد نورون‌های آن تقسیم شد تا بزرگی گروه‌ها باعث برتری مصنوعی نشود. سپس همان ۳۰ بازه روی پنجرهٔ ۵۰۰ میلی‌ثانیه‌ای پروژه نگاشت شدند. نرخ معادل برابر <code>1000 × (count / pool size) / bin width ms</code> است. ورودی مورد بررسی، امید رسانایی نرمال‌شدهٔ AMPA با ثابت زمانی ۲ میلی‌ثانیه و جهش <code>2.1/25</code> است. هیچ بهرهٔ کلاسی یا انسانی برای ساخت این جریان‌ها برازش نشد.</p>
<p>این کمیت، ورودی نرمال‌شدهٔ AMPA است. محاسبهٔ جریان واقعی غشاء برحسب pA به ولتاژ غشاء در اجرای مدار نیاز دارد. زمان‌بندی ۵۰۰ میلی‌ثانیه‌ای نیز نگاشت صریح بازه‌های ترتیبی مدل است، نه اندازه‌گیری زمانی conv3.</p>
<h2>شکل ورودی‌های ساخته‌شده</h2><img src="input_currents.svg" alt="ورودی AMPA هر ترکیب در پنج سطح نویز"><p class="muted">ترکیب‌های تحویلی: میانگین ورودی هر گروه در پاسخ به ۳۶ تصویر کلاس خودش در هر نویز. اندازهٔ نهایی این شکل ۱۷۳٫۸ × ۱۰۹ میلی‌متر است.</p>
<h2>توافق مستقیم با انتخاب‌ها و ارتباط با زمان‌ها</h2><p>انتخاب ورودی، کانالی است که طی ۵۰۰ میلی‌ثانیه بیشترین ورودی AMPA را دریافت کند. توافق با افراد، سهم پاسخ‌های انسانی مطابق همین انتخاب است؛ این عدد با دقت تشخیص کلاس فرق دارد. «قدرت برتری» اختلاف سهم جریانِ برنده و رقیب دوم است. r ضریب همبستگی پیرسون این قدرت با میانگین DT یا RT هر تصویر است؛ ضریب همبستگی درصد شباهت نیست.</p>
<table><thead><tr><th>تست</th><th>نوع ترکیب</th><th>توافق با افراد و بازهٔ ۹۵٪</th><th>دقت کلاس</th><th>r با DT</th><th>r با RT</th><th>r با DT درون کلاس/نویز</th><th>r با RT درون کلاس/نویز</th></tr></thead><tbody>"""+"".join(direct_rows)+"""</tbody></table>
<p>مرجع انتخاب تصادفی برای سه‌کلاسه ۳۳٫۳٪ و برای چهارکلاسه ۲۵٪ است. توافق دو فرد نیز در جدول داده آمده است و سقف قطعی عملکرد مدل محسوب نمی‌شود. گروه‌های تحویلی روی همهٔ برچسب‌های TEST انتخاب شده‌اند و مقایسهٔ آن‌ها توصیفی است. در ردیف «کنارگذاشتن اشیاء»، انتخاب نورون برای هر تکه فقط روی اشیاء دیگر انجام شده؛ این ردیف ترکیب‌های بازانتخاب‌شده را می‌سنجد، نه همان فهرست نهایی ثابت را.</p>
<img src="behavior_associations.svg" alt="توافق انتخاب و ارتباط جریان با DT و RT"><p class="muted">اندازهٔ نهایی ۱۷۳٫۸ × ۱۱۹ میلی‌متر. نمودارهای زمانی، همبستگی ورودیِ گروه‌های انتخاب‌شده بدون دیدن اشیای ارزیابی با زمان مشاهده‌شدهٔ انسان را نشان می‌دهند.</p>
<h2>از جریان، DT و RT را چقدر می‌توان پیش‌بینی کرد؟</h2><div class="note">برای خطا برحسب میلی‌ثانیه، یک نگاشت تشخیصی ساده جدا از مدار Wang برازش شد. پنج تکهٔ اشیاء با پنج گروه افراد ترکیب شدند: ۲۵ برازش برای هر تست. هم انتخاب نورون و هم برازش نگاشت فقط از بخش آموزش استفاده کردند. ضرایب زیر پیش‌بینی زمانیِ بومی Wang نیستند.</div>
<p>ویژگی‌ها شامل دوز هر کانال، سهم نسبی کانال‌ها، قدرت برتری، کل ورودی، مرکز زمانی و زمان رسیدن به ۲۵/۵۰/۷۵٪ دوز بودند. نگاشت Ridge با جریمهٔ ثابت ۱ و بدون جست‌وجوی بهترین پارامتر ساخته شد. زمان‌های مثبت با نگاشت لگاریتمی DT و فاصلهٔ RT−DT و اصلاح میانگین روی بخش آموزش بازسازی شدند؛ همیشه RT بزرگ‌تر از DT است.</p>
<table><thead><tr><th>تست</th><th>ورودی نگاشت</th><th>خطای متوسط DT (ms)</th><th>r پیش‌بینی DT</th><th>خطای متوسط RT (ms)</th><th>r پیش‌بینی RT</th></tr></thead><tbody>"""+"".join(probe_rows)+"""</tbody></table>
<p>مقایسهٔ منصفانه با «فقط سطح نویز» مهم است، چون برای انتخاب ترکیب مخصوص هر نویز، سطح نویز از قبل معلوم است. در نسخهٔ «جریان + سطح نویز»، میانگین‌های مخصوص نویز فقط از آموزش برآورد شدند و جریان‌ها فقط باقیمانده را پیش‌بینی کردند.</p>
<table><thead><tr><th>تست</th><th>زمان</th><th>بهبود خطا نسبت به فقط نویز (ms)</th><th>بازهٔ ۹۵٪ بهبود (ms)</th></tr></thead><tbody>"""+"".join(incremental)+"""</tbody></table>
<p>عدد مثبت یعنی افزودن جریان خطا را کم کرده است. بازهٔ هر چهار مقایسه صفر را شامل می‌شود. بنابراین در این بررسی، شواهد قابل اتکایی از اطلاعات اضافی جریان برای DT/RT فراتر از سطح نویز به دست نیامد. این نتیجه محدود به همین تبدیل ورودی و نگاشت تشخیصی است و نبود اطلاعات زمانی در همهٔ نگاشت‌ها را ثابت نمی‌کند.</p>
<h2>به تفکیک کلاس و نویز</h2>"""+"".join(detail_tables)+"""<h2>فایل‌ها و منشأ محاسبات</h2><div class="downloads"><a href="direct_summary.csv">خلاصهٔ توافق و همبستگی</a><a href="timing_probe_summary.csv">خلاصهٔ خطای DT/RT</a><a href="input_currents_and_behavior.pdf">شکل‌های برداری PDF</a><a href="3class/class_noise_summary.csv">کلاس/نویز سه‌کلاسه</a><a href="4class/class_noise_summary.csv">کلاس/نویز چهارکلاسه</a></div>
<p>پوشهٔ هر تست شامل سه فایل <code>*_inputs.npz</code> با نرخ‌های معادل، حالت و انتگرال AMPA، سهم ورودی و ویژگی‌های زمانی برای همهٔ تصاویر است. CSVهای <code>raw_input_correlations</code> همهٔ ویژگی‌های از پیش تعیین‌شده، ضرایب پیرسون و اسپیرمن و ارتباط درون کلاس/نویز را ثبت می‌کنند. CSVهای <code>probe_class_noise_metrics</code> و <code>prefix_diagnostics</code> خطاهای هر کلاس/نویز و نتیجهٔ بررسی ورودی در بازه‌های ۵۰ تا ۵۰۰ میلی‌ثانیه را نگه می‌دارند.</p>
<p>بازه‌های عدم‌قطعیت، حاصل ۱۰۰۰ بازنمونه‌گیری اشیاء و افراد یا گروه‌های افراد، مشروط به انتخاب‌ها و برازش‌های ذخیره‌شده هستند؛ تمام آموزش‌ها در هر بازنمونه تکرار نشده‌اند. سازگاری دو نیمهٔ افراد نیز با ۲۰۰ تقسیم تصادفی گزارش شده و سقف تصحیح‌شده محسوب نمی‌شود.</p>
<p class="muted">SNN ثابت قبلاً نماهای دیگری از همین اشیاء را دیده است. تطبیق با ارائهٔ انسانی در سطح شناسه/کلاس/نویز برقرار است؛ یکسان‌بودن دقیق پیکسل‌های ماسک تصادفی نویز در آزمایش انسانی مستقلاً ثابت نشده است. هیچ شبیه‌سازی Wang یا تغییر در مدل، نتایج قبلی و جریان‌های فعال پروژه انجام نشد. دادهٔ فردی و شناسهٔ شرکت‌کننده در بستهٔ خروجی منتشر نشده‌اند.</p></main></html>"""
    (OUT/"report_fa.html").write_text(html,encoding="utf-8")


def main():
    report=read(OUT/"report.json")
    assert report["status"]=="complete_verified" and report["code_sha256"]==digest(HERE/"analyze_inputs.py")
    validate(report)
    fonts=setup()
    figures=[("input_currents",input_figure(report),[173.8,109]),("behavior_associations",behavior_figure(report),[173.8,119])]
    with PdfPages(OUT/"input_currents_and_behavior.pdf") as pdf:
        for name,fig,size in figures:
            pdf.savefig(fig,facecolor="white")
            fig.savefig(OUT/(name+".svg"),facecolor="white")
            fig.savefig(OUT/(name+".png"),dpi=500,facecolor="white")
            plt.close(fig)
    write(OUT/"figure_specification.json",dict(figures=[dict(name=name,width_mm=size[0],height_mm=size[1],pdf_page=i+1) for i,(name,_,size) in enumerate(figures)],
        font_family="Arial",actual_fonts=fonts,axis_title_pt=9,ticks_pt=8,panel_letters_pt=10.5,main_curves_pt=1,minimum_text_pt=7.2,
        raster_preview_dpi=500,editable_masters=[name+".svg" for name,_,_ in figures],source_sha256=digest(__file__)))
    report_html(report)
    provenance=OUT/"provenance";provenance.mkdir(exist_ok=True)
    for name in ("analyze_inputs.py","build_report.py"):
        shutil.copy2(HERE/name,provenance/name)
    print(json.dumps(dict(status="report_and_figures_built",pages=2,task_observations={k:v["observations"] for k,v in report["tasks"].items()})))


if __name__=="__main__":
    main()
