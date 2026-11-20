"""Build the complete, choice-only human-supervised neuron-pool delivery."""
import os
for variable in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[variable]="1"
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from run_choice_search import ROOT,HERE,OUT,ACTIVITY,LEVELS,read,write,csv_write,digest
from apply_choice_pools import apply_choice_pools
from export_full_match import export

FA={"cow":"گاو","dog":"سگ","horse":"اسب","car":"خودرو","cup":"فنجان","pear":"گلابی"}


def fonts():
    paths=[Path("C:/Windows/Fonts")/name for name in ("arial.ttf","arialbd.ttf","ariali.ttf","arialbi.ttf")]
    for path in paths:font_manager.fontManager.addfont(str(path))
    plt.rcParams.update({"font.family":"Arial","font.size":8,"axes.labelsize":9,"axes.titlesize":8.5,
        "xtick.labelsize":8,"ytick.labelsize":8,"axes.linewidth":.6,"lines.linewidth":1.,
        "text.color":"#203b4d","axes.labelcolor":"#203b4d","xtick.color":"#365160","ytick.color":"#365160",
        "pdf.fonttype":42,"ps.fonttype":42,"svg.fonttype":"none"})
    return [dict(path=str(path),sha256=digest(path)) for path in paths]


def load():
    result={}
    for task in ("3class","4class"):
        folder=OUT/task
        source=read(folder/"result.json");control=read(folder/"previous_pool_matched_control.json")
        assert source["status"]==control["status"]=="complete_verified"
        assert source["analysis_code_sha256"]==digest(HERE/"run_choice_search.py")
        assert source["optimizer_code_sha256"]==digest(HERE/"choice_optimizer.py")
        export(task)
        empirical=read(folder/"full_match/result.json")
        with np.load(folder/"full_match/all_image_weighted_inputs.npz",allow_pickle=False) as z:
            human=z["human_choice_fraction"];full=z["human_choice_probability"];noise=z["noise"];labels=z["labels"]
        with np.load(folder/"held_predictions.npz",allow_pickle=False) as z:
            held=z["nested_selected"]
            np.testing.assert_allclose(z["human_choice_fraction"],human,atol=1e-12,rtol=0)
        result[task]=dict(source=source,empirical=empirical,control=control,human=human,full=full,held=held,noise=noise,labels=labels)
    return result


def replay_and_review(data):
    checks=[]
    for task,item in data.items():
        folder=OUT/task
        provenance=read(folder/"input_provenance.json")
        assert digest(provenance["activity"])==provenance["activity_sha256"]
        assert digest(provenance["human_dataset"])==provenance["human_dataset_sha256"]
        with np.load(provenance["activity"],allow_pickle=False) as z:
            first=z["first_bin"];checkpoint=z["checkpoint_sha256"].item();activation=z["activation_sha256"].item()
        for variant in (folder,folder/"full_match"):
            applied=apply_choice_pools(first,variant/"choice_pool_weights.npz",item["noise"],
                checkpoint_sha256=checkpoint,activation_sha256=activation)
            with np.load(variant/"all_image_weighted_inputs.npz",allow_pickle=False) as saved:
                for key in ("weighted_first_event_by_bin","nonnegative_final_input","human_choice_probability"):
                    np.testing.assert_allclose(applied[key],saved[key],atol=1e-10,rtol=0)
            for group in read(variant/"per_noise_pools.json"):
                assert group["optimizer_global_KKT_residual"]<=1e-5
                assert all(weight>0 for weight in group["weights"])
            checks.append(dict(task=task,variant=variant.relative_to(OUT).as_posix(),status="passed",
                images=len(first),true_labels_or_human_responses_supplied_at_inference=False,
                nonnegative_inputs=True,all_candidate_KKT=True))
        try:
            apply_choice_pools(first[:1],folder/"choice_pool_weights.npz",.68,
                checkpoint_sha256="wrong",activation_sha256=activation)
        except ValueError:pass
        else:raise AssertionError("Foreign checkpoint was accepted")
    write(OUT/"independent_application_review.json",dict(status="passed",checks=checks,
        incompatible_checkpoint_rejected=True,application_code_sha256=digest(HERE/"apply_choice_pools.py")))


def matched_comparison(data):
    result={}
    for task,item in data.items():
        with np.load(OUT/task/"previous_pool_matched_predictions.npz",allow_pickle=False) as z:old=z["held_probability"]
        with np.load(ROOT/f"output/conv3_noise_specific_test_20261120_01/{task}/pool_activity_all_test.npz",allow_pickle=False) as z:objects=z["object_id"]
        target=item["human"];new=item["held"]
        difference=np.sum(target*(np.log(np.maximum(new,1e-12))-np.log(np.maximum(old,1e-12))),axis=1)
        expected=item["control"]["held_metrics"]["image_cross_entropy_nats"]-item["source"]["held_results"]["nested_selected"]["image_cross_entropy_nats"]
        np.testing.assert_allclose(difference.mean(),expected,atol=1e-12,rtol=0)
        units={name:np.flatnonzero(objects==name) for name in np.unique(objects)}
        strata=[[name for name in units if name.split("/")[0]==label] for label in item["source"]["classes"]]
        rng=np.random.default_rng(112026+len(strata));draws=[]
        for _ in range(1000):
            ids=np.concatenate([units[str(name)] for group in strata for name in rng.choice(group,len(group),replace=True)])
            draws.append(float(difference[ids].mean()))
        result[task]=dict(held_CE_improvement_new_vs_same_head_on_old_pools=float(expected),CI95=np.percentile(draws,[2.5,97.5]).tolist(),
            draws=1000,method="Paired physical-object bootstrap within true class, conditional on fitted crossed predictions and cohort; no refitting.")
    write(OUT/"matched_comparison_review.json",dict(status="passed",tasks=result))


def confusion_figure(data):
    fig,axes=plt.subplots(2,3,figsize=(173.8/25.4,111/25.4))
    fig.subplots_adjust(left=.105,right=.86,bottom=.18,top=.91,hspace=.60,wspace=.23)
    cmap=LinearSegmentedColormap.from_list("academic_teal",["#f5f8fa","#bcd5df","#5597aa","#144f68"])
    norm=Normalize(0,1)
    for row,task in enumerate(("3class","4class")):
        item=data[task];classes=item["source"]["classes"]
        for col,(name,values) in enumerate((("Human",item["human"]),("All-image refit",item["full"]),("Held objects / people",item["held"]))):
            ax=axes[row,col]
            matrix=np.stack([values[item["labels"]==c].mean(0) for c in range(len(classes))])
            mesh=ax.pcolormesh(np.arange(len(classes)+1),np.arange(len(classes)+1),matrix,
                norm=norm,cmap=cmap,edgecolors="white",linewidth=.7,rasterized=False)
            for y in range(len(classes)):
                for x in range(len(classes)):
                    ax.text(x+.5,y+.5,f"{matrix[y,x]:.2f}",ha="center",va="center",fontsize=7.5,
                        color="white" if matrix[y,x]>.65 else "#203b4d")
            ax.set_ylim(len(classes),0);ax.set_xlim(0,len(classes))
            ax.set_xticks(np.arange(len(classes))+.5,[name.capitalize() for name in classes])
            ax.set_yticks(np.arange(len(classes))+.5,[name.capitalize() for name in classes] if col==0 else [])
            ax.tick_params(length=0,pad=4,labelsize=8)
            for spine in ax.spines.values():spine.set_visible(False)
            ax.set_title(name,fontsize=8.5,pad=8)
            ax.text(-.055,1.055,chr(65+row*3+col),transform=ax.transAxes,fontsize=10.5,fontweight="bold")
            if col==0:ax.set_ylabel(f"{len(classes)} choices\nTrue image class",fontsize=9,labelpad=5)
            if row==1:ax.set_xlabel("Chosen option",fontsize=9,labelpad=7)
    color_ax=fig.add_axes([.888,.25,.016,.5])
    colorbar=fig.colorbar(mesh,cax=color_ax,ticks=[0,.5,1.]);colorbar.solids.set_rasterized(False);colorbar.solids.set_edgecolor("face")
    colorbar.ax.tick_params(labelsize=8,length=2,width=.6);colorbar.outline.set_linewidth(.6)
    colorbar.set_label("Choice probability",fontsize=9,labelpad=6)
    fig.text(.105,.060,"All-image refit: best tested full-data human-choice match; descriptive on the fitted images.",fontsize=7.2)
    fig.text(.105,.025,"Held result: complete nested reselection of neurons, weights and penalty; five object and five person folds.",fontsize=7.2)
    return fig


def curves_figure(data):
    fig,axes=plt.subplots(1,2,figsize=(173.8/25.4,80/25.4))
    fig.subplots_adjust(left=.105,right=.98,bottom=.24,top=.80,wspace=.30)
    colors=["#263d4c","#3b81a1","#238e87"]
    styles=[("Human","human","o"),("All-image refit","full","s"),("Held objects / people","held","^")]
    for col,task in enumerate(("3class","4class")):
        ax=axes[col];item=data[task];k=len(item["source"]["classes"])
        for color,(label,key,marker) in zip(colors,styles):
            values=[100*item[key][item["noise"]==level][np.arange((item["noise"]==level).sum()),item["labels"][item["noise"]==level]].mean() for level in LEVELS]
            ax.plot(np.array(LEVELS)*100,values,color=color,label=label,marker=marker,markersize=3,linewidth=1.)
        ax.set_xlim(66,94);ax.set_ylim(0,100);ax.set_xticks(np.array(LEVELS)*100);ax.set_yticks([0,25,50,75,100])
        ax.set_xlabel("Noise (%)",fontsize=9);ax.set_ylabel("Correct choice probability (%)",fontsize=9)
        ax.set_title(f"{k} choices",fontsize=8.5,pad=9)
        ax.text(-.06,1.06,chr(65+col),transform=ax.transAxes,fontsize=10.5,fontweight="bold")
        ax.spines[["top","right"]].set_visible(False);ax.spines[["bottom","left"]].set_color("#9fb2bf")
        ax.tick_params(labelsize=8,length=3,width=.6);ax.grid(axis="y",color="#dce6eb",linewidth=.45);ax.set_axisbelow(True)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.54,.99),ncol=3,frameon=False,fontsize=8)
    fig.text(.105,.095,"Human choice fractions, including errors; no decision-time, response-time or confidence targets.",fontsize=7.2)
    fig.text(.105,.045,"The two fitted curves summarize different evaluation scopes; the full-data refit uses every requested image.",fontsize=7.2)
    return fig


def exports_and_html(data):
    summary=[];counts=[];neuron_files=[];control_lines=[];main_lines=[];count_lines=[];fixed_recipe_lines=[]
    for task,item in data.items():
        title="سه‌کلاسه" if task=="3class" else "چهارکلاسه"
        empirical=item["empirical"]
        full=empirical["full_data_metrics"];held=item["source"]["held_results"]["nested_selected"]
        prior=item["source"]["held_results"]["known_noise_prior"]
        for scope,score in (("full_image_best_tested_match",full),("nested_held_objects_people",held),("held_noise_prior",prior),
                            ("validated_penalty_full_refit",item["source"]["full_refit"]["chosen_full_data_metrics"])):
            summary.append(dict(task=task,scope=scope,**{key:value for key,value in score.items() if key!="cells"}))
        main_lines.append(f"<tr><td>{title}</td><td>{item['source']['images']}</td><td>{item['source']['choice_observations']}</td><td>{100*full['hard_choice_agreement_with_humans']:.1f}٪</td><td>{full['class_noise_mean_JSD_bits']:.4f}</td><td>{full['image_probability_Brier']:.4f}</td><td>{full['image_cross_entropy_nats']:.4f}</td><td>{100*held['hard_choice_agreement_with_humans']:.1f}٪</td><td>{held['image_cross_entropy_nats']:.4f}</td></tr>")
        fixed=empirical["fixed_fraction_held_metrics"]
        fixed_recipe_lines.append(f"<tr><td>{title}</td><td>{empirical['lambda_fraction']:g}</td><td>{100*fixed['hard_choice_agreement_with_humans']:.1f}٪</td><td>{fixed['image_cross_entropy_nats']:.4f}</td><td>{item['source']['full_refit']['chosen_lambda_fraction']:g}</td><td>{100*held['hard_choice_agreement_with_humans']:.1f}٪</td></tr>")
        for name,values in empirical["neuron_counts_by_noise"].items():
            count_record=dict(task=task,human_option=name,**{f"noise_{round(100*level)}":value for level,value in zip(LEVELS,values)},union=empirical["union_neuron_counts"][name])
            counts.append(count_record)
            count_lines.append(f"<tr><td>{title}</td><td>{FA[name]}</td>"+"".join(f"<td>{value}</td>" for value in values)+f"<td><strong>{count_record['union']}</strong></td></tr>")
        control=item["control"]
        best_old=control["all_full_candidate_metrics"][control["lowest_full_data_choice_loss_fraction"]]
        for label,score in (("ترکیب‌های قبلی + وزن‌دهی انسانی؛ همهٔ تصاویر",best_old),
                            ("بازانتخاب انسانی جدید؛ همهٔ تصاویر",full),
                            ("ترکیب‌های قبلی + وزن‌دهی انسانی؛ ارزیابی جدا",control["held_metrics"]),
                            ("بازانتخاب انسانی جدید؛ ارزیابی جدا",held),
                            ("فقط میانگین انتخاب به تفکیک نویز؛ ارزیابی جدا",prior)):
            control_lines.append(f"<tr><td>{title}</td><td>{label}</td><td>{score['image_cross_entropy_nats']:.4f}</td><td>{score['image_probability_Brier']:.4f}</td><td>{score['class_noise_mean_JSD_bits']:.4f}</td><td>{100*score['hard_choice_agreement_with_humans']:.1f}٪</td></tr>")
        for variant in ("", "full_match/"):
            with (OUT/task/variant/"selected_neurons.csv").open(encoding="utf-8-sig",newline="") as stream:
                import csv
                rows=list(csv.DictReader(stream))
            for row in rows:row["variant"]="full_image_best_tested_match" if variant else "validation_selected_full_refit"
            neuron_files.extend(rows)
        cells=[]
        for scope,score in (("all_image_refit",full),("nested_held",held),("held_prior",prior)):
            for row in score["cells"]:
                record=dict(task=task,scope=scope,**{key:value for key,value in row.items() if key not in ("human_choice","predicted_choice")})
                record.update({f"human_{name}":value for name,value in zip(item["source"]["classes"],row["human_choice"])})
                record.update({f"prediction_{name}":value for name,value in zip(item["source"]["classes"],row["predicted_choice"])})
                cells.append(record)
        csv_write(OUT/task/"choice_metrics_by_class_noise.csv",cells)
    csv_write(OUT/"choice_fit_summary.csv",summary);csv_write(OUT/"neuron_counts.csv",counts)
    csv_write(OUT/"all_selected_neurons.csv",neuron_files)
    html="""<!doctype html><html lang="fa" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>انتخاب نورون‌های conv3 بر اساس انتخاب انسان</title><style>
body{font-family:Arial,sans-serif;line-height:1.95;margin:0;background:#f3f6f8;color:#203b4d}main{max-width:1180px;margin:25px auto;background:white;padding:30px;border:1px solid #dce6eb;border-radius:12px}h1{font-size:24px;margin:0}h2{font-size:19px;margin:28px 0 12px}p{margin:10px 0}table{width:100%;border-collapse:collapse;font-size:13px;margin:12px 0 20px}th,td{padding:7px 6px;border-bottom:1px solid #dce6eb;text-align:center}th{background:#edf4f6}td:first-child{text-align:right}.note{background:#edf4f6;padding:12px 16px;border-right:4px solid #398897}.muted{font-size:13px;color:#597280}img{max-width:100%;height:auto}code{direction:ltr;unicode-bidi:embed}a{color:#196780}.downloads{display:flex;flex-wrap:wrap;gap:10px}.downloads a{padding:5px 12px;background:#edf4f6;border-radius:6px}@media(max-width:760px){main{margin:0;padding:16px}table{font-size:10px}td,th{padding:5px 2px}}</style><main>
<h1>ترکیب نورون‌های conv3 بر اساس انتخاب‌های انسانی</h1><p class="muted">۲۰ نوامبر ۲۰۲۶ | تمام ۵۴۰ تصویر سه‌کلاسه و ۷۲۰ تصویر چهارکلاسه | پنج سطح نویز | مدل بینایی K8 ثابت</p>
<div class="note">برای هر گزینهٔ انسانی و هر سطح نویز، مجموعهٔ نورون‌های دارای وزن مثبت ساخته شد. انتخاب نورون، تعیین وزن و تنظیم شدت تنک‌سازی فقط بر اساس انتخاب‌های انسان انجام شدند؛ DT، RT و اعتماد وارد ویژگی‌ها، تابع هزینه یا انتخاب تنظیمات نشدند.</div>
<h2>نتیجه روی همهٔ تصاویر و ارزیابی جداگانه</h2><p>«توافق» یعنی گزینهٔ دارای بیشترین امتیاز ورودی با پاسخ فرد یکسان باشد. JSD اختلاف توزیع گزینه‌های انتخاب‌شده به تفکیک کلاس/نویز، و Brier خطای احتمال انتخاب‌ها در سطح تصویر است؛ صفر برای هر دو تطبیق کامل است. معیار اصلی جست‌وجو آنتروپی متقاطع انتخاب‌ها بود؛ مقدار کمتر بهتر است.</p>
<table><thead><tr><th>تست</th><th>تصویر</th><th>انتخاب انسانی</th><th>توافق روی همهٔ تصاویر</th><th>JSD روی همهٔ تصاویر</th><th>Brier روی همهٔ تصاویر</th><th>آنتروپی متقاطع؛ همهٔ تصاویر</th><th>توافق در ارزیابی جدا</th><th>آنتروپی متقاطع؛ ارزیابی جدا</th></tr></thead><tbody>"""+"".join(main_lines)+"""</tbody></table>
<p>برای خروجی «بیشترین تطبیق روی همهٔ تصاویر»، بهترین نتیجه از سه شدت تنظیم از پیش تعیین‌شده انتخاب و وزن‌های آن روی تمام تصاویر و تمام انتخاب‌های معتبر برازش شد. این نتیجه توصیفی و وابسته به همان تصاویر است. نسخهٔ دیگری نیز با شدت تنظیم منتخب از اعتبارسنجی ذخیره شده است. ارزیابی جداگانه، انتخاب کامل نورون‌ها و وزن‌ها را از ابتدا در پنج تکهٔ اشیاء و پنج گروه افراد تکرار می‌کند و نتیجهٔ مستقلِ همان فهرست نهایی ثابت محسوب نمی‌شود.</p>
<table><thead><tr><th>تست</th><th>شدت تنظیمِ بیشترین تطبیق</th><th>توافقِ روش با همین شدت روی تصاویر کنارگذاشته</th><th>آنتروپی متقاطع با همین شدت</th><th>شدت تنظیمِ نسخهٔ منتخب از اعتبارسنجی</th><th>توافقِ انتخاب تو‌در‌تو در ارزیابی</th></tr></thead><tbody>"""+"".join(fixed_recipe_lines)+"""</tbody></table>
<h2>تعداد نورون‌ها در ترکیب با بیشترین تطبیق روی همهٔ تصاویر</h2><table><thead><tr><th>تست</th><th>گزینهٔ انسانی</th><th>۶۸٪</th><th>۷۴٪</th><th>۸۰٪</th><th>۸۶٪</th><th>۹۲٪</th><th>اجتماع یکتا</th></tr></thead><tbody>"""+"".join(count_lines)+"""</tbody></table>
<p>هر ۳۵ گروه دارای نورون‌های واقعی با وزن مثبت است. تعدادها و وزن‌ها از داده و تنظیم انتخاب‌شده به دست آمده‌اند.</p>
<h2>تعریف سلکتیویته و ساخت ترکیب</h2><p>برای هر نورون، احتمال فعالیت آن روی تصاویری که انسان هر گزینه را انتخاب کرده محاسبه شد. نورون نامزدِ گزینهٔ c باید به انتخاب c نسبت به تک‌تک گزینه‌های رقیب سلکتیویتهٔ مثبت داشته باشد. برچسب واقعی تصویر در تابع هزینهٔ انتخاب استفاده نشد. این تعریف، نورون‌های مرتبط با خطاهای انسان را هم حفظ می‌کند.</p>
<p>تمام ۹۰هزار نورون مکانی conv3 بررسی شدند. پاسخ هر نورون، وقوع اولین اسپایک در ۳۰ بازهٔ مدل است. الگوهای کاملاً یکسان روی دادهٔ آموزش ادغام شدند و یک شناسهٔ واقعی به‌طور قطعی نماینده شد. ترکیب‌ها وزن‌های نامنفی دارند؛ یک بایاس ثابت برای هر گزینه و نویز نیز آموخته شد. Softmax امتیازهای رقابتی را به احتمال انتخاب تبدیل می‌کند. بایاس‌ها با یک جابه‌جایی مشترک ذخیره شده‌اند تا ورودی‌های تحویلی نامنفی بمانند.</p>
<p>حل‌گر، خطای انتخاب را با جریمهٔ تنک‌سازی و جریمهٔ درجه‌دو کمینه کرد. هر پاسخ نهایی با شرط بهینگی KKT در برابر همهٔ نورون‌های نامزد بررسی شد. این گواه مربوط به مسئلهٔ محدبِ تعریف‌شده و تنظیم مشخص است؛ بهترین ترکیب از میان همهٔ تعریف‌ها و همهٔ تبدیل‌های ممکن ادعا نشده است.</p>
<h2>الگوی انتخاب‌ها</h2><img src="human_choice_confusions.svg" alt="ماتریس انتخاب انسان، برازش همه تصاویر، و ارزیابی جداگانه"><p class="muted">شکل برداری، اندازهٔ نهایی ۱۷۳٫۸ × ۱۱۱ میلی‌متر. هر خانه سهم یک گزینهٔ انتخاب‌شده برای یک کلاس واقعی است؛ پنج نویز به‌طور مساوی میانگین شده‌اند.</p>
<img src="human_choice_noise_curves.svg" alt="احتمال انتخاب درست بر حسب نویز"><p class="muted">شکل برداری، اندازهٔ نهایی ۱۷۳٫۸ × ۸۰ میلی‌متر. محور عمودی احتمال پاسخ درست را نشان می‌دهد، نه دقت تصمیم قطعی مبتنی بر بیشینه‌گیری.</p>
<h2>کنترل اثر وزن‌دهی در برابر تغییر نورون‌ها</h2><p>همان مدل وزن‌دار نامنفی روی مجموعه‌های دیداری قبلی هم برازش شد. در ارزیابی جدا، مجموعهٔ قبلی مخصوص هر تکه فقط از اشیاء آموزش انتخاب شده بود؛ شدت تنظیم با جست‌وجوی جدید یکسان نگه داشته شد. این کنترل نشان می‌دهد تغییر نورون‌ها در کنار آموختن وزن‌ها چه اثری دارد. بهترین تنظیم مستقل برای کنترل قدیمی جداگانه جست‌وجو نشده است؛ امتیاز توصیفی آن روی همهٔ تصاویر از بهترین سه تنظیم موجود گزارش شده است.</p>
<table><thead><tr><th>تست</th><th>روش</th><th>آنتروپی متقاطع</th><th>Brier</th><th>JSD</th><th>توافق با افراد</th></tr></thead><tbody>"""+"".join(control_lines)+"""</tbody></table>
<p>در مقایسهٔ جفت‌شده با همین خوانش روی نورون‌های قبلی، کاهش خطای انتخاب در چهارکلاسه پایدارتر است: بازهٔ ۹۵٪ کاهش آنتروپی متقاطع حدود ۰٫۰۷۰ تا ۰٫۱۴۷ نَت است. در سه‌کلاسه، بازهٔ حدود ۰٫۰۰۴− تا ۰٫۰۱۴ نَت صفر را شامل می‌شود؛ بنابراین برتری بازانتخاب نورون‌ها نسبت به وزن‌دهی انسانیِ نورون‌های قبلی، در این تست هنوز روشن نیست. این بازه‌ها مشروط به مدل‌های ذخیره‌شده و همین گروه افراد هستند.</p>
<h2>فایل‌های نورون‌ها و وزن‌ها</h2><div class="downloads"><a href="all_selected_neurons.csv">فهرست کامل نورون‌ها و وزن‌ها</a><a href="neuron_counts.csv">تعدادها به تفکیک نویز</a><a href="choice_fit_summary.csv">امتیازهای تطبیق</a><a href="3class/full_match/selected_neurons.csv">بیشترین تطبیق سه‌کلاسه</a><a href="4class/full_match/selected_neurons.csv">بیشترین تطبیق چهارکلاسه</a><a href="human_choice_neuron_pools.pdf">شکل‌های برداری PDF</a></div>
<p>در پوشهٔ <code>full_match</code> هر تست، فایل‌های <code>per_noise_pools.json</code>، <code>class_unions.json</code> و <code>choice_pool_weights.npz</code> ترکیب‌ها، اجتماع نورون‌ها و وزن‌های نسخهٔ بیشترین تطبیق روی همهٔ تصاویر را نگه می‌دارند. فایل‌های هم‌نام در پوشهٔ اصلی هر تست نسخهٔ انتخاب‌شده با اعتبارسنجی هستند. <code>model_index.json</code> مسیر دقیق دو نسخه را مشخص می‌کند.</p>
<p>CSV نورون‌ها شامل شناسه، کانال/سطر/ستون، وزن، سلکتیویته نسبت به انتخاب انسانی، شاخص دیداریِ جداگانه و تکرار انتخاب در برازش‌های ارزیابی است. شناسه از صفر برابر <code>channel × 225 + row × 15 + column</code> است؛ شناسه‌های از یک نیز موجودند.</p>
<p>تابع همراه <code>apply_choice_pools.py</code> فقط فعالیت conv3، هویت مدل بینایی و سطح نویز را دریافت می‌کند. برچسب تصویر و پاسخ انسانی در زمان استفاده ورودی آن نیستند. خروجی شامل رویدادهای وزن‌دار، ورودی نهایی نامنفی و احتمال انتخاب است. احتمال‌های میانی در بازه‌های زمانی برای DT/RT برازش نشده‌اند و واحد امتیازها، هرتز یا جریان فیزیکی نیست.</p>
<h2>دامنهٔ اعتبار</h2><p>از نسخهٔ رفتاری پاک‌سازی‌شدهٔ فعلی DT3+C1 استفاده شد؛ حذف جدیدی انجام نشد و مقدارهای DT/RT/اعتماد به ویژگی‌ها، تابع هزینه یا انتخاب تنظیمات وارد نشدند. مدل SNN و آستانه‌های آن ثابت ماندند. این کار آموختن اتصال و خوانش انتخاب است و شبیه‌سازی Wang انجام نشده است.</p>
<p>در هر ارزیابی بیرونی، سه تفکیک اضافیِ اشیاء و افراد شدت تنظیم را فقط از آموزش انتخاب کردند. تمام تصاویر و تمام پاسخ‌های معتبر یک بار در جایگاه ارزیابی کنارگذاشته‌شده قرار گرفتند. بازهٔ عدم‌قطعیتِ اختلاف امتیاز با میانگین نویز، از هزار بازنمونهٔ اشیاء و مشروط به مدل‌های ذخیره‌شده به دست آمده است.</p>
<p class="muted">SNN ثابت قبلاً نماهای دیگری از همین اشیاء را دیده است؛ کنارگذاشتن اشیاء به انتخاب نورون و برازش انسانی مربوط است. تطبیق آزمایش با تصاویر در سطح شناسه/کلاس/نویز برقرار است؛ یکسان‌بودن دقیق پیکسل‌های ماسک تصادفی ارائهٔ انسانی مستقلاً ثابت نشده است. دادهٔ فردی و شناسهٔ شرکت‌کننده وارد بستهٔ خروجی نشده و همهٔ نتایج قبلی محفوظ مانده‌اند.</p></main></html>"""
    (OUT/"report_fa.html").write_text(html,encoding="utf-8")


def main():
    OUT.mkdir(exist_ok=True)
    data=load();replay_and_review(data);matched_comparison(data);font_records=fonts()
    figures=[("human_choice_confusions",confusion_figure(data),[173.8,111]),
             ("human_choice_noise_curves",curves_figure(data),[173.8,80])]
    with PdfPages(OUT/"human_choice_neuron_pools.pdf") as pdf:
        for name,fig,size in figures:
            pdf.savefig(fig,facecolor="white");fig.savefig(OUT/(name+".svg"),facecolor="white")
            fig.savefig(OUT/(name+".png"),dpi=500,facecolor="white");plt.close(fig)
    write(OUT/"figure_specification.json",dict(figures=[dict(name=name,width_mm=size[0],height_mm=size[1],pdf_page=i+1) for i,(name,_,size) in enumerate(figures)],
        family="Arial",fonts=font_records,axis_titles_pt=9,tick_labels_pt=8,panel_letters_pt=10.5,main_curves_pt=1,
        minimum_text_pt=7.2,raster_dpi=500,editable_masters=[name+".svg" for name,_,_ in figures],source_sha256=digest(__file__)))
    exports_and_html(data)
    shutil.copy2(HERE/"apply_choice_pools.py",OUT/"apply_choice_pools.py")
    provenance=OUT/"provenance";provenance.mkdir(exist_ok=True)
    for name in ("run_choice_search.py","choice_optimizer.py","compare_previous_pools.py","export_full_match.py","build_report.py"):
        shutil.copy2(HERE/name,provenance/name)
    print("Human-choice neuron-pool report and vector figures built.",flush=True)


if __name__=="__main__":main()
