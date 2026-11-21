"""Arial vector psychometrics for the isolated unit-neuron causal experiment."""
from pathlib import Path
import csv
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np
from run_unit_selection import HERE,ROOT,OUT,read,write,pin

HUMAN='#243b4a';UNIT='#167d72';WEIGHTED='#2d789e';DROP='#99acb9'
LEVELS=np.array([68,74,80,86,92])
def rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def setup():
    fonts=[]
    for name in ('arial.ttf','arialbd.ttf','ariali.ttf','arialbi.ttf'):
        path=Path('C:/Windows/Fonts')/name;font_manager.fontManager.addfont(str(path));fonts.append(pin(path))
    plt.rcParams.update({'font.family':'Arial','font.size':8,'axes.labelsize':9,'axes.titlesize':8.5,'xtick.labelsize':8,'ytick.labelsize':8,
        'axes.linewidth':.6,'lines.linewidth':1,'text.color':HUMAN,'axes.labelcolor':HUMAN,'xtick.color':'#405b6b','ytick.color':'#405b6b',
        'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white','axes.unicode_minus':False})
    return fonts


def figure(task,report):
    t=report['tasks'][task];k=int(task[0]);height=100 if k==3 else 140
    fig,axes=plt.subplots(1,3,figsize=(173.8/25.4,height/25.4)) if k==3 else plt.subplots(2,2,figsize=(173.8/25.4,height/25.4))
    fig.subplots_adjust(left=.115,right=.978,bottom=.29 if k==3 else .19,top=.76 if k==3 else .83,wspace=.30,hspace=.63)
    handles=[Line2D([],[],color=HUMAN,marker='o',markersize=3,label='Pooled human, 95% resampling range'),
        Line2D([],[],color=UNIT,marker='D',markerfacecolor='white',markersize=4,label='Reselected unit-neuron causal input'),
        Line2D([],[],color=WEIGHTED,linestyle='--',label='Previous weighted causal fit'),
        Line2D([],[],color=DROP,linestyle=':',label='Same old neurons, weights dropped')]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.54,.985),ncol=2,frameon=False,fontsize=7.1,columnspacing=1.2,handlelength=2,labelspacing=.6)
    table=rows(OUT/task/'class_noise_comparison.csv');classmetrics=rows(OUT/task/'class_comparison.csv')
    for c,(name,ax) in enumerate(zip(t['classes'],axes.ravel())):
        selected=[next(r for r in table if r['task']==task and r['class_name']==name and int(r['noise_percent'])==level) for level in LEVELS]
        human=np.array([float(r['human_percent']) for r in selected]);low=np.array([float(r['human_range_low_percent']) for r in selected]);high=np.array([float(r['human_range_high_percent']) for r in selected])
        ax.spines[['top','right']].set_visible(False);ax.spines[['bottom','left']].set_color('#9eb1bd')
        ax.grid(axis='y',color='#e1e9ee',linewidth=.45);ax.set_axisbelow(True);ax.tick_params(width=.6,length=3)
        ax.text(-.17,1.08,chr(65+c),transform=ax.transAxes,fontsize=10.5,fontweight='bold')
        ax.fill_between(LEVELS,low,high,color=HUMAN,alpha=.10,linewidth=0)
        ax.plot(LEVELS,[float(r['unit_drop_no_reselection_percent']) for r in selected],color=DROP,linestyle=':',linewidth=1)
        ax.plot(LEVELS,[float(r['weighted_causal_reference_percent']) for r in selected],color=WEIGHTED,linestyle='--',linewidth=1)
        ax.plot(LEVELS,[float(r['unit_reselected_percent']) for r in selected],color=UNIT,marker='D',markerfacecolor='white',markersize=4,markeredgewidth=.8,zorder=4)
        ax.plot(LEVELS,human,color=HUMAN,marker='o',markersize=2.3,linewidth=.8,zorder=5)
        ax.set_xticks(LEVELS);ax.set_xlim(66,94);ax.set_ylim(0,103);ax.set_yticks([0,25,50,75,100]);ax.set_xlabel('Noise (%)')
        if c%(3 if k==3 else 2)==0:ax.set_ylabel('Correct / target share (%)')
        ax.set_title(name.capitalize(),pad=9)
        result=next(r for r in classmetrics if r['task']==task and r['class_name']==name)
        ax.text(.035,.075 if k==3 else .30,f"n={t['selected_counts'][c]}; MAE={float(result['unit_reselected_MAE_pp']):.4f} pp",transform=ax.transAxes,fontsize=7.1)
    fig.text(.115,.135 if k==3 else .10,f'{k} classes; all {t["images"]} images; 36 images per class x noise cell. No Wang run.',fontsize=7.1)
    fig.text(.115,.077 if k==3 else .063,'Unit coefficient=1; zero bias; temperature=1; sum of first events without pool-size normalization.',fontsize=7.1)
    fig.text(.115,.025,'Human and fitted curves can overlap. Objective: only pooled class x noise error of integrated causal input shares.',fontsize=7.1)
    return fig,height


def html_report(report):
    summary=[];classes=[];cells=[]
    for task,t in report['tasks'].items():
        m=t['metrics'];summary.append(f"<tr><td>{int(task[0])}کلاسه</td><td>{m['weighted_causal_reference']['MAE_pp']:.5g}</td><td>{m['unit_drop_no_reselection']['MAE_pp']:.5f}</td><td>{m['unit_reselected']['MAE_pp']:.5f}</td><td>{m['unit_reselected_Poisson_mean']['MAE_pp']:.5f}</td></tr>")
    for r in rows(OUT/'class_comparison.csv'):
        classes.append(f"<tr><td>{r['task']}</td><td>{r['class_name']}</td><td>{r['neurons']}</td><td>۱</td><td>{float(r['unit_drop_MAE_pp']):.4f}</td><td>{float(r['unit_reselected_MAE_pp']):.5f}</td><td>{float(r['Poisson_MAE_pp']):.5f}</td></tr>")
    for r in rows(OUT/'class_noise_comparison.csv'):
        cells.append(f"<tr><td>{r['task']}</td><td>{r['class_name']}</td><td>{r['noise_percent']}</td><td>{float(r['human_percent']):.4f}</td><td>{float(r['unit_reselected_percent']):.4f}</td><td>{float(r['unit_reselected_signed_error_pp']):+.5f}</td><td>{float(r['unit_reselected_Poisson_mean_signed_error_pp']):+.5f}</td></tr>")
    text='''<!doctype html><html lang="fa" dir="rtl"><meta charset="utf-8"><title>نورون‌های واحد و جریان علّی</title>
<style>body{font:15px Arial,sans-serif;color:#243b4a;max-width:1080px;margin:36px auto;padding:0 25px;line-height:1.9;background:white}h1{font-size:23px}h2{font-size:19px}table{width:100%;border-collapse:collapse;font-size:14px;margin:18px 0}th,td{padding:7px;border-bottom:1px solid #dce5eb;text-align:center}th{background:#edf4f6}img{display:block;width:100%;max-width:920px;margin:28px auto}a{color:#167d72}.note{background:#edf5f3;padding:15px;border-radius:7px}code{direction:ltr;display:inline-block}</style>
<h1>بازانتخاب بدون وزنِ نورون‌ها برای سایکومتریک کلاس×نویز</h1>
<p class="note">همهٔ ۵۴۰ و ۷۲۰ تصویر استفاده شدند. ضریب تمام نورون‌های منتخب دقیقاً ۱ است؛ هیچ وزن پیوسته، بایاس، دمای Softmax یا نرمال‌سازی بر تعداد نورون‌های گروه آموزش ندیده است. فقط عضویت نورون‌ها تغییر کرده و معیار فقط خطای ۳۵ نقطهٔ کلاس×نویز است. اجرای ونگ، فایل‌ها و اشاره‌گرهای گفت‌وگوی اصلی دست‌نخورده‌اند.</p>
<p>نقطهٔ انسانی، مجموع پاسخ صحیح تقسیم بر تمام پاسخ‌های معتبر همان کلاس×نویز است. نقطهٔ مدل، میانگین سهم تجمعیِ جریان علّیِ گزینهٔ صحیح روی ۳۶ تصویر همان سلول است. تابع هدف، میانگین مربع خطا با وزن برابر برای ۱۵ یا ۲۰ سلول است.</p>
<table><tr><th>تکلیف</th><th>MAE وزن‌دار مرجع</th><th>حذف وزن بدون بازانتخاب</th><th>بازانتخاب با ضریب۱</th><th>بعد از پواسون</th></tr>'''+''.join(summary)+'''</table>
<p>تمام خطاها درصدنقطه‌اند. ستون پواسون میانگین ۴۰۹۶ نمونه‌گیری مستقل از منبع ورودی برای هر تصویر است، نه انتخاب‌های مدار ونگ.</p>
<img src="unit_psychometric_3class.png" alt="Unit neuron three-class psychometrics"><img src="unit_psychometric_4class.png" alt="Unit neuron four-class psychometrics">
<h2>ترکیب‌های منتخب</h2><table><tr><th>تکلیف</th><th>کلاس</th><th>تعداد نورون</th><th>ضریب هر نورون</th><th>MAE حذف وزن</th><th>MAE بازانتخاب</th><th>MAE پواسون</th></tr>'''+''.join(classes)+'''</table>
<p>از کل ۹۰۰۰۰ نورون فضایی Conv3، نامزدهای دارای سلکتیویتی مثبت در دست‌کم یک پیشوند زمانی و عضویت‌های قبلیِ همان گزینه بررسی شدند. نورون‌های هر گروه تکراری نیستند؛ یک نورون فیزیکی می‌تواند طبق همان قواعد قبلی به بیش از یک گزینه اتصال داشته باشد. گروه‌ها در همهٔ نویزها مشترک‌اند و برچسب نویز در تولید ورودی وارد نمی‌شود.</p>
<p>شش شروع ثابت اجرا شدند. اثر افزودن یا حذف یک نورون برای تمام نامزدهای مجاز دقیق بررسی شد. جابه‌جایی‌ها برای همهٔ حذف‌های منتخب و فهرست کوتاهِ افزوده‌های امیدوارکننده دقیق محاسبه شدند. بهترین خطای مربعی انتخاب شد؛ خطای تصویر، همبستگی تصویر، DT و RT معیار انتخاب نیستند. نتیجه بهترین ترکیبِ یافت‌شده در این جست‌وجوی گسسته است و اثبات بهینهٔ سراسری نیست.</p>
<p>در چهارکلاسه، پس از مشاهدهٔ کندشدن جست‌وجوی اولیه، تعویض‌های دقیق هنگام کوچک‌شدن بهبودِ افزودن/حذف زودتر بررسی شدند. تابع هدف، نامزدها و ضریب۱ ثابت ماندند؛ پروتکل اصلاح‌شده و نسخهٔ اول جداگانه حفظ شده‌اند.</p>
<h2>جریان علّی و واحد نرخ</h2><p>در هر گام، شمارش رویداد اولیهٔ نورون‌های منتخب بدون وزن جمع می‌شود. Softmax با دمای دقیقاً۱ روی مجموع شواهدِ مشاهده‌شده تا همان گام اعمال می‌شود؛ احتمال هر گزینه در شمارش کلِ همان گام ضرب می‌شود. هیچ مجموع آیندهٔ تصویر در تولید جریان استفاده نمی‌شود. ۳۰ گام حفظ شده‌اند؛ بازهٔ مشاهده۵۰..۵۵۰ms و انتشار۶۶٫۷..۵۶۶٫۷ms است.</p>
<p>یک ضریب مشترک ثابت برای هر تکلیف، <b>پس از Softmax</b>، فقط واحد خروجی را به Hz تبدیل و میانگین دوز قبلی را حفظ می‌کند. این ضریب با خطای انتخاب آموزش ندیده، بین نورون‌ها فرق ندارد و سهم گزینه‌ها را تغییر نمی‌دهد. برای استفادهٔ آتی در ونگ، گیت ورودی باید تا۵۶۶٫۷ms باز باشد.</p>
<h2>تمام نقاط</h2><table><tr><th>تکلیف</th><th>کلاس</th><th>نویز٪</th><th>انسان٪</th><th>ورودی٪</th><th>خطای ورودی</th><th>خطای پواسون</th></tr>'''+''.join(cells)+'''</table>
<p>این اعداد، برازشِ سهم ورودی روی همین تصاویر و همین گروه انسانی‌اند؛ خروجی انتخاب یا زمان تصمیم ونگ نیستند. در این شاخه ونگ اجرا نشده و نتیجهٔ گفت‌وگوی اصلی تغییر نکرده است.</p>
<p><a href="report.json">گزارش عددی</a> · <a href="comparison.csv">مقایسهٔ کلی</a> · <a href="class_noise_comparison.csv">کلاس×نویز</a> · <a href="3class/selected_neurons.csv">نورون‌های سه‌کلاسه</a> · <a href="4class/selected_neurons.csv">نورون‌های چهارکلاسه</a> · <a href="candidate_packet/unit_causal_generator.py">تولیدکنندهٔ نرخ</a> · <a href="numerical_QA.json">کنترل مستقل</a></p>
<p>عرض نهایی شکل‌ها۱۷۳٫۸mm؛ ارتفاع۱۰۰/۱۴۰mm؛ Arial؛ PDFواقعاً برداری با فونت تعبیه‌شده، SVGمتن ویرایش‌پذیر، PNGبا۵۰۰dpi.</p></html>'''
    (OUT/'report_fa.html').write_text(text,encoding='utf-8')


def main():
    report=read(OUT/'report.json');fonts=setup();pdfdir=ROOT/'output/pdf'/HERE.name;pdfdir.mkdir(parents=True,exist_ok=True)
    pdf=pdfdir/'causal_unit_neuron_psychometrics.pdf';figures=[]
    with PdfPages(pdf,metadata=dict(Title='Unit-neuron causal class x noise psychometrics',Author='Project local analysis')) as book:
        for task in ('3class','4class'):
            fig,height=figure(task,report);name='unit_psychometric_'+task
            fig.savefig(OUT/(name+'.svg'));fig.savefig(OUT/(name+'.png'),dpi=500);book.savefig(fig);plt.close(fig)
            figures.append(dict(name=name,width_mm=173.8,height_mm=height))
    html_report(report)
    write(OUT/'figure_manifest.json',dict(pdf=pin(pdf),figure_code=pin(__file__),figures=figures,font_sources=fonts,
        axis_title_pt=9,tick_pt=8,panel_letter_pt=10.5,minimum_text_pt=7.1,principal_line_pt=1,png_dpi=500,
        vector_PDF=True,editable_SVG_text=True,visual_inspection='pending'))
    print(json.dumps(dict(status='figures_built',pdf=str(pdf),pages=2)))


if __name__=='__main__':main()
