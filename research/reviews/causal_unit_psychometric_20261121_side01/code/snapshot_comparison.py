"""Produce a separate reviewable interim comparison without changing the fit."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import matplotlib
matplotlib.use('Agg')
from pathlib import Path
import csv
import shutil
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
from run_unit_selection import HERE,ROOT,OUT,SOURCE,read,write,pin,archive,csv_write,data,metric
from unit_optimizer import unit_events,make_state
import unit_causal_generator as gen
import build_unit_figures as figs


def main():
    snapshot=OUT/'interim_comparison_01'
    assert not snapshot.exists(),'Keep delivered snapshots unchanged.'
    snapshot.mkdir()
    tasks={};allrows=[];summaries=[]
    for task in ('3class','4class'):
        first,meta,ref,human,cache,old,eligible,cells,weighted=data(task)
        if task=='3class':
            chosen=read(OUT/task/'report.json')['selected_start']
            checkpoint=OUT/task/f'start_{chosen}.json';status='Completed six-start search.'
        else:
            checkpoints=sorted((OUT/task).glob('interleaved_start_*.json'))
            assert checkpoints
            checkpoint=min(checkpoints,key=lambda p:read(p)['MSE'])
            chosen=read(checkpoint)['start_id'];status=f'Interim: best of {len(checkpoints)} completed starts; others may still be running.'
        selection=read(checkpoint);pools=[set(ids) for ids in selection['supports']]
        events=unit_events(first,pools);state=make_state(events,cells)
        drop=make_state(unit_events(first,[set(ids) for ids in old]),cells)
        modes=dict(weighted_causal_reference=weighted['reselected_causal'],unit_drop_no_reselection=drop['q'],unit_reselected=state['q'])
        scores={name:metric(value,cells) for name,value in modes.items()}
        for score in scores.values():score['Pearson_r_class_noise']=float(np.corrcoef(score['means'],cells['target'])[0,1])
        for name,score in scores.items():summaries.append(dict(task=task,mode=name,**{key:score[key] for key in ('MAE_pp','RMSE_pp','max_error_pp','Pearson_r_class_noise')}))
        folder=snapshot/task;folder.mkdir();rows=[];classes=[];neurons=[]
        for c,name in enumerate(ref['classes']):
            for li,level in enumerate((68,74,80,86,92)):
                j=c*5+li;low,high=np.quantile(human['human_cell_bootstrap_percent'][:,j],[.025,.975])
                row=dict(task=task,class_name=str(name),noise_percent=level,human_percent=float(cells['target'][j]*100),
                    human_range_low_percent=float(low),human_range_high_percent=float(high))
                for mode,score in scores.items():row[mode+'_percent']=float(score['means'][j]*100);row[mode+'_signed_error_pp']=float(score['signed_errors_pp'][j])
                rows.append(row)
            classes.append(dict(task=task,class_name=str(name),neurons=len(pools[c]),
                unit_reselected_MAE_pp=float(np.abs(scores['unit_reselected']['signed_errors_pp'][c*5:c*5+5]).mean())))
            for neuron in sorted(pools[c]):neurons.append(dict(option=str(name),neuron_id_0=neuron,channel_0=neuron//225,row_0=neuron%225//15,column_0=neuron%15,coefficient=1))
        csv_write(folder/'class_noise_comparison.csv',rows);csv_write(folder/'class_comparison.csv',classes);csv_write(folder/'selected_neurons.csv',neurons);allrows.extend(rows)
        reference=archive(SOURCE/'source_reference'/task/'previous_comparison_arrays.npz')
        gain=float(reference['previous_dose'].sum(axis=1).mean())/state['total'].mean()
        rates=gen.rates_from_events(events,output_unit_gain=gain)
        np.savez_compressed(folder/'current_arrays.npz',unit_events=events,prefix_probability=state['p'],rates_hz=rates,
            source_id=ref['source_id'],classes=ref['classes'],labels=ref['labels'],noise=ref['noise'],target_share=state['q'],human_pooled_target_fraction=cells['target'],task_output_unit_gain=np.array(gain))
        tasks[task]=dict(images=len(first),classes=ref['classes'].tolist(),selected_counts=selection['counts'],
            selected_start=chosen,status=status,metrics=scores,checkpoint=pin(checkpoint),all_coefficients_one=True,
            temperature=1,bias=0,output_unit_gain=gain,output_gain_fitted_to_choices=False)
    report=dict(status='interim_comparison',tasks=tasks,comparison='Expected integrated causal source-input shares versus pooled human class x noise psychometrics; no Wang decisions.',
        weighting='All selected contributions exactly1; temperature1,bias0. Physical gain is common after Softmax.',code=pin(__file__))
    write(snapshot/'report.json',report);csv_write(snapshot/'comparison.csv',summaries);csv_write(snapshot/'class_noise_comparison.csv',allrows)
    fonts=figs.setup();figs.OUT=snapshot
    pdfdir=ROOT/'output/pdf'/HERE.name;pdfdir.mkdir(parents=True,exist_ok=True)
    pdf=pdfdir/'interim_unit_vs_weighted_01.pdf';figures=[]
    with PdfPages(pdf) as book:
        for task in ('3class','4class'):
            fig,height=figs.figure(task,report);name='unit_psychometric_'+task
            fig.savefig(snapshot/(name+'.svg'));fig.savefig(snapshot/(name+'.png'),dpi=500);book.savefig(fig);plt.close(fig)
            figures.append(dict(name=name,width_mm=173.8,height_mm=height))
    shutil.copy2(pdf,snapshot/'interim_unit_vs_weighted.pdf')
    write(snapshot/'figure_manifest.json',dict(pdf=pin(pdf),figures=figures,font_sources=fonts,figure_code=pin(HERE/'build_unit_figures.py'),
        vector_PDF=True,editable_SVG_text=True,png_dpi=500,minimum_text_pt=7.1,visual_inspection='pending'))
    rows=''.join(f'<tr><td>{task}</td><td>{t["metrics"]["weighted_causal_reference"]["MAE_pp"]:.5g}</td><td>{t["metrics"]["unit_drop_no_reselection"]["MAE_pp"]:.5f}</td><td>{t["metrics"]["unit_reselected"]["MAE_pp"]:.5f}</td><td>{t["metrics"]["unit_reselected"]["max_error_pp"]:.4f}</td></tr>' for task,t in tasks.items())
    (snapshot/'report_fa.html').write_text('''<!doctype html><html lang="fa" dir="rtl"><meta charset="utf-8"><title>مقایسهٔ فعلی بدون وزن و وزن‌دار</title><style>body{font:16px Arial;line-height:1.9;max-width:1000px;margin:30px auto;color:#243b4a}img{width:100%}td,th{padding:9px;border-bottom:1px solid #ccc;text-align:center}table{width:100%;border-collapse:collapse}a{color:#167d72}</style><h1>مقایسهٔ فعلی بدون وزن و وزن‌دار</h1><p>سه‌کلاسه نهایی است؛ چهارکلاسه بهترین ترکیبِ دارای پروندهٔ ذخیره‌شده در زمان این گزارش است و جست‌وجوی آن هنوز کامل نشده است. همهٔ۵۴۰ و۷۲۰ تصویر استفاده شدند. ضریب همهٔ نورون‌ها۱، بایاس۰ و دمایSoftmax۱ است؛ فقط عضویت نورون‌ها تغییر می‌کند.</p><table><tr><th>تکلیف</th><th>MAE وزن‌دار</th><th>حذف وزن بدون بازانتخاب</th><th>MAE بازانتخاب بدون وزن</th><th>بزرگ‌ترین خطای بدون وزن</th></tr>'''+rows+'''</table><p>خطاها درصدنقطه‌اند و به سهم جریان موردانتظار در گزینهٔ صحیح مربوط‌اند. سیاه: انسان؛ سبز: بازانتخاب بدون وزن؛ آبی: وزن‌دار مرجع؛ خاکستری نقطه‌چین: فقط حذف وزن‌های قبلی. ناحیهٔ خاکستری عدم‌قطعیت انسانی است.</p><img src="unit_psychometric_3class.png"><img src="unit_psychometric_4class.png"><p>برازش روی همین تصاویر و هدف۳۵نقطهٔ کلاس×نویز است؛ DT/RT در هدف نیستند.۳۰گام علّی حفظ شدند. ضریب مشترک پس ازSoftmax فقط تبدیل واحد نرخ است و با خطای انتخاب فیت نشده است. نتیجهٔ ورودی با تصمیم مدار ونگ یکسان فرض نشده است.</p><p><a href="interim_unit_vs_weighted.pdf">PDF برداری</a> · <a href="comparison.csv">اعداد مقایسه</a> · <a href="class_noise_comparison.csv">همهٔ نقاط</a> · <a href="3class/selected_neurons.csv">نورون‌های۳کلاسه</a> · <a href="4class/selected_neurons.csv">نورون‌های۴کلاسه</a></p><p>عرض نهایی۱۷۳٫۸mm؛ ارتفاع۱۰۰/۱۴۰mm؛ Arial تعبیه‌شده، SVGویرایش‌پذیر وPNG۵۰۰dpi.</p></html>''',encoding='utf-8')
    print(dict(status='interim_comparison_ready',path=str(snapshot),tasks={task:dict(MAE_pp=t['metrics']['unit_reselected']['MAE_pp'],max_error_pp=t['metrics']['unit_reselected']['max_error_pp'],counts=t['selected_counts']) for task,t in tasks.items()}))


if __name__=='__main__':main()
