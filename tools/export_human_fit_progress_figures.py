"""Export informative snapshots of existing verified full-coverage human fits.

No fitting, resampling, neural simulation, data trimming or model selection.
Recent R1 comparisons are paired within task; historical R10 is labeled apart.
"""
from pathlib import Path
import argparse,json,hashlib,shutil,zipfile,html
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parent/'work/pooled_human_fit_20261101'
TASKS=('3class','4class')
METRICS=('choice_jsd','accuracy_mae','DT_mean_mae_s','RT_mean_mae_s','C_mean_mae')
ENDPOINTS=('accuracy','DT','RT','C')
LABELS=('Choice accuracy','Mean decisionTimes','Mean reactionTimes','Mean confidence')
COLORS=dict(human='#182c3a',reference='#587291',pipeline='#068c83',noimage='#9a8aab')
ARM_LABELS=dict(reference='Matched reference / R1',pipeline='Human-trained head / R1',noimage='Noise-only control')


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def bound(s):
    if sha(s['path'])!=s['sha256']:raise ValueError('Verified plot source changed')
    return read(s['path'])
def save_json(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def series(arm,side,endpoint):
    rows=arm['oof']['curves'];noises=sorted({r['noise_level'] for r in rows});values=[]
    for noise in noises:
        selected=[r for r in rows if r['noise_level']==noise]
        ys=[r[side+'_accuracy'] if endpoint=='accuracy' else r[side][endpoint] for r in selected]
        ws=[r['validation_rows'] if side=='human' or endpoint=='accuracy' else r['model_mean_coverage'][endpoint] for r in selected]
        if any(y is None or not np.isfinite(y) for y in ys):raise ValueError('Never invent a missing plotted outcome')
        values.append(float(np.average(ys,weights=ws)))
    return np.array(noises)*100,np.array(values)*(100 if endpoint=='accuracy' else 1)


def arms(report,group='source'):
    q=report['results'][group]
    return dict(reference=q['reference']['parametric'],pipeline=q['pipeline']['parametric'],noimage=q['noimage'])


def export(output,archive):
    output,archive=Path(output).resolve(),Path(archive).resolve()
    if output.exists() or archive.exists():raise FileExistsError('Preserve earlier plot snapshots')
    reports={};inputs={};notes={}
    for task,seal in [('3class',ROOT/'research/HUMAN_BRIDGE_NATIVE_HUMAN_REVIEW_20261102.json'),('4class',ROOT/'research/NATIVE_LINK_HUMAN_REVIEW_20261102.json')]:
        review=read(seal);report=bound(review['comparison'])
        if report['status']!='complete' or report['subjects']!=20 or report['human_observations']!=int(task[0])*3600:raise ValueError('Original full coverage required')
        inputs[task]=dict(review=dict(path=str(seal),sha256=sha(seal)),comparison=review['comparison']);reports[task]=report
        for group in ('source','subject'):
            for arm in arms(report,group).values():
                if not arm['all_required_folds_valid'] or not arm['all_observed_groups_predicted']:raise ValueError('Invalid/incomplete fits cannot be plotted as valid')
                if sum(r['validation_rows'] for r in arm['folds'])!=report['human_observations']:raise ValueError('Different observation coverage')
        notes[task]=dict(metrics={n:a['metrics']['weighted'] for n,a in arms(report).items()},
            separate_acceptance=arms(report)['pipeline']['separate_acceptance'],classes=report['classes'])
    scope=read(ROOT/'research/NATIVE_LINK_SCOPE_CLARIFICATION_20261102.json')
    if scope['prior_comparison']!=inputs['4class']['comparison']:raise ValueError('K4 readout scope note belongs to another fit')
    inputs['K4_scope_note']=dict(path=str(ROOT/'research/NATIVE_LINK_SCOPE_CLARIFICATION_20261102.json'),sha256=sha(ROOT/'research/NATIVE_LINK_SCOPE_CLARIFICATION_20261102.json'))
    output.mkdir(parents=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
        'axes.titleweight':'bold','svg.fonttype':'none','savefig.facecolor':'white'})
    figures=[]
    def save(fig,name,title,caption):
        for ext in ('png','svg'):fig.savefig(output/(name+'.'+ext),dpi=180,facecolor='white')
        plt.close(fig);figures.append(dict(name=name,title=title,caption=caption))
    def decorate(ax,ep):
        ax.grid(alpha=.16);ax.set_xlabel('Gray-pixel noise (%)')
        ax.set_ylabel('Correct choices (%)' if ep=='accuracy' else 'Reported time (s)' if ep in ('DT','RT') else 'Confidence (0–100)')
    limits={}
    for ep in ENDPOINTS:
        values=[float(v) for r in reports.values() for a in arms(r).values() for side in ('human','model') for v in series(a,side,ep)[1]]
        step=.05 if ep=='DT' else .1 if ep=='RT' else 5
        lo,hi=min(values),max(values);padding=max(step*.4,(hi-lo)*.14)
        limits[ep]=(0,100) if ep in ('accuracy','C') else (max(0,np.floor((lo-padding)/step)*step),np.ceil((hi+padding)/step)*step)
    fig,axs=plt.subplots(2,4,figsize=(16.8,8.2));fig.subplots_adjust(left=.065,right=.985,bottom=.19,top=.82,hspace=.48,wspace=.32)
    for row,task in enumerate(TASKS):
        aa=arms(reports[task])
        for col,ep in enumerate(ENDPOINTS):
            ax=axs[row,col];x,y=series(aa['reference'],'human',ep);ax.plot(x,y,'o-',color=COLORS['human'],lw=2.2,ms=5)
            for arm,style in [('reference','^--'),('pipeline','s-'),('noimage',':')]:
                ax.plot(*series(aa[arm],'model',ep),style,color=COLORS[arm],lw=1.8 if arm=='pipeline' else 1.4,ms=4.5)
            ax.set(title=LABELS[col] if row==0 else '',xticks=x,ylim=limits[ep]);decorate(ax,ep)
            if ep=='accuracy':ax.axhline(100/int(task[0]),ls=':',color='#b0b6bb',lw=.8)
        axs[row,0].text(-.25,.5,f'{task[0]} CHOICES',transform=axs[row,0].transAxes,rotation=90,ha='center',va='center',weight='bold',fontsize=12)
    handles=[Line2D([],[],color=COLORS['human'],marker='o',label='Human, 20 participants')]+[Line2D([],[],color=COLORS[n],marker='s' if n=='pipeline' else '^' if n=='reference' else None,ls='-' if n=='pipeline' else '--' if n=='reference' else ':',label=ARM_LABELS[n]) for n in ('reference','pipeline','noimage')]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.52,.915),ncol=4,frameon=False,fontsize=9.5)
    fig.suptitle('Current human–model fits | paired full-Wang R1 comparisons',fontsize=17,y=.975)
    fig.text(.5,.935,'All 10,800 / 14,400 original observations · five source-held-out folds · parametric confidence primary',ha='center',fontsize=10.5)
    footer=['Times and confidence are TRAIN-calibrated empirical report predictions; neural latency is not human DT or RT.',
        'Noise-only control knows noise level, not image or true class. Close pooled means alone do not establish a useful neural fit.',
        'Each new-head result is a fold-specific pipeline with one native trajectory/image; no R1 uncertainty band is implied.',
        'Time axes are focused; no values clipped. Same-cohort adaptive internal validation. Neither task meets joint acceptance.']
    for i,line in enumerate(footer):fig.text(.065,.12-i*.024,line,fontsize=9,color='#4d5c66')
    save(fig,'01_recent_fit_curves','منحنی‌های فیت فعلی','دقت، DT، RT و اطمینان؛ مرجع و اتصال انسانی با تکرار عصبی یکسان و کنترلِ فقط‌نویز. نقاط، میانگین‌اند و نوار عدم‌قطعیت R1 نمایش داده نشده است.')
    # Full response matrices retain omissions in the denominators.
    fig,axs=plt.subplots(2,3,figsize=(14.7,9.1));fig.subplots_adjust(left=.075,right=.91,bottom=.16,top=.88,wspace=.27,hspace=.56)
    for row,task in enumerate(TASKS):
        k=int(task[0]);aa=arms(reports[task]);names=reports[task]['classes']+['Tie','No choice']
        for col,(label,arm,side) in enumerate([('Human','reference','human'),('Matched reference R1','reference','model'),('Human-trained head R1','pipeline','model')]):
            ax=axs[row,col];m=np.array(aa[arm]['oof'][side+'_confusion'])*100
            if not np.allclose(m.sum(1),100,atol=1e-8):raise ValueError('A confusion row lost omissions')
            im=ax.imshow(m,vmin=0,vmax=100,cmap='Blues',aspect='auto')
            for y in range(k):
                for x in range(k+2):ax.text(x,y,f'{m[y,x]:.1f}',ha='center',va='center',fontsize=10,color='white' if m[y,x]>55 else '#1d303e')
            ax.set(title=f'{k} choices · {label}',xticks=range(k+2),xticklabels=names,yticks=range(k),yticklabels=names[:k],xlabel='Response',ylabel='True class');ax.tick_params(axis='x',rotation=28)
    fig.colorbar(im,cax=fig.add_axes([.935,.22,.015,.57]),label='Responses within true class (%)')
    fig.suptitle('Response patterns | where the model makes different mistakes',fontsize=16,y=.965)
    fig.text(.075,.06,'All noise levels pooled using held-source weights. Ties / missing choices remain separate; neither model is an accepted final fit.',fontsize=9.4)
    save(fig,'02_response_matrices','ماتریس‌های پاسخ و خطا','سطر: کلاس واقعی؛ ستون: پاسخ. درصدها شامل تساوی و بی‌تصمیمی‌اند؛ صرف نزدیک‌بودن دقت کل کافی نیست.')
    # Class frequency, rather than only accuracy, exposes excessive response bias.
    fig,axs=plt.subplots(1,2,figsize=(13,4.9));fig.subplots_adjust(left=.07,right=.98,bottom=.24,top=.79,wspace=.24)
    for ax,task in zip(axs,TASKS):
        k=int(task[0]);aa=arms(reports[task]);names=reports[task]['classes']+['Tie','No choice'];x=np.arange(k+2)
        for offset,(name,arm,side) in enumerate([('Human','reference','human'),('Reference R1','reference','model'),('Human-head R1','pipeline','model')]):
            values=np.array(aa[arm]['oof'][side+'_confusion']).mean(0)*100;color=COLORS['human' if name=='Human' else arm]
            bars=ax.bar(x+(offset-1)*.24,values,.22,label=name,color=color,alpha=.9)
            ax.bar_label(bars,fmt='%.1f',padding=2,fontsize=8)
        ymax=max(float(p.get_height()) for p in ax.patches);ax.set(title=f'{k} choices',xticks=x,xticklabels=names,ylabel='Share of all responses (%)',ylim=(0,min(100,np.ceil((ymax+8)/10)*10)));ax.tick_params(axis='x',rotation=25);ax.grid(axis='y',alpha=.14)
    axs[0].legend(frameon=False,ncol=3,fontsize=9,loc='upper center',bbox_to_anchor=(.55,1.23))
    fig.suptitle('Class-response bias | human frequencies are the target',fontsize=16,y=.98)
    fig.text(.07,.055,'Class-balanced aggregation; equal response frequency is not assumed. Focused percentage axes; no bars are clipped.',fontsize=9.3)
    save(fig,'03_class_response_bias','بایاس پاسخ به کلاس‌ها','فراوانی پاسخ مدل را با انسان مقایسه می‌کند؛ هدف، برابرکردن اجباری تعداد پاسخ کلاس‌ها نیست.')
    # Acceptance remains endpoint-specific and uses the original frozen margins.
    fig,axs=plt.subplots(2,2,figsize=(13.8,9));fig.subplots_adjust(left=.19,right=.965,bottom=.14,top=.86,hspace=.43,wspace=.34)
    labels=['Choice pattern (JSD)','Accuracy by class/noise','Mean DT','Mean RT','Mean confidence'];allvalues=[]
    for task in TASKS:
        for group in ('source','subject'):
            for a in arms(reports[task],group).values():allvalues.extend(a['ratios_to_train_bootstrap']['weighted'].values())
    xmax=max(allvalues)*1.13
    for row,task in enumerate(TASKS):
        for col,group in enumerate(('source','subject')):
            ax=axs[row,col];ax.axvspan(0,1,color='#67ac8c',alpha=.10);ax.axvline(1,color='#657d70',lw=1.25,ls='--')
            for offset,(arm,marker) in enumerate([('reference','^'),('pipeline','s'),('noimage','o')]):
                a=arms(reports[task],group)[arm];values=[a['ratios_to_train_bootstrap']['weighted'][m] for m in METRICS];ys=np.arange(5)+(offset-1)*.22
                ax.scatter(values,ys,color=COLORS[arm],marker=marker,s=38,label=ARM_LABELS[arm],zorder=3)
                for x,y in zip(values,ys):ax.text(x+.07,y,f'{x:.2f}',va='center',fontsize=8.4,color=COLORS[arm])
            ax.set(title=f"{task[0]} choices · {'source-held-out (primary)' if group=='source' else 'subject-held-out (secondary)'}",yticks=range(5),yticklabels=labels,xlim=(0,xmax),xlabel='Error / original TRAIN human–human margin');ax.invert_yaxis();ax.grid(axis='x',alpha=.13)
    axs[0,0].legend(loc='upper center',bbox_to_anchor=(1.25,1.48),ncol=3,frameon=False,fontsize=9.5)
    fig.suptitle('Separate acceptance checks | smaller is better; margin = 1',fontsize=16,y=.97)
    fig.text(.19,.05,'Margins are the unchanged original 200 TRAIN resamples, not confidence bands around the curves. Passing a margin is not enough:',fontsize=9)
    fig.text(.19,.025,'the model must also satisfy matched-reference / noise-only comparisons, full coverage and final single-identity R10 requirements.',fontsize=9)
    save(fig,'04_fit_acceptance_margins','معیار پذیرش هر مؤلفه','مقادیر بالاتر از ۱ از دامنهٔ اولیهٔ تغییرپذیری انسان–انسان بیرون‌اند. بخش منبع تصویر و بخش فرد جدا گزارش شده‌اند.')
    # Averaging across classes can hide systematic wrong-direction residuals.
    residual={}
    for task in TASKS:
        rows=arms(reports[task])['pipeline']['oof']['curves'];xs=sorted({r['noise_level'] for r in rows});k=int(task[0])
        for ep in ENDPOINTS:
            m=np.empty((k,len(xs)))
            for r in rows:m[r['label'],xs.index(r['noise_level'])]=(r['model_accuracy']-r['human_accuracy'])*100 if ep=='accuracy' else (r['model'][ep]-r['human'][ep])*(1000 if ep in ('DT','RT') else 1)
            residual[task,ep]=m
    fig,axs=plt.subplots(2,4,figsize=(16.7,8.0),constrained_layout=True)
    for col,ep in enumerate(ENDPOINTS):
        maximum=max(np.abs(residual[t,ep]).max() for t in TASKS);maximum=max(maximum,1e-9)
        for row,task in enumerate(TASKS):
            ax=axs[row,col];m=residual[task,ep];im=ax.imshow(m,cmap='RdBu_r',vmin=-maximum,vmax=maximum,aspect='auto')
            xs=sorted({r['noise_level'] for r in arms(reports[task])['pipeline']['oof']['curves']})
            for y in range(len(m)):
                for x in range(len(xs)):ax.text(x,y,f'{m[y,x]:+.0f}' if ep in ('DT','RT') else f'{m[y,x]:+.1f}',ha='center',va='center',fontsize=9,color='white' if abs(m[y,x])>.60*maximum else '#172e3b')
            ax.set(title=(LABELS[col] if row==0 else '')+(' (pp)' if ep=='accuracy' else ' (ms)' if ep in ('DT','RT') else ' (points)'),xticks=range(len(xs)),xticklabels=[f'{v*100:g}' for v in xs],yticks=range(len(m)),yticklabels=reports[task]['classes'],xlabel='Noise (%)')
        fig.colorbar(im,ax=axs[:,col],shrink=.7,label='Model − human')
    fig.suptitle('Conditional residuals | errors hidden by pooled means',fontsize=16)
    save(fig,'05_class_noise_residuals','خطا به تفکیک کلاس و نویز','قرمز: پیش‌بینی بالاتر از انسان؛ آبی: پایین‌تر. واحد دقت درصد-نقطه، زمان میلی‌ثانیه و اطمینان نقطه است.')
    # Condition-level relationships do not pretend to be trial-level prediction.
    palette=['#277aa3','#bd6b2f','#548b53','#865a9c'];fig,axs=plt.subplots(2,2,figsize=(13.6,9.0));fig.subplots_adjust(left=.09,right=.97,bottom=.17,top=.84,hspace=.45,wspace=.28)
    for col,task in enumerate(TASKS):
        rows=arms(reports[task])['pipeline']['oof']['curves']
        for row,ep in enumerate(('DT','RT')):
            ax=axs[row,col]
            for label,name in enumerate(reports[task]['classes']):
                cells=sorted((r for r in rows if r['label']==label),key=lambda r:r['noise_level'])
                for side,style in [('human','o-'),('model','s--')]:ax.plot([r[side][ep] for r in cells],[r[side]['C'] for r in cells],style,color=palette[label],lw=1.7,ms=4.5,label=name if side=='human' else None,markerfacecolor='white' if side=='human' else palette[label])
            ax.set(title=f'{task[0]} choices',xlabel=f'Mean reported {ep} (s)',ylabel='Mean confidence (0–100)',ylim=(0,100));ax.grid(alpha=.17)
            if row==0:ax.legend(ncol=len(reports[task]['classes']),fontsize=8,frameon=False,loc='upper center',bbox_to_anchor=(.5,1.24))
    fig.suptitle('Confidence–time relationships | condition means',fontsize=16,y=.98)
    fig.legend(handles=[Line2D([],[],color='#344955',marker='o',markerfacecolor='white',ls='-',label='Human'),Line2D([],[],color='#344955',marker='s',ls='--',label='Human-head model')],ncol=2,frameon=False,loc='upper center',bbox_to_anchor=(.5,.94))
    fig.text(.09,.08,'Each connected class line traverses five noise levels. This is a class × noise diagnostic, not a trial-level correlation.',fontsize=9.4)
    fig.text(.09,.05,'Time and confidence currently use separate empirical mappings; these plots do not claim that confidence is computed from RT.',fontsize=9.4)
    save(fig,'06_confidence_time_relationships','رابطهٔ اطمینان با زمان','رابطهٔ میانگین‌های کلاس×نویز را نشان می‌دهد؛ این نمودار همبستگی سطح تک‌آزمایش یا قانون فیت‌شدهٔ RT→اطمینان نیست.')
    # Reuse the existing R10 neural uncertainty; do not rerun any bootstrap.
    sampling_path=BASE/'current_reference_R10_sampling_01/comparison.json';sampling=read(sampling_path)
    if sampling['status']!='verified':raise ValueError('Unverified R10 precision report')
    for spec in sampling['binding'].values():bound(spec)
    inputs['reference_R10_sampling']=dict(path=str(sampling_path),sha256=sha(sampling_path))
    fig,axs=plt.subplots(1,2,figsize=(12.6,4.8));fig.subplots_adjust(left=.08,right=.98,bottom=.23,top=.80,wspace=.26)
    for ax,task in zip(axs,TASKS):
        data=sampling['tasks'][task]['noise_summary'];x=np.array(data['noise_levels'])*100;y=np.array(data['point']['accuracy'])*100;ci=data['intervals']['accuracy']
        ax.plot(x,np.array(data['fixed_human_accuracy'])*100,'ko-',label='Fixed human means');ax.plot(x,y,'^-',color=COLORS['reference'],label='Fixed reference / actual R10')
        ax.fill_between(x,np.array(ci['lower'])*100,np.array(ci['upper'])*100,color=COLORS['reference'],alpha=.18,label='Native stream 95% interval')
        ax.set(title=f'{task[0]} choices',xlabel='Noise (%)',ylabel='Correct choices (%)',ylim=(0,100),xticks=x);ax.grid(alpha=.15)
    axs[0].legend(fontsize=8.5,frameon=False);fig.suptitle('Neural sampling uncertainty | existing fixed reference R10',fontsize=15,y=.97)
    fig.text(.08,.09,'Previously verified stream-cluster bootstrap reused exactly; humans/parameters are fixed. Not a band for the new R1 heads.',fontsize=9.5)
    save(fig,'07_reference_R10_uncertainty','عدم‌قطعیت عصبی مرجع ده‌تکراری','بازهٔ عصبی از تحلیل قبلیِ مرجع R10 بازاستفاده شده؛ عدم‌قطعیت انسان یا پارامترها و عدم‌قطعیت مدل‌های جدید R1 نیست.')
    # Save only aggregated scientific data, no participant rows or credentials.
    data=dict(recent={t:dict(classes=reports[t]['classes'],source=arms(reports[t]),subject=arms(reports[t],'subject')) for t in TASKS},input_bindings=inputs)
    save_json(output/'plot_data.json',data)
    with (output/'README_FA.txt').open('w',encoding='utf-8') as f:
        f.write('پلات‌های فیت موجود: همهٔ ۲۵۲۰۰ مشاهده؛ هر مسئله ۲۰ نفر. مقایسهٔ اصلی مدل‌های جدید با مرجع همتای R1 است.\n')
        for item in figures:f.write(item['name']+' — '+item['title']+'\n'+item['caption']+'\n\n')
        f.write('هیچ فیت یا شبیه‌سازی یا بازنمونه‌گیری تازه‌ای برای ساخت این پلات‌ها انجام نشد. کالیبراسیون صرفاً TRAIN؛ نمایش پیش‌بینی‌های دادهٔ کنارگذاشته‌شده در همان جمعیتِ به‌طور تطبیقی بررسی‌شده. هیچ‌یک از دو مسئله فیت کامل پذیرفته‌شده نیست.\n')
        f.write('نتایج اخیر سه‌کلاسه شامل بازگشت مرجع در foldهای فاقد سر واجد شرایط است؛ هویت نهایی واحد نیستند. نتایج کاهش کنتراستِ هنوزکالیبره‌نشده و کنترل quartergain چهارکلاسه درحال‌اجرا وارد پلات‌ها نشده‌اند.\n')
        f.write('چهارکلاسه: عدد gate در شرح ثبت اولیه با طرح دقیق ارسالی یکسان نبود؛ مقایسهٔ واقعی در هر دو بازو gate=0 داشت. این اختلاف در NATIVE_LINK_SCOPE_CLARIFICATION_20261102.json حفظ شده و نتیجه انطباق کامل ثبت اولیه معرفی نمی‌شود.\n')
    cards=''.join(f'<section><h2>{html.escape(i["title"])}</h2><p>{html.escape(i["caption"])}</p><a href="{i["name"]}.png"><img src="{i["name"]}.png" loading="lazy"></a><p><a href="{i["name"]}.svg">نسخهٔ برداری SVG</a></p></section>' for i in figures)
    (output/'index.html').write_text('<!doctype html><html lang="fa" dir="rtl"><meta charset="utf-8"><title>پلات‌های فیت انسان و مدل</title><style>body{font-family:Tahoma,sans-serif;background:#f1f5f7;color:#1c3340;max-width:1400px;margin:auto;padding:24px;line-height:1.9}section{background:white;padding:22px;margin:24px 0;border-radius:12px;box-shadow:0 2px 12px #17374712}img{width:100%;height:auto}a{color:#087f83}.note{background:#fff4d5;padding:15px;border-radius:9px}</style><h1>وضعیت فیت انسان و مدل</h1><p>۲۰ نفر در هر مسئله؛ همهٔ ۲۵٬۲۰۰ مشاهده. مرجع و اتصال انسانی با نمونه‌گیری عصبی همتا.</p><p class="note">هنوز فیت کامل پذیرفته‌شده نداریم. نزدیک‌بودن منحنی‌های میانگین زمان کافی نیست؛ انتخاب‌ها، بایاس و کنترل بدون اطلاعات تصویر هم باید بررسی شوند. نمودارهای R1 و بازهٔ R10 جدا هستند.</p>'+cards+'<p>جزئیات دامنه، محدودیت‌ها و اختلاف شرح gate چهارکلاسه در README_FA.txt؛ دادهٔ تجمیعی در plot_data.json.</p></html>',encoding='utf-8')
    shutil.copyfile(__file__,output/'export_source.py')
    manifest=dict(schema='verified_human_fit_progress_figures_v1',status='exported',inputs=inputs,summary=notes,figures=figures,new_fits=0,new_neural_simulations=0,new_bootstraps=0,
        not_yet_calibrated_or_running_experiments_excluded=True,raw_human_rows_exported=False,human_fit_accepted=False,goal_complete=False,
        files={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in output.iterdir() if p.is_file()})
    save_json(output/'manifest.json',manifest);archive.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(output.iterdir()):z.write(p,p.name)
    return dict(output=str(output),archive=str(archive),archive_sha256=sha(archive),figures=len(figures),new_fits=0)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--archive',type=Path,required=True);a=p.parse_args();print(json.dumps(export(a.output,a.archive)))
