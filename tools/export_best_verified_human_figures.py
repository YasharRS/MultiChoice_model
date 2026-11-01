"""Export the best comparable verified internal pipelines, with honest scope.

No fitting, parameter nomination or new neural simulation occurs. Best means
lowest registered mean choice/time/confidence validation loss among comparable
completed/reviewed families, not a fixed model or successful final human fit.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse,csv,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha,NOISES
from behavioral.pilot.cohort import load_rows
from tools.plot_current_human_fit import confusion,CLASSES

FAMILIES=('matched_case_human','gap_integral_readout','control_image_human_comparison','paired_learning_human_comparison')
METRICS=('total','choice_jsd','DT_quantile','RT_quantile','time_quantile','confidence_quantile')
KEYS=('accuracy','DT','RT','C')
BINDING=('cohort_sha256','trials_sha256','benchmark_sha256','folds','observation_sha256',
         'calibration_sha256','exact_quantile_backend_sha256')


def display_limits(curves,subjects):
    """Shared task limits contain every curve and human interval, with padding."""
    limits={'accuracy':[0.,1.]}
    grids={'DT':.05,'RT':.1,'C':5.}
    for key,grid in grids.items():
        column=KEYS.index(key)
        values=[r[key] for r in curves if r[key] is not None]
        for task in subjects.values():
            values.extend(np.asarray(task['human_interval95'])[:,:,column].ravel().tolist())
        a=np.asarray(values,dtype=float)
        if not len(a) or not np.isfinite(a).all():raise ValueError('Finite plotted range required')
        pad=.08*max(float(np.ptp(a)),grid)
        lower=max(0.,float(np.floor((a.min()-pad)/grid)*grid))
        upper=float(np.ceil((a.max()+pad)/grid)*grid)
        if key=='C':upper=min(100.,upper)
        if not lower<=a.min()<=a.max()<=upper:raise ValueError('Never clip a curve or uncertainty band')
        limits[key]=[round(lower,8),round(upper,8)]
    return limits


def comparable_reviews(phase,task):
    records=[]
    for family in FAMILIES:
        for path in sorted((phase/family).glob('review_'+task+'*/comparison.json')):
            r=read(path)
            if r.get('status')!='verified' or r.get('task')!=task:continue
            fits=[p for p in (phase/family).glob('fit_'+task+'*/result.json') if sha(p)==r['proof']['fit_result_sha256']]
            if len(fits)!=1:raise ValueError('Missing/duplicate verified fitting result')
            fit=read(fits[0]);b=fit['binding']
            if (fit['status']!='complete' or sha(b['bank'])!=r['proof']['bank_sha256']
                    or r['native_repeats_per_image']!=1 or r['coverage']['subjects']!=20
                    or r['coverage']['noisy_images']!=50*int(task[0])
                    or r['full_human_fit_acceptance_met'] is not False
                    or sha(ROOT/b['pipeline_tool'])!=b['code_sha256']):
                raise ValueError('Changed source or incomparable validation scope')
            for name,spec in r.get('figures',{}).items():
                if sha(path.parent/name)!=spec['sha256']:raise ValueError('Changed reviewed figure')
            records.append(dict(family=family,review=path,result=r,fit=fits[0],binding=b))
    if not records:raise ValueError('No verified comparable review')
    first=records[0]
    for record in records:
        if (any(record['binding'][k]!=first['binding'][k] for k in BINDING)
                or record['result']['coverage']['covered_human_trials']!=first['result']['coverage']['covered_human_trials']
                or any(abs(record['result']['aggregate']['reference'][k]-first['result']['aggregate']['reference'][k])>1e-10 for k in METRICS)):
            raise ValueError('Different splits/observer/targets/reference: do not rank these losses')
    return records


def human_intervals(human,sources,task,bootstraps=200,seed=0):
    """Subject and class-balanced source clusters, preserving all five noises."""
    subjects=sorted({r['subject_id'] for r in human});source_ids=sorted(sources)
    if len(subjects)!=20 or len(source_ids)!=10*int(task[0]) or len(human)!=20*len(source_ids)*5:
        raise ValueError('Complete20subject x10source/class x5noise table required')
    si={s:i for i,s in enumerate(subjects)};ji={s:i for i,s in enumerate(source_ids)}
    ni={float(n):i for i,n in enumerate(NOISES)};values=np.full((20,len(source_ids),5,4),np.nan)
    seen=set()
    for row in human:
        index=(si[row['subject_id']],ji[row['source_id']],ni[row['noise_level']])
        if index in seen:raise ValueError('Duplicate human source/noise observation')
        seen.add(index);values[index]=[float(row['correct']),row['decision_time_s'],row['reaction_time_s'],row['confidence_0_100']]
    if not np.isfinite(values).all():raise ValueError('Do not impute missing human report fields')
    rng=np.random.default_rng(seed);draws=[]
    classes=[np.array([ji[s] for s in source_ids if s.split('/',1)[0]==c]) for c in CLASSES[task]]
    if any(len(ids)!=10 for ids in classes):raise ValueError('Ten sources in every class required')
    for _ in range(bootstraps):
        sw=np.bincount(rng.integers(20,size=20),minlength=20);iw=np.zeros(len(source_ids),int)
        for ids in classes:iw+=np.bincount(rng.choice(ids,size=10,replace=True),minlength=len(source_ids))
        draws.append(np.einsum('s,j,sjtm->tm',sw,iw,values)/(sw.sum()*iw.sum()))
    return values.mean(axis=(0,1)),np.quantile(draws,[.025,.975],axis=0)


def export(phase,human_root,output):
    phase,human_root,output=map(lambda p:Path(p).resolve(),(phase,human_root,output))
    if output.exists():raise FileExistsError('Preserve each paper-figure snapshot')
    selected={};ranking=[];curves=[];subjects={}
    for task in ('3class','4class'):
        records=comparable_reviews(phase,task);best=min(records,key=lambda r:(r['result']['aggregate']['selected']['total'],r['family']))
        selected[task]=best;r=best['result'];predictions={n:read(best['review'].parent/(n+'_heldout_predictions.json')) for n in ('reference','selected')}
        expected={(v['source_id'],v['noise_level']) for v in predictions['selected']}
        human=[v for v in load_rows(human_root,task) if (v['source_id'],v['noise_level']) in expected]
        if len(expected)!=50*int(task[0]) or len(predictions['selected'])!=len(expected):
            raise ValueError('Exactly one held-out neural trajectory per noisy image required')
        mean,intervals=human_intervals(human,{s for s,n in expected},task)
        for name in predictions:
            if confusion(predictions[name],int(task[0]))[0].tolist()!=r['confusion_counts'][name]:
                raise ValueError('Reviewed model confusion does not reproduce')
        if confusion(human,int(task[0]),True)[0].tolist()!=r['confusion_counts']['human']:
            raise ValueError('Reviewed human confusion does not reproduce')
        for i,noise in enumerate(NOISES):
            for name in ('reference','selected'):
                record=next(v for v in r['curves'][name] if v['noise_level']==noise and v['correct'] is None)
                if not np.allclose(mean[i],[record['human'][k] for k in KEYS],rtol=0,atol=1e-10):
                    raise ValueError('Human plot means differ from the verified review')
                curves.append(dict(task=task,noise=noise,model=name,**{k:record['model'][k] for k in KEYS},
                    **{'human_'+k:mean[i,j] for j,k in enumerate(KEYS)},
                    **{'human_'+k+'_lo':intervals[0,i,j] for j,k in enumerate(KEYS)},
                    **{'human_'+k+'_hi':intervals[1,i,j] for j,k in enumerate(KEYS)}))
        for record in records:
            ranking.append(dict(task=task,family=record['family'],selected=record is best,
                **record['result']['aggregate']['selected'],review=str(record['review']),review_sha256=sha(record['review'])))
        subjects[task]=dict(human_rows=len(human),subjects=20,noisy_images=len(expected),human_mean=mean.tolist(),
            human_interval95=intervals.tolist(),family=best['family'],review=str(best['review']),review_sha256=sha(best['review']),
            fit=str(best['fit']),fit_sha256=sha(best['fit']),coverage=r['coverage'],within_human_bounds=r['within_human_bounds'],
            aggregate=r['aggregate'],noise_only_null=r['noise_only_null'])
    output.mkdir(parents=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.5,'svg.fonttype':'none',
        'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold'})
    colors=dict(human='#202c35',reference='#bd785a',selected='#007e91');x=np.array(NOISES)*100
    from matplotlib.ticker import MultipleLocator
    axis_limits=display_limits(curves,subjects)
    tick_steps={'accuracy':.2,'DT':.1,'RT':.2,'C':10.}
    titles=('Choice accuracy','Decision-time report','Reaction-time report','Confidence report')
    labels=('Accuracy (fraction)','DT (s)','RT (s)','Confidence (0–100)')
    for task,best in selected.items():
        fig,axes=plt.subplots(2,2,figsize=(7.6,6.4));fig.subplots_adjust(left=.10,right=.98,top=.87,bottom=.20,hspace=.48,wspace=.32)
        for j,(key,ax) in enumerate(zip(KEYS,axes.flat)):
            human=np.array(subjects[task]['human_mean']);ci=np.array(subjects[task]['human_interval95'])
            ax.fill_between(x,ci[0,:,j],ci[1,:,j],color=colors['human'],alpha=.13,lw=0)
            ax.plot(x,human[:,j],'o-',color=colors['human'],label='Human',lw=1.8,ms=4)
            for name,marker,label in [('reference','^','Historical reference'),('selected','s','Selected pipeline')]:
                y=[next(v for v in curves if v['task']==task and v['noise']==noise and v['model']==name)[key] for noise in NOISES]
                ax.plot(x,y,marker+'--',color=colors[name],lw=1.5,ms=4,label=label)
            ax.set(title='ABCD'[j]+'  '+titles[j],xticks=x,xlabel='Gray-pixel noise (%)',ylabel=labels[j]);ax.grid(alpha=.17)
            ax.set_ylim(*axis_limits[key]);ax.yaxis.set_major_locator(MultipleLocator(tick_steps[key]))
        axes[0,0].legend(frameon=False,fontsize=8,loc='best')
        fig.suptitle(f"{task[0]} choices | best verified internal comparison",fontsize=14,y=.975)
        fig.text(.5,.925,f"20 participants · {subjects[task]['noisy_images']} noisy images · source-held-out predictions",ha='center',fontsize=9.5)
        fig.text(.10,.115,'Human bands: 95% intervals from 200 subject × source cluster bootstraps.',fontsize=8.5)
        fig.text(.10,.083,'Nested internal CV; settings vary by fold. One native trajectory per image; no model uncertainty band.',fontsize=8)
        fig.text(.10,.052,'DT / RT / confidence condition on unique model decisions. Ties and no-choice count as accuracy errors.',fontsize=8)
        fig.text(.10,.021,'Focused y-ranges shared across tasks; all curves / bands shown. Internal development; final validation incomplete.',fontsize=7.5,color='#724e40')
        for ext in ('png','svg'):fig.savefig(output/(task+'_psychometric_chronometric.'+ext),dpi=300)
        plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(9.1,7.2));fig.subplots_adjust(left=.08,right=.93,top=.88,bottom=.25,wspace=.43,hspace=.90)
    for row,(task,best) in enumerate(selected.items()):
        k=int(task[0]);r=best['result'];names=list(CLASSES[task])+['Tie','No choice']
        for ax,name in zip(axes[row],('human','reference','selected')):
            matrix=np.array(r['confusion_counts'][name]);pct=100*matrix/matrix.sum(axis=1,keepdims=True)
            im=ax.imshow(pct,cmap='Blues',vmin=0,vmax=100,aspect='auto')
            for y in range(k):
                for c in range(k+2):ax.text(c,y,f'{pct[y,c]:.1f}',ha='center',va='center',fontsize=8,color='white' if pct[y,c]>55 else '#1c3540')
            ax.set(xticks=range(k+2),xticklabels=names,yticks=range(k),yticklabels=CLASSES[task],
                xlabel='Response',ylabel='True class',title={'human':'Human','reference':'Historical reference','selected':'Selected pipeline'}[name])
            ax.tick_params(axis='x',labelrotation=35,labelsize=8)
    fig.colorbar(im,ax=axes.ravel().tolist(),fraction=.026,pad=.025,label='Row percentage (%)')
    fig.suptitle('Confusion matrices | best verified internal comparisons',fontsize=14,y=.975)
    fig.text(.5,.93,'Top: 3 choices (3,000 human / 150 model observations). Bottom: 4 choices (4,000 / 200).',ha='center',fontsize=9)
    fig.text(.08,.052,'Five source-held-out folds; one neural trajectory per image. Settings vary by fold. All missing responses retained.',fontsize=8)
    fig.text(.08,.022,'Percentages describe these noisy subsets; this is not an independent final-population or full-stimulus evaluation.',fontsize=8,color='#724e40')
    for ext in ('png','svg'):fig.savefig(output/('confusion_matrices.'+ext),dpi=300)
    plt.close(fig)
    for name,rows in [('scores.csv',ranking),('curves.csv',curves)]:
        with (output/name).open('w',encoding='utf-8',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    captions=('Figures 1–2. Best verified internal human–model comparison for each task, defined by the lowest registered mean normalized choice/time/confidence loss among comparable reviewed search families. '
        'Curves are held-out-source predictions pooled across five outer folds; parameter and SNN/readout selections can differ between folds. The fitting comparison also includes five subject-held-out folds. '
        'The sample contains all 20 selected participants on ten source images per class at all five gray-pixel noise levels (three choices: 3,000 observations; four choices: 4,000 observations). '
        'Human bands are pointwise 95% percentile intervals from 200 two-way cluster bootstraps of participants and class-balanced source images; all noise versions of a source are sampled together. '
        'Model curves have one actual full 2000-neuron Wang trajectory per image and no neural Monte Carlo uncertainty band. Time and confidence means use unique neural decisions only; ties/no choice remain accuracy errors. '
        'DT/RT are outputs of an empirical report mapping, not direct neural latencies or a physiological decomposition.\n\n'
        'DT, RT and confidence axes use the joint plotted range across both tasks, including every human interval and model curve, with eight percent padding and rounded limits. The accuracy axis spans zero to one. These display changes do not alter any observations, predictions, scores or uncertainty estimates.\n\n'
        'Figure 3. Row-normalized confusion matrices from the same held-out-source predictions; human and model sample sizes differ. Ties/no-choice are explicit columns. '
        'These are adaptive internal developmental comparisons, not a single locked final model, an independent final population test, or successful joint human-fit acceptance. '
        'K3 and K4 SNN checkpoints have different training histories; score differences do not isolate the number of choices. '
        'The family ranking uses the same cohort, folds, observer, loss scales and reproduced historical baseline. Earlier studies with different validation or observation protocols are not ranked by their totals.\n')
    (output/'CAPTIONS.txt').write_text(captions,encoding='utf-8')
    (output/'export_source.py').write_bytes(Path(__file__).read_bytes())
    manifest=dict(schema='best_verified_internal_human_figure_snapshot_v1',status='exported',tasks=subjects,ranking=ranking,
        code_sha256=sha(__file__),source_tool='tools/export_best_verified_human_figures.py',frozen_source='export_source.py',
        cohort_sha256=sha(human_root/'cohort.json'),trials_sha256=sha(human_root/'trials.csv'),
        bootstrap=dict(draws=200,seed=0,clusters=['subject','source_within_class'],noise_versions_grouped=True,model_refitting=False),
        y_axis_limits=axis_limits,y_axis_limits_shared_across_tasks=True,
        y_axis_policy='All model curves and human95% intervals;8%padding; rounded physical-unit limits; accuracy0to1',
        selection_is_adaptive_internal=True,single_locked_model=False,new_neural_runs=0,new_optimized_fits=0,
        full_human_fit_accepted=False,goal_complete=False,
        files={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in output.iterdir()})
    write(output/'manifest.json',manifest);return manifest


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('phase','human-root','output'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();r=export(a.phase,a.human_root,a.output)
    print(json.dumps({task:dict(family=x['family'],total=x['aggregate']['selected']['total']) for task,x in r['tasks'].items()}))
