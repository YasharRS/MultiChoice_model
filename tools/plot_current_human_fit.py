"""Render saved human-fit diagnostics without simulation, selection or fitting.

Main figures use the full original-circuit R10 reference. Observation predictions
use each source's saved held-out-fold calibration. Earlier R3 intrinsic searches
are shown in a separate figure; new control-only settings have no human curves.
"""
from pathlib import Path
from collections import defaultdict,Counter
import argparse,csv,json,os,sys,zipfile
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha,fingerprint,NOISES
from behavioral.pilot.observation import make_native,make_target
from behavioral.research.fast_observation import score
from behavioral.research.selected_report import prediction_arrays
from tools.fit_repeated_wang_humans import checked_inputs,METRICS
from tools.benchmark_human_image_relations import rho

CLASSES={'3class':('cow','dog','horse'),'4class':('car','cow','cup','pear')}
FIELDS={'accuracy':'correct','DT':'decision_time_s','RT':'reaction_time_s','C':'confidence_0_100'}
HUMAN='#1976a3';MODEL='#cf5b35';ERROR='#8b5aa2'


def load_predictions(phase,human_root,task):
    bank_path=phase/'full_reference'/task/'comparison.json';fit_root=phase/'full_reference_fit'/task
    proof,entry,human,native=checked_inputs(human_root,bank_path,task)
    result=read(fit_root/'result.json');cv=read(fit_root/'refined/comparison.json');k=int(task[0])
    if (result['status']!='complete' or result['bank_sha256']!=sha(bank_path) or len(cv['cases'])!=1
            or cv['status']!='complete' or cv['binding']!=result['coverage']['binding']):
        raise ValueError('Complete unchanged full reference and its saved CV required')
    binding=cv['binding'];case=cv['cases'][0]
    for key,file in [('cohort_sha256',human_root/'cohort.json'),('trials_sha256',human_root/'trials.csv'),
                     ('observation_sha256',ROOT/'behavioral/pilot/observation.py'),
                     ('calibration_sha256',ROOT/'behavioral/research/calibration.py'),
                     ('exact_quantile_backend_sha256',ROOT/'behavioral/research/fast_observation.py')]:
        if binding[key]!=sha(file):raise ValueError('Saved prediction protocol changed: '+key)
    if any(case[key]!=result['selected'][key] for key in ('setting','threshold_hz','confidence','aggregate')):
        raise ValueError('Saved plotted model differs from the fitted selection')
    records=[r for r in case['folds'] if r['grouping']=='source'];mapping=binding['folds']['source']
    if len(records)!=5 or {r['fold'] for r in records}!=set(range(5)):raise ValueError('Five saved source folds required')
    model=[]
    for record in records:
        f=record['fold'];held=[r for r in human if mapping[r['source_id']]==f];train=[r for r in human if mapping[r['source_id']]!=f]
        rows=[r for r in native if mapping[r['source_id']]==f]
        identity=fingerprint(dict(binding=binding,grouping='source',fold=f))
        if record['status']!='converged' or record['input_sha256']!=identity:raise ValueError('Saved fold is not a converged held-out prediction')
        n=make_native(rows,k);cal=record['calibration'];target=make_target(held,k,make_target(train,k).norms)
        values=score(target,n,cal)
        if any(abs(values[m]-record['validation'][m])>1e-9 for m in METRICS):raise ValueError('Saved validation scores no longer reproduce')
        pred=prediction_arrays(n,cal);lookup={int(i):p for p,i in enumerate(n.valid_indices)}
        for i,row in enumerate(rows):
            z=lookup.get(i);c=int(row['choice'])
            model.append(dict(source_id=row['source_id'],noise_level=float(row['noise_level']),label=row['label'],choice=c,
                correct=c==row['label'],tie=bool(row['tie']),timeout=bool(row['timeout']),fold=f,
                repeat=row['repeat'],slot=row['slot'],native_seed=row['native_seed'],
                **{m:None if z is None else float(pred[m][z].mean()) for m in ('DT','RT','C')}))
    counts=Counter((r['source_id'],r['noise_level']) for r in model)
    if len(model)!=180*k*10 or set(counts.values())!={10}:raise ValueError('Every noisy stimulus needs ten actual neural paths')
    if any(CLASSES[task][r['true_label_vision']]!=r['class_name'] for r in human):raise ValueError('Human-to-Vision class order mismatch')
    return human,model,dict(bank_path=str(bank_path),bank_sha256=sha(bank_path),endpoint_sha256=entry['endpoint_sha256'],
        fit_path=str(fit_root/'result.json'),fit_sha256=sha(fit_root/'result.json'),cv_path=str(fit_root/'refined/comparison.json'),
        cv_sha256=sha(fit_root/'refined/comparison.json'),source_folds_reconstructed=5,readout=entry['decision_readout'],
        setting=entry['locked_candidate'],human_trials=len(human),native_noisy_paths=len(model),native_repeats=10,
        observation_prediction='Saved source-held-out folds, not a fresh population test',cv_score=case['aggregate'])


def human_intervals(rows,k,draws=200):
    subjects=sorted({r['subject_id'] for r in rows});keys=sorted({(r['source_id'],r['noise_level']) for r in rows})
    si={s:i for i,s in enumerate(subjects)};ki={key:i for i,key in enumerate(keys)}
    arrays={m:np.full((20,len(keys)),np.nan) for m in FIELDS};labels={};seen=set()
    for row in rows:
        key=row['source_id'],row['noise_level'];position=si[row['subject_id']],ki[key]
        if position in seen:raise ValueError('Duplicate human trial in plotting cohort')
        seen.add(position);labels[key]=row['true_label_vision']
        for m,field in FIELDS.items():arrays[m][position]=row[field]
    if len(subjects)!=20 or any(not np.isfinite(v).all() for v in arrays.values()):raise ValueError('No imputation of human observations')
    sources={c:sorted({s for (s,n),label in labels.items() if label==c}) for c in range(k)}
    conditions=[(c,float(n),condition) for c in (-1,*range(k)) for n in NOISES for condition in ('all','correct','error')]
    samples={key:{m:[] for m in FIELDS} for key in conditions};rng=np.random.default_rng(0)
    for _ in range(draws):
        people=rng.integers(0,20,20)
        selected=[ki[s,float(n)] for c in range(k) for s in rng.choice(sources[c],len(sources[c]),replace=True) for n in NOISES]
        noise=np.array([keys[i][1] for i in selected]);cls=np.array([labels[keys[i]] for i in selected])
        a={m:v[np.ix_(people,selected)] for m,v in arrays.items()}
        for key in conditions:
            c,n,condition=key;columns=(noise==n)&((cls==c) if c>=0 else True)
            correct=a['accuracy'][:,columns];mask=np.ones_like(correct,bool) if condition=='all' else correct.astype(bool) if condition=='correct' else ~correct.astype(bool)
            for m in FIELDS:
                values=a[m][:,columns][mask];samples[key][m].append(float(values.mean()) if len(values) else np.nan)
    return {key:{m:dict(low=float(np.nanquantile(v,.025)),high=float(np.nanquantile(v,.975)),valid_draws=int(np.isfinite(v).sum()))
                 if np.isfinite(v).any() else dict(low=None,high=None,valid_draws=0) for m,v in series.items()} for key,series in samples.items()}


def summarize(human,model,k,ci):
    records=[]
    for label in (-1,*range(k)):
        for noise in NOISES:
            for condition in ('all','correct','error'):
                h=[r for r in human if r['noise_level']==noise and (label<0 or r['true_label_vision']==label)
                   and (condition=='all' or bool(r['correct'])==(condition=='correct'))]
                m=[r for r in model if r['noise_level']==noise and (label<0 or r['label']==label)
                   and (condition=='all' or bool(r['correct'])==(condition=='correct'))]
                valid=[r for r in m if r['choice']>=0]
                record=dict(label=label,noise_level=float(noise),condition=condition,human_n=len(h),model_paths=len(m),model_unique_paths=len(valid),human={},model={},human_ci=ci[label,float(noise),condition])
                for metric,field in FIELDS.items():
                    record['human'][metric]=float(np.mean([r[field] for r in h])) if h else None
                    values=[r['correct'] for r in m] if metric=='accuracy' else [r[metric] for r in valid]
                    record['model'][metric]=float(np.mean(values)) if values else None
                records.append(record)
    return records


def confusion(rows,k,human=False):
    matrix=np.zeros((k,k+2),int)
    for r in rows:
        label=r['true_label_vision'] if human else r['label'];choice=r['choice_vision'] if human else r['choice']
        column=choice if choice>=0 else k if r['tie'] else k+1
        matrix[label,column]+=1
    if np.any(matrix.sum(1)==0):raise ValueError('Missing true class in confusion matrix')
    normalized=matrix/matrix.sum(1,keepdims=True)
    if not np.allclose(normalized.sum(1),1.):raise ValueError('Tie/timeout columns must remain in row denominators')
    return matrix,normalized


def image_values(human,model):
    hg=defaultdict(list);mg=defaultdict(list)
    for r in human:hg[r['source_id'],r['noise_level']].append(r)
    for r in model:mg[r['source_id'],r['noise_level']].append(r)
    result=[]
    for key,h in sorted(hg.items()):
        m=mg[key];valid=[r for r in m if r['choice']>=0]
        result.append(dict(source_id=key[0],noise_level=key[1],label=h[0]['true_label_vision'],
            human={metric:float(np.mean([r[field] for r in h])) for metric,field in FIELDS.items()},
            model={metric:(float(np.mean([r['correct'] for r in m])) if metric=='accuracy' else float(np.mean([r[metric] for r in valid])) if valid else None) for metric in FIELDS},
            unique_paths=len(valid),native_paths=len(m)))
    return result


def draw(data,phase,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,
        'axes.titlesize':13,'axes.labelsize':11,'savefig.dpi':180,'figure.facecolor':'white','axes.facecolor':'white'})
    x=np.array(NOISES)*100
    def save(fig,name):
        fig.savefig(output/(name+'.png'),bbox_inches='tight');fig.savefig(output/(name+'.svg'),bbox_inches='tight');plt.close(fig)
    def curve(ax,rows,metric,label=-1,condition='all',scale=1.,bands=True):
        group=sorted([r for r in rows if r['label']==label and r['condition']==condition],key=lambda r:r['noise_level'])
        h=np.array([r['human'][metric] if r['human'][metric] is not None else np.nan for r in group])*scale
        m=np.array([r['model'][metric] if r['model'][metric] is not None else np.nan for r in group])*scale
        ax.plot(x,h,'o-',color=HUMAN,lw=2,label='Human');ax.plot(x,m,'s--',color=MODEL,lw=2,label='Model: source-held-out')
        if bands:
            lo=np.array([r['human_ci'][metric]['low'] if r['human_ci'][metric]['low'] is not None else np.nan for r in group])*scale
            hi=np.array([r['human_ci'][metric]['high'] if r['human_ci'][metric]['high'] is not None else np.nan for r in group])*scale
            ax.fill_between(x,lo,hi,color=HUMAN,alpha=.12,lw=0)
        ax.set_xticks(x);ax.set_xlabel('Gray-pixel noise (%)');ax.grid(alpha=.17)
    fig,axes=plt.subplots(1,2,figsize=(11,4.1),layout='constrained')
    for ax,(task,d) in zip(axes,data.items()):
        curve(ax,d['summary'],'accuracy',scale=100);ax.axhline(100/len(CLASSES[task]),ls=':',lw=1,color='#666666',label='Chance')
        ax.set(title=task.replace('class',' choices'),ylabel='Correct choices (%)',ylim=(0,103))
    axes[0].legend(fontsize=9);fig.suptitle('Psychometric curves | full noisy TEST | original Wang circuit',fontsize=15)
    fig.supxlabel('20 people per task; model: 10 neural paths/image. Ties and no-choice outcomes count as errors.\nShading: pointwise 95% subject + source bootstrap (200 draws); no model uncertainty band.',fontsize=9)
    save(fig,'psychometric')
    fig,axes=plt.subplots(2,4,figsize=(15,7),layout='constrained')
    for row,(task,d) in enumerate(data.items()):
        for c,name in enumerate(CLASSES[task]):
            ax=axes[row,c];curve(ax,d['summary'],'accuracy',label=c,scale=100);ax.axhline(100/len(CLASSES[task]),ls=':',lw=1,color='#777777')
            ax.set(title=task+' / '+name,ylabel='Correct (%)',ylim=(0,103))
        for c in range(len(CLASSES[task]),4):axes[row,c].axis('off')
    axes[0,0].legend(fontsize=8);fig.suptitle('Class-specific psychometric curves | full R10 reference',fontsize=16);save(fig,'psychometric_by_class')
    fig,axes=plt.subplots(2,2,figsize=(11,7.5),layout='constrained')
    for row,(task,d) in enumerate(data.items()):
        for col,metric in enumerate(('DT','RT')):
            ax=axes[row,col]
            for condition,color,marker in [('correct',HUMAN,'o'),('error',ERROR,'^')]:
                group=sorted([r for r in d['summary'] if r['label']==-1 and r['condition']==condition],key=lambda r:r['noise_level'])
                for side,style in [('human','-'),('model','--')]:
                    y=[np.nan if r[side][metric] is None else r[side][metric] for r in group]
                    ax.plot(x,y,marker=marker,ls=style,color=color,lw=2,label=f'{side}: {condition}')
                lo=[np.nan if r['human_ci'][metric]['low'] is None else r['human_ci'][metric]['low'] for r in group]
                hi=[np.nan if r['human_ci'][metric]['high'] is None else r['human_ci'][metric]['high'] for r in group]
                ax.fill_between(x,lo,hi,color=color,alpha=.10,lw=0)
            ax.set(title=task+' / '+metric,ylabel='Mean reported '+metric+' (s)',xlabel='Gray-pixel noise (%)',xticks=x);ax.grid(alpha=.17);ax.set_ylim(bottom=0)
    axes[0,0].legend(fontsize=9,ncol=2);fig.suptitle('Chronometric curves | saved source-held-out observation calibration',fontsize=15)
    fig.supxlabel('Solid: human; dashed: model. Model times condition on unique responses; ties/timeouts have no fabricated time.\nDT/RT are empirical report predictions, not raw Wang latency. Shading: human bootstrap only.',fontsize=9)
    save(fig,'chronometric')
    fig,axes=plt.subplots(2,2,figsize=(12,8.4),layout='constrained')
    for row,(task,d) in enumerate(data.items()):
        labels=list(CLASSES[task])+['Tie','No\nchoice']
        for col,side in enumerate(('human','model')):
            ax=axes[row,col];counts,values=d['confusion'][side];im=ax.imshow(values*100,vmin=0,vmax=100,cmap='Blues',aspect='equal')
            for i in range(len(CLASSES[task])):
                for j in range(len(labels)):
                    ax.text(j,i,f'{values[i,j]*100:.1f}',ha='center',va='center',fontsize=10,color='white' if values[i,j]>.50 else '#18364a')
            ax.set(xticks=np.arange(len(labels)),xticklabels=labels,yticks=np.arange(len(CLASSES[task])),yticklabels=CLASSES[task],
                xlabel='Response',ylabel='True class',title=task+' / '+side+f' (n={counts.sum():,})')
            ax.axvline(len(CLASSES[task])-.5,color='#526879',ls=':',lw=1)
    fig.colorbar(im,ax=axes.ravel().tolist(),label='Row percentage (%)',shrink=.75)
    fig.suptitle('Confusion matrices | all five noise levels | full original-circuit reference',fontsize=15)
    fig.supxlabel('Every row sums to 100%, including ties and no-choice outcomes. Human class order is explicitly mapped to Vision order.',fontsize=9)
    save(fig,'confusion_matrices')
    fig,axes=plt.subplots(2,3,figsize=(15,7.2),layout='constrained')
    for row,(task,d) in enumerate(data.items()):
        ax=axes[row,0];curve(ax,d['summary'],'C');ax.set(title=task+' / confidence',ylabel='Mean confidence (0-100)',ylim=(0,100))
        images=[r for r in d['images'] if r['model']['C'] is not None];ax=axes[row,1]
        for c,name in enumerate(CLASSES[task]):
            group=[r for r in images if r['label']==c]
            ax.scatter([r['human']['C'] for r in group],[r['model']['C'] for r in group],s=17,alpha=.55,label=name)
        ax.plot([0,100],[0,100],':',color='#888888');cor=rho([r['human']['C'] for r in images],[r['model']['C'] for r in images])
        ax.set(title=f'{task} / image confidence: rho={cor:.3f}',xlabel='Human mean confidence',ylabel='Model predicted mean confidence',xlim=(0,100),ylim=(0,100));ax.legend(fontsize=8)
        ax=axes[row,2];labels=list(CLASSES[task])+['Tie','None'];positions=np.arange(len(labels))
        for side,offset,color in [('human',-.18,HUMAN),('model',.18,MODEL)]:
            counts=d['confusion'][side][0];freq=100*counts.sum(0)/counts.sum();ax.bar(positions+offset,freq,.34,color=color,label=side)
        ax.set(xticks=positions,xticklabels=labels,ylabel='All responses (%)',title=task+' / response bias',ylim=(0,65));ax.grid(axis='y',alpha=.15)
    axes[0,0].legend(fontsize=8);axes[0,2].legend(fontsize=8);fig.suptitle('Confidence and response bias | full R10 reference',fontsize=16)
    fig.supxlabel('Confidence predictions use saved source-held-out calibration and unique decisions only. Global confidence matching does not guarantee image-specific agreement.',fontsize=9)
    save(fig,'confidence_and_bias')
    # Keep earlier intrinsic R3 subsets visibly separate from full-data curves.
    fig,axes=plt.subplots(2,4,figsize=(15,7),layout='constrained');subset_sources={}
    for row,(task,k) in enumerate((('3class',3),('4class',4))):
        root=phase.parent.parent/'kaggle_parallel_vision'/f'20261031t005400z-qualified-balance-0{k-1}-{k}c'
        path=root/'predictive_profile/heldout_patterns.json'
        if not path.exists():path=root/'human_fit/heldout_patterns.json'
        a=read(path);subset_sources[task]=dict(path=str(path),sha256=sha(path))
        for col,metric in enumerate(('accuracy','DT','RT','C')):
            ax=axes[row,col];human_drawn=False
            for index,(name,model) in enumerate(a['models'].items()):
                images=model['images'];ys=[];hy=[]
                for n in NOISES:
                    selected=[r for r in images if r['noise_level']==n];valid=[r for r in selected if r['model'][metric] is not None]
                    weights=np.array([r['model'].get('unique',1) for r in valid]) if metric!='accuracy' else np.ones(len(valid))
                    ys.append(float(np.average([r['model'][metric] for r in valid],weights=weights)) if len(valid) else np.nan)
                    hy.append(float(np.mean([r['human'][metric] for r in selected])))
                if not human_drawn:ax.plot(x,hy,'o-',color=HUMAN,label='Human: same subset');human_drawn=True
                ax.plot(x,ys,'s--',color='#cf5b35' if name=='paired-original' else '#5a8b47',label='Original Wang' if name=='paired-original' else 'Changed Wang')
            ax.set(title=task+' / '+metric,xlabel='Noise (%)',xticks=x,ylabel={'accuracy':'Accuracy (fraction)','DT':'Reported DT (s)','RT':'Reported RT (s)','C':'Confidence (0-100)'}[metric]);ax.grid(alpha=.15)
            if metric=='accuracy':ax.set_ylim(0,1)
    axes[0,0].legend(fontsize=8);fig.suptitle('Earlier intrinsic-parameter comparisons | R3 search subsets only',fontsize=15)
    fig.supxlabel('Different stimulus coverage/readout protocol from the full-reference figures. K3: tau75 / inhibition0.9; K4: tau150 / w_plus1.5.\nEach circuit uses its selected saved policy; these curves are exploratory, not full R10 confirmation. New adaptive control-only circuits are excluded.',fontsize=9)
    save(fig,'intrinsic_search_subset');return subset_sources


def main(a):
    phase,human_root,output=map(lambda p:Path(p).resolve(),(a.phase_root,a.human_root,a.output))
    if output.exists():raise FileExistsError('Do not overwrite existing scientific figures')
    output.mkdir(parents=True);data={};sources={};summary_rows=[];confusion_rows=[]
    for task in CLASSES:
        k=int(task[0]);human,model,provenance=load_predictions(phase,human_root,task)
        ci=human_intervals(human,k);summary=summarize(human,model,k,ci);images=image_values(human,model)
        matrices={side:confusion(rows,k,side=='human') for side,rows in [('human',human),('model',model)]}
        data[task]=dict(summary=summary,images=images,confusion=matrices);sources[task]=provenance
        for r in summary:
            for metric in FIELDS:
                summary_rows.append(dict(task=task,class_name='all' if r['label']<0 else CLASSES[task][r['label']],noise_fraction=r['noise_level'],condition=r['condition'],metric=metric,
                    human_mean=r['human'][metric],model_mean=r['model'][metric],human_ci_low=r['human_ci'][metric]['low'],human_ci_high=r['human_ci'][metric]['high'],human_trials=r['human_n'],model_paths=r['model_paths'],model_unique_paths=r['model_unique_paths']))
        for side,(counts,values) in matrices.items():
            labels=list(CLASSES[task])+['tie','no_choice']
            for i in range(k):
                for j in range(k+2):confusion_rows.append(dict(task=task,side=side,true_class=CLASSES[task][i],response=labels[j],count=int(counts[i,j]),row_percent=float(values[i,j]*100)))
        write(output/(task+'_image_predictions.json'),images)
        print(json.dumps(dict(task=task,source_folds_verified=5,human_trials=len(human),native_paths=len(model),mean_accuracy=float(matrices['model'][0].trace()/matrices['model'][0].sum()))),flush=True)
    for name,rows in [('curves.csv',summary_rows),('confusion_matrices.csv',confusion_rows)]:
        with (output/name).open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    subset=draw(data,phase,output)
    write(output/'figures_manifest.json',dict(schema='current_human_fit_figures_v1',source=sources,subset_source=subset,
        human_cohort_sha256=sha(human_root/'cohort.json'),trials_sha256=sha(human_root/'trials.csv'),plot_code_sha256=sha(__file__),
        new_neural_simulations=0,new_human_fits=0,model_selected=False,experiment_workflow_resumed=False,
        main_scope='Full noisy original-circuit reference, all20people/task,10actualneuralpaths/image. Observation parameters use saved source-held-out folds. No fresh population claim.',
        uncertainty='Pointwise human95%subject+class-stratified-source bootstrap,200draws,seed0. All5noises of a source stay together. Model neural/parameter uncertainty is not displayed;64report quadrature points are not neural replicates.',
        missing_outcomes='Ties/timeouts count as errors and remain separate confusion columns; no time/confidence imputation.',
        files={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in output.iterdir() if p.is_file()}))
    archive=output.with_suffix('.zip')
    if archive.exists():raise FileExistsError('Keep each figure delivery immutable')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(output.iterdir()):z.write(p,p.name)
    print(json.dumps(dict(output=str(output),archive=str(archive),archive_sha256=sha(archive),new_fits=0)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('phase-root','human-root','output'):p.add_argument('--'+name,type=Path,required=True)
    main(p.parse_args())
