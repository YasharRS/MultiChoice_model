"""Reconstruct actual held-out dwell predictions and audit the complete fit.

No model selection, fitting or simulation. Every saved outer score and inner
TRAIN-only choice must reproduce before a figure or conclusion is published.
"""
from pathlib import Path
import argparse,json,os,sys
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha,fingerprint,NOISES
from behavioral.pilot.observation import make_target,make_native
from behavioral.pilot.fitting import read_endpoints
from behavioral.research import fast_observation
from behavioral.research.selected_report import prediction_arrays
from tools.fit_sustained_readout_humans import derived_rows,partition
from tools.fit_repeated_wang_humans import checked_inputs,METRICS
from tools.plot_current_human_fit import load_predictions,confusion,image_values,CLASSES
from tools.benchmark_human_image_relations import rho,centered


def reconstruct(study,phase,human_root,task):
    bank_path=study/task/'manifest.json';m=read(bank_path);fit=study/f'fit2_{task}';r=read(fit/'result.json')
    if (r['schema']!='nested_full_R10_sustained_human_fit_v1' or r['status']!='complete'
            or r['binding']['bank_sha256']!=sha(bank_path) or len(r['folds'])!=10
            or {(f['grouping'],f['fold']) for f in r['folds']}!={(g,f) for g in ('source','subject') for f in range(5)}
            or r['binding']['code_sha256']!=sha(ROOT/'tools/fit_sustained_readout_humans.py')
            or sha(m['outcomes'])!=m['outcomes_sha256'] or sha(m['native_rows'])!=m['native_rows_sha256']
            or m['code_sha256']!=sha(ROOT/'behavioral/research/sustained_readout.py')):
        raise ValueError('Complete unchanged native derivation and ten-fold nested fit required')
    _,_,human,_=checked_inputs(human_root,m['source_bank'],task);k=int(task[0])
    if r['binding']['cohort_sha256']!=sha(human_root/'cohort.json') or r['binding']['trials_sha256']!=sha(human_root/'trials.csv'):
        raise ValueError('Human cohort changed')
    rows=read_endpoints(m['native_rows']);ids=[i for i,v in enumerate(rows) if v['noise_level']>0];rows=[rows[i] for i in ids]
    with np.load(m['outcomes'],allow_pickle=False) as a:arrays={key:a[key][:,ids].copy() for key in a.files}
    prior=read(phase/'full_reference_fit'/task/'result.json');cv_path=Path(r['binding']['reference_cv']);prior_cv=read(cv_path)
    if (sha(cv_path)!=r['binding']['reference_cv_sha256'] or prior['status']!='complete'
            or prior['registered_human_bounds']!=r['registered_human_bounds']):raise ValueError('Original comparator or human bounds changed')
    model=[];validations=[]
    for f in r['folds']:
        kind,number=f['grouping'],f['fold'];mapping=r['binding']['folds'][kind]
        selection_path=fit/f'{kind}_{number}'/'selection.json';selection=read(selection_path)
        training,_=partition(human,rows,kind,mapping,number,False)
        if sha(selection_path)!=f['selection_sha256'] or selection['training_rows_sha256']!=fingerprint(training):
            raise ValueError('Inner selection did not use the identical outer TRAIN observations')
        chosen=min(selection['candidates'],key=lambda z:(z['aggregate']['total'],z['readout']['dwell_ms'],z['readout']['threshold_hz'],z['readout']['margin_hz']))
        view=f['selected_view']
        if chosen['view']!=view or selection['selected_view']!=view or m['views'][view]!=f['readout']:
            raise ValueError('Saved outer rule differs from its TRAIN-only selection')
        if f['status']!='converged':raise ValueError('A nonconverged fold cannot yield valid accuracy')
        accepted=[v for v in f['calibration']['attempts'] if v['accepted']]
        best=min(accepted,key=lambda z:z['diagnostic_objective'])
        if best['theta']!=f['calibration']['theta'] or best['diagnostic_objective']>best['start_objective']+1e-10:
            raise ValueError('Final calibration differs from the accepted nonregressing attempt')
        native=derived_rows(rows,arrays,view)
        _,nf=partition(human,native,kind,mapping,number,False);held,nv=partition(human,native,kind,mapping,number,True)
        target=make_target(held,k,make_target(training,k).norms);n=make_native(nv,k)
        values=fast_observation.score(target,n,f['calibration'])
        original=derived_rows(rows,arrays,0);_,ov=partition(human,original,kind,mapping,number,True)
        saved=next(z for z in prior_cv['cases'][0]['folds'] if z['grouping']==kind and z['fold']==number)
        old=fast_observation.score(target,make_native(ov,k),saved['calibration'])
        if any(abs(values[key]-f['validation'][key])>1e-9 or abs(old[key]-f['reference'][key])>1e-9 for key in METRICS):
            raise ValueError('Held-out scores do not reproduce')
        validations.append(dict(grouping=kind,fold=number,sustained=values,legacy=old))
        if kind=='source':
            predicted=prediction_arrays(n,f['calibration']);lookup={int(i):p for p,i in enumerate(n.valid_indices)}
            for i,row in enumerate(nv):
                z=lookup.get(i)
                model.append(dict(source_id=row['source_id'],noise_level=float(row['noise_level']),label=row['label'],
                    choice=row['choice'],correct=row['choice']==row['label'],tie=row['tie'],timeout=row['timeout'],
                    fold=number,repeat=row['repeat'],slot=row['slot'],native_seed=row['native_seed'],
                    readout=f['readout']['id'],neural_latency_s=row['L_s'] if row['choice']>=0 else None,
                    **{key:None if z is None else float(predicted[key][z].mean()) for key in ('DT','RT','C')}))
    if len(model)!=180*k*10 or len({(v['source_id'],v['noise_level'],v['repeat']) for v in model})!=len(model):
        raise ValueError('Complete unique held-out R10 coverage required')
    aggregate={name:{key:float(np.mean([v[name][key] for v in validations])) for key in METRICS} for name in ('sustained','legacy')}
    if any(abs(aggregate[name][key]-r['aggregate'][name][key])>1e-12 for name in aggregate for key in METRICS):
        raise ValueError('Reported aggregate differs from reconstructed outer folds')
    _,old_model,_=load_predictions(phase,human_root,task)
    return human,model,old_model,r,dict(status='verified',scores_reconstructed=20,outer_training_selections_checked=10,
        calibration_attempts_checked=10,source_bank_sha256=sha(bank_path),fit_result_sha256=sha(fit/'result.json'),
        outcome_sha256=m['outcomes_sha256'],new_simulations=0,new_fits=0)


def curves(human,model):
    result=[]
    for noise in NOISES:
        for condition in ('all','correct','error'):
            h=[r for r in human if r['noise_level']==noise and (condition=='all' or bool(r['correct'])==(condition=='correct'))]
            a=[r for r in model if r['noise_level']==noise and (condition=='all' or bool(r['correct'])==(condition=='correct'))]
            valid=[r for r in a if r['choice']>=0]
            result.append(dict(noise_level=noise,condition=condition,human_n=len(h),model_n=len(a),unique_model_n=len(valid),
                human=dict(accuracy=float(np.mean([r['correct'] for r in h])),**{key:float(np.mean([r[field] for r in h])) for key,field in [('DT','decision_time_s'),('RT','reaction_time_s'),('C','confidence_0_100')]}),
                model=dict(accuracy=float(np.mean([r['correct'] for r in a])) if a else None,**{key:float(np.mean([r[key] for r in valid])) if valid else None for key in ('DT','RT','C')})))
    return result


def review(study,phase,human_root,task,output):
    study,phase,human_root,output=(Path(p).resolve() for p in (study,phase,human_root,output))
    if output.exists():raise FileExistsError('Preserve independent reviews and figures')
    human,model,legacy,fit,proof=reconstruct(study,phase,human_root,task);k=int(task[0]);output.mkdir(parents=True)
    metrics={};matrices={};pictures={}
    for name,rows in [('sustained',model),('legacy',legacy)]:
        images=image_values(human,rows);valid=[v for v in images if v['model']['C'] is not None]
        conditions=np.array([v['label']*5+list(NOISES).index(v['noise_level']) for v in valid])
        metrics[name]=dict(accuracy=float(np.mean([r['correct'] for r in rows])),unique_fraction=float(np.mean([r['choice']>=0 for r in rows])),
            image_C_rho=rho([v['human']['C'] for v in valid],[v['model']['C'] for v in valid]),
            within_class_noise_C_rho=rho(centered([v['human']['C'] for v in valid],conditions),centered([v['model']['C'] for v in valid],conditions)))
        matrices[name]=confusion(rows,k)[0].tolist();pictures[name]=curves(human,rows)
    matrices['human']=confusion(human,k,True)[0].tolist()
    result=dict(schema='independently_verified_sustained_human_review_v1',task=task,status='verified',proof=proof,
        aggregate=fit['aggregate'],within_human_bounds=fit['within_human_bounds'],registered_human_bounds=fit['registered_human_bounds'],
        source_heldout_patterns=metrics,confusion_counts=matrices,curves=pictures,
        reference_null_aggregate=read(phase/'full_reference_fit'/task/'result.json')['noise_only_null']['aggregate'],
        full_human_fit_acceptance_met=False,goal_complete=False,
        interpretation='Nested same20-subject validation; selected readout can differ across outer folds. No new independent population test. Model curves condition on unique responses for DT/RT/C; no fabricated times for unanswered trials.')
    write(output/'comparison.json',result)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none'})
    colors=dict(human='#1976a3',legacy='#c35735',sustained='#329071');x=np.array(NOISES)*100
    fig,axes=plt.subplots(2,2,figsize=(11,7.5),layout='constrained')
    for ax,metric in zip(axes.flat,('accuracy','DT','RT','C')):
        for name in ('human','legacy','sustained'):
            rows=pictures['sustained' if name=='human' else name]
            values=[next(r for r in rows if r['noise_level']==n and r['condition']=='all')['human' if name=='human' else 'model'][metric] for n in NOISES]
            ax.plot(x,values,'o-' if name=='human' else 's--',lw=2,color=colors[name],label=name)
        ax.set(xlabel='Gray-pixel noise (%)',ylabel={'accuracy':'Accuracy (fraction)','DT':'Predicted / reported DT (s)','RT':'Predicted / reported RT (s)','C':'Confidence (0-100)'}[metric],xticks=x,title=metric)
        ax.grid(alpha=.18)
        if metric=='accuracy':ax.set_ylim(0,1)
        elif metric=='C':ax.set_ylim(0,100)
        else:ax.set_ylim(bottom=0)
    axes[0,0].legend();fig.suptitle(task+' | unchanged full Wang + frozen SNN | R10',fontsize=15)
    fig.supxlabel('Source-held-out observation predictions. Human20; no independent new population.\nSustained rule selected inside outer TRAIN only. Neural time is not human DT/RT. Uncertainty not shown.',fontsize=9)
    fig.savefig(output/'human_comparison.png',dpi=175);fig.savefig(output/'human_comparison.svg');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4.3),layout='constrained');labels=list(CLASSES[task])+['Tie','None']
    for ax,name in zip(axes,('human','legacy','sustained')):
        a=np.array(matrices[name]);p=100*a/a.sum(axis=1,keepdims=True);im=ax.imshow(p,cmap='Blues',vmin=0,vmax=100,aspect='equal')
        for row in range(k):
            for c in range(k+2):ax.text(c,row,f'{p[row,c]:.1f}',ha='center',va='center',fontsize=8,color='white' if p[row,c]>50 else '#19334a')
        ax.set(xticks=range(k+2),xticklabels=labels,yticks=range(k),yticklabels=CLASSES[task],title=name,xlabel='Response',ylabel='True class')
    fig.colorbar(im,ax=axes,label='Row percentage (%)',shrink=.75);fig.suptitle(task+' | all noisy stimuli; ties/no choice remain in denominators',fontsize=13)
    fig.savefig(output/'confusion.png',dpi=175);fig.savefig(output/'confusion.svg');plt.close(fig)
    result['figures']={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in output.iterdir() if p.suffix in ('.png','.svg')}
    write(output/'comparison.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('study','phase','human-root','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--task',choices=('3class','4class'),required=True);a=p.parse_args()
    r=review(a.study,a.phase,a.human_root,a.task,a.output);print(json.dumps(dict(task=a.task,status=r['status'],aggregate=r['aggregate'],patterns=r['source_heldout_patterns'])))
