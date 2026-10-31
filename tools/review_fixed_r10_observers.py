"""Reconstruct nested R10 observer scores and plot source-held-out predictions."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha,fingerprint
from behavioral.pilot.observation import make_target,make_native,BOUNDS
from behavioral.pilot.comparison import neural_summary
from behavioral.research import fast_observation
from behavioral.research.selected_report import prediction_arrays
from tools.compare_frozen_subset_sampling import load
from tools.fit_frozen_subset_humans import training_selection
from tools.fit_sustained_readout_humans import partition
from tools.fit_repeated_wang_humans import METRICS


def same_scores(left,right):
    if any(not np.isclose(left[m],right[m],rtol=0,atol=1e-9) for m in METRICS):
        raise ValueError('Saved behavioral scores no longer reconstruct')


def checked_calibration(calibration,target,native):
    if calibration['status']!='converged':raise ValueError('No valid nonconverged calibration')
    accepted=[a for a in calibration['attempts'] if a['accepted']]
    if not accepted or any(a['status']!='converged' or a['diagnostic_objective']>a['start_objective']+1e-10 for a in accepted):
        raise ValueError('Converged, nonregressing optimizer attempts required')
    best=min(accepted,key=lambda a:a['diagnostic_objective'])
    theta=np.asarray(calibration['theta'])
    if not np.array_equal(theta,np.asarray(best['theta'])) or np.any(theta<BOUNDS[:,0]) or np.any(theta>BOUNDS[:,1]):
        raise ValueError('Saved observation parameters differ from the bounded optimizer result')
    measured=fast_observation.score(target,make_native(native,target.k),calibration)
    same_scores(measured,calibration['training'])
    if not np.isclose(measured['total'],best['diagnostic_objective'],rtol=0,atol=1e-9):
        raise ValueError('Saved optimizer objective no longer reconstructs')


def plot(human,predictions,k,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    colors={'human':'#1976a3','reference':'#ce5938','candidate':'#258c74'}
    x=np.array(sorted({r['noise_level'] for r in human}));fig,axes=plt.subplots(1,4,figsize=(14,3.9),layout='constrained')
    fields={'accuracy':'correct','DT':'decision_time_s','RT':'reaction_time_s','C':'confidence_0_100'}
    for ax,(metric,field) in zip(axes,fields.items()):
        scale=100 if metric=='accuracy' else 1
        y=[np.mean([r[field] for r in human if r['noise_level']==n])*scale for n in x]
        ax.plot(x*100,y,'o-',color=colors['human'],label='Human')
        for name,rows in predictions.items():
            y=[]
            for n in x:
                selected=[r for r in rows if r['noise_level']==n and (metric=='accuracy' or r[metric] is not None)]
                y.append(np.mean([r['correct'] if metric=='accuracy' else r[metric] for r in selected])*scale if selected else np.nan)
            ax.plot(x*100,y,'s--',color=colors[name],label=name.capitalize())
        ax.set(title={'accuracy':'Accuracy (%)','DT':'Reported DT (s)','RT':'Reported RT (s)','C':'Confidence (0-100)'}[metric],xlabel='Noise (%)',xticks=x*100)
        ax.grid(alpha=.15)
        if metric in ('accuracy','C'):ax.set_ylim(0,100)
        else:ax.set_ylim(bottom=0)
    axes[0].legend(fontsize=8);fig.suptitle(f'{k} choices | fixed pipelines, nested R10 observation calibration',fontsize=14)
    fig.supxlabel('Same previously developed image subset, 20 humans; 10 real neural paths/image. Source-held-out observer predictions.\n'
        'No new physical-model selection, independent end-to-end validation, or uncertainty band. Times/confidence require a unique choice.',fontsize=8)
    fig.savefig(output/'human_comparison.png',dpi=180);fig.savefig(output/'human_comparison.svg');plt.close(fig)


def review(fit,human_root,output):
    fit,human_root,output=map(lambda p:Path(p).resolve(),(fit,human_root,output))
    if output.exists():raise FileExistsError('Preserve each independent review')
    result=read(fit/'result.json');b=result['binding']
    if result['status']!='complete' or result['schema']!='nested_fixed_r10_pipeline_observers_v1':raise ValueError('Complete nested R10 fit required')
    for key,file in [('code_sha256','tools/fit_frozen_subset_humans.py'),('input_checker_sha256','tools/compare_frozen_subset_sampling.py'),
        ('scoring_sha256','behavioral/research/fast_observation.py'),('observation_sha256','behavioral/pilot/observation.py'),
        ('calibration_sha256','behavioral/research/calibration.py'),('folding_sha256','behavioral/research/study.py'),
        ('partition_sha256','tools/fit_sustained_readout_humans.py'),('score_helpers_sha256','tools/fit_coupling_humans.py'),
        ('descriptive_sha256','behavioral/research/selected_report.py')]:
        if sha(ROOT/file)!=b[key]:raise ValueError('Calibration implementation changed: '+key)
    if sha(b['reference'])!=b['reference_sha256'] or sha(b['candidate'])!=b['candidate_sha256']:raise ValueError('Input reports changed')
    if sha(human_root/'cohort.json')!=b['cohort_sha256'] or sha(human_root/'trials.csv')!=b['trials_sha256']:
        raise ValueError('Human cohort or observations changed')
    if (len(result['folds'])!=10 or {(r['grouping'],r['fold']) for r in result['folds']}
            !={(g,f) for g in ('source','subject') for f in range(5)}):
        raise ValueError('Exactly five source and five subject folds required')
    if read(fit/'protocol.json')['binding']!=b:raise ValueError('Saved nested protocol changed')
    _,human,models,_=load(b['reference'],b['candidate'],human_root);k=int(result['task'][0])
    if fingerprint(human)!=b['human_rows_sha256']:raise ValueError('Human calibration rows changed')
    predictions={name:[] for name in models};checked=0
    for record in result['folds']:
        grouping=record['grouping'];fold=record['fold'];groups=b['folds'][grouping]
        train,_=partition(human,[],grouping,groups,fold,False);held,_=partition(human,[],grouping,groups,fold,True)
        if fingerprint(train)!=record['training_rows_sha256'] or fingerprint(held)!=record['heldout_rows_sha256']:raise ValueError('Outer fold changed')
        target=make_target(train,k);validation=make_target(held,k,target.norms)
        for name,model in models.items():
            part=record['models'][name];folder=fit/f'{grouping}_{fold}'/name
            _,nf=partition(human,model['rows'],grouping,groups,fold,False);_,nv=partition(human,model['rows'],grouping,groups,fold,True)
            selection=training_selection(train,nf,k,grouping,time.monotonic()+600,lambda *args,**kwargs:None)
            if (selection!=read(folder/'selection.json') or sha(folder/'selection.json')!=part['selection_sha256']
                    or fingerprint(nf)!=part['native_training_sha256'] or fingerprint(nv)!=part['native_validation_sha256']):
                raise ValueError('Inner family selection or native source rows changed')
            if part['confidence']!=selection['selected_confidence'] or part['calibration']['confidence']['kind']!=part['confidence']:
                raise ValueError('Selected confidence family changed')
            checked_calibration(part['calibration'],target,nf)
            same_scores(fast_observation.score(validation,make_native(nv,k),part['calibration']),part['validation']);checked+=1
            if grouping=='source':
                n=make_native(nv,k);values=prediction_arrays(n,part['calibration']);valid={int(i):j for j,i in enumerate(n.valid_indices)}
                for i,r in enumerate(nv):
                    index=valid.get(i)
                    predictions[name].append(dict(source_id=r['source_id'],noise_level=r['noise_level'],label=r['label'],
                        correct=r['choice']==r['label'],**{m:None if index is None else float(values[m][index].mean()) for m in ('DT','RT','C')}))
    if checked!=20:raise ValueError('Exactly10 outer folds and two fixed pipelines required')
    aggregate={name:{m:float(np.mean([r['models'][name]['validation'][m] for r in result['folds']])) for m in METRICS} for name in models}
    for name in models:same_scores(aggregate[name],result['aggregate'][name])
    output.mkdir(parents=True);plot(human,predictions,k,output)
    summary=dict(schema='reviewed_fixed_r10_pipeline_observers_v1',status='verified',task=result['task'],fit=str(fit),fit_sha256=sha(fit/'result.json'),
        verified_outer_calibrations=checked,verified_inner_family_screens=checked,aggregate=aggregate,
        candidate_minus_reference=result['candidate_minus_reference'],neural={name:neural_summary(m['rows'],k) for name,m in models.items()},
        source_heldout_predictions=predictions,conditional_internal_validation_only=True,formal_human_fit_acceptance=False,goal_complete=False,
        review_code_sha256=sha(__file__))
    write(output/'comparison.json',summary);return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('fit','human-root','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    from tools.cpu_fit_slots import reserve
    with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=600):r=review(a.fit,a.human_root,a.output)
    print(json.dumps({k:r[k] for k in ('status','task','candidate_minus_reference')}))
