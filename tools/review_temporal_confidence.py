"""Reconstruct nested confidence regressions and compare TRAIN-only nulls.

Checks the completed exploratory diagnostic, not a full generative human fit.
Uses an augmented weighted least-squares solve rather than the producer's
normal equations. No new neural trials, candidate search or promotion.
"""
from pathlib import Path
import argparse,json,os,sys
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.special import logit,expit
from behavioral.pilot.common import read,write,sha,fingerprint
from behavioral.pilot.cohort import load_rows
from behavioral.research.study import folds
from tools.audit_temporal_confidence import extract,image_targets,metrics,FAMILIES,LAMBDAS


def independent_fit(x,y,w,columns,alpha):
    a=x[:,columns];w=w/w.sum();mean=(w[:,None]*a).sum(axis=0)
    sd=np.maximum(np.sqrt((w[:,None]*(a-mean)**2).sum(axis=0)),1e-8)
    design=np.column_stack([np.ones(len(a)),(a-mean)/sd]);target=logit(np.clip(y/100.,.005,.995))
    penalty=np.eye(design.shape[1])*np.sqrt(alpha);penalty[0,0]=0
    augmented=np.vstack([design*np.sqrt(w[:,None]),penalty]);rhs=np.r_[target*np.sqrt(w),np.zeros(design.shape[1])]
    coefficients=np.linalg.lstsq(augmented,rhs,rcond=None)[0]
    return mean,sd,coefficients


def pred(x,columns,model):
    mean,sd,coefficients=model
    return 100*expit(np.column_stack([np.ones(len(x)),(x[:,columns]-mean)/sd])@coefficients)


def review(source,human_root,output):
    source,human_root,output=map(Path,(source,human_root,output))
    if output.exists():raise FileExistsError('Keep independent confidence review immutable')
    r=read(source);old=read(r['prior_fit']);task=r['task']
    if (r['status']!='complete_diagnostic' or sha(r['prior_fit'])!=r['prior_fit_sha256'] or r['code_sha256']!=sha(ROOT/'tools/audit_temporal_confidence.py')
            or sha(r['bank'])!=r['bank_sha256'] or sha(human_root/'trials.csv')!=r['human_trials_sha256']
            or len(r['folds'])!=30):raise ValueError('Incomplete or changed diagnostic bindings')
    bank,features,activity=extract(r['bank'])
    if activity!=r['native_activity_bindings']:raise ValueError('Exact native activity files changed')
    human_all=load_rows(human_root,task);checked=0;nulls=[];audited=[]
    for row in r['folds']:
        grouping,fold,family=row['grouping'],row['fold'],row['family'];field='source_id' if grouping=='source' else 'subject_id'
        prior=next(f for f in old['folds'] if f['grouping']==grouping and f['fold']==fold)
        if row['view']!=prior['models']['selected']['view']:raise ValueError('Prior nested decision selection changed')
        xmap=features[row['view']];mapping=old['binding']['folds'][grouping]
        human=[h for h in human_all if (h['source_id'],float(h['noise_level'])) in xmap]
        train=[h for h in human if mapping[h[field]]!=fold];held=[h for h in human if mapping[h[field]]==fold]
        if row['training_sha256']!=fingerprint(train) or row['heldout_sha256']!=fingerprint(held):raise ValueError('Human fold identities changed')
        inner=folds(train,grouping,n=3);columns=FAMILIES[family];scores=[]
        for alpha in LAMBDAS:
            values=[]
            for f in range(3):
                tr=[h for h in train if inner[h[field]]!=f];va=[h for h in train if inner[h[field]]==f]
                _,a,b,w=image_targets(tr,xmap);_,c,d,q=image_targets(va,xmap)
                model=independent_fit(a,b,w,columns,alpha);values.append(float(q@abs(pred(c,columns,model)-d)))
            scores.append(dict(alpha=alpha,MAE=float(np.mean(values))));checked+=3
        for a,b in zip(scores,row['inner_scores']):np.testing.assert_allclose(a['MAE'],b['MAE'],rtol=1e-10,atol=1e-10)
        alpha=min(scores,key=lambda x:(x['MAE'],-x['alpha']))['alpha']
        if alpha!=row['model']['alpha']:raise ValueError('Ridge alpha was not selected by inner training folds')
        _,tx,ty,tw=image_targets(train,xmap);keys,vx,vy,vw=image_targets(held,xmap)
        model=independent_fit(tx,ty,tw,columns,alpha);yp=pred(vx,columns,model)
        np.testing.assert_allclose(model[0],row['model']['mean'],atol=1e-12,rtol=1e-12)
        np.testing.assert_allclose(model[1],row['model']['sd'],atol=1e-12,rtol=1e-12)
        np.testing.assert_allclose(model[2],row['model']['coefficients'],atol=1e-8,rtol=1e-8)
        np.testing.assert_allclose(yp,[p['model_mean'] for p in row['predictions']],atol=1e-8,rtol=1e-8)
        # Predictions are independently checked above. Reuse their original
        # floats for rank statistics, which are discontinuous at exact ties.
        actual=metrics(held,keys,vy,np.array([p['model_mean'] for p in row['predictions']]),vw)
        for key,val in actual.items():
            if val is None:
                if row['metrics'][key] is not None:raise ValueError('Undefined correlation acquired a valid score')
            else:np.testing.assert_allclose(val,row['metrics'][key],atol=1e-10,rtol=1e-10)
        audited.append(dict(grouping=grouping,fold=fold,family=family,metrics=actual))
        if family=='gap_only':
            trkeys,_,target,w=image_targets(train,xmap)
            levels=sorted({key[1] for key in trkeys});noise_means={level:float(np.average([y for key,y in zip(trkeys,target) if key[1]==level],weights=[q for key,q in zip(trkeys,w) if key[1]==level])) for level in levels}
            constant=np.full(len(keys),float(w@target));by_noise=np.array([noise_means[key[1]] for key in keys])
            nulls.append(dict(grouping=grouping,fold=fold,constant=metrics(held,keys,vy,constant,vw),noise_only=metrics(held,keys,vy,by_noise,vw),
                fitted_noise_means=noise_means,training_only=True))
    aggregates={}
    for grouping in ('source','subject'):
        aggregates[grouping]={}
        for kind in ('constant','noise_only'):
            values=[n[kind] for n in nulls if n['grouping']==grouping]
            aggregates[grouping][kind]={key:float(np.mean([v[key] for v in values if v[key] is not None])) if any(v[key] is not None for v in values) else None for key in values[0]}
    result=dict(schema='verified_temporal_confidence_diagnostic_v1',status='verified',task=task,source=str(source.resolve()),source_sha256=sha(source),code_sha256=sha(__file__),
        reconstructed_inner_regressions=checked,reconstructed_outer_regressions=len(audited),native_activity_files=len(activity),
        regression_algorithm='Independent augmented weighted least squares; producer uses normal equations',folds=audited,nulls=nulls,null_aggregate=aggregates,model_aggregate=r['aggregate'],
        interpretation='Exploratory mean-confidence diagnosis only. Nulls use outer TRAIN people/images. Source and subject CV are separate. Does not establish distributional confidence fit, neural repeats, or improved choices/times.',goal_complete=False)
    output.mkdir(parents=True);write(output/'verification.json',result);plot(result,output);return result


def plot(r,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none'})
    names=['Constant','Noise only','Gap','Gap + time','Gap + time\n+ continuation'];colors=['#999','#c7863a','#397ca4','#40755a','#66559b']
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    for ax,grouping in zip(axes,('source','subject')):
        rows=[r['null_aggregate'][grouping][key] for key in ('constant','noise_only')]+[r['model_aggregate'][grouping][key] for key in FAMILIES]
        ax.bar(range(5),[s['MAE_0_100'] for s in rows],color=colors)
        ax.set(xticks=range(5),xticklabels=names,ylabel='Held-out mean-confidence MAE (0–100)',title='Held-out '+('source images' if grouping=='source' else 'people'))
        ax.tick_params(axis='x',labelsize=8);ax.set_ylim(bottom=0);ax.grid(axis='y',alpha=.2)
        for i,value in enumerate(rows):ax.text(i,value['MAE_0_100']+.2,f"{value['MAE_0_100']:.2f}",ha='center',fontsize=9)
    fig.suptitle(r['task']+' | does saved Wang activity explain human confidence?')
    fig.supxlabel('Five outer folds per grouping; three inner folds select regularization. Same unique-choice images across all predictors.\nConditional R1 subset diagnostic: pooled confidence means, not confidence distributions or full human-fit acceptance.',fontsize=9)
    for ext in ('png','svg'):fig.savefig(output/('confidence_diagnostic.'+ext),dpi=170)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','human-root','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=review(a.source,a.human_root,a.output)
    print(json.dumps(dict(task=r['task'],status=r['status'],nulls=r['null_aggregate'],goal_complete=False)))
