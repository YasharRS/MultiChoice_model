"""Independent raw-bin, numeric/ordered likelihood and source-CV replay."""
import os
for _k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_k]='1'
from pathlib import Path
import argparse,bisect,json,sys,time
import numpy as np
from scipy.special import expit,ndtr
from scipy.optimize._numdiff import approx_derivative
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.synaptic_fulltrain_api import read,bind,sha
from tools.v30_native_behavior_inputs import inputs
from tools.audit_causal_input_confidence import source_folds
from tools.review_mean_confidence_transfer import weights,independent_scales,predict_points,recount
from behavioral.research.ordinal_confidence import kkt
from tools.kaggle_parallel_vision import write_json


def hist(rows,groups,levels):
    w=weights(rows,True);edges=[100*j/levels for j in range(1,levels)];out=np.zeros((len(groups),levels));rep=np.zeros(levels);rw=np.zeros(levels)
    for r,v in zip(rows,w):
        c=float(r['confidence_0_100']);b=bisect.bisect_right(edges,c);g=groups.index((float(r['noise_level']),int(r['true_label_vision'])))
        out[g,b]+=v;rep[b]+=v*c;rw[b]+=v
    if np.any(out.sum(1)<=0):raise ValueError('An original confidence condition is missing')
    out/=out.sum(1)[:,None]
    return out,np.array([rep[b]/rw[b] if rw[b]>0 else (b+.5)*100/levels for b in range(levels)])


def matrix(rows,groups,model):
    ids=[i for i,r in enumerate(rows) if r['choice']>=0];w=weights(rows,False)[ids]
    x=np.array([[np.log1p(rows[i]['gap_hz']),np.log(max(.0001,rows[i]['L_s']))] for i in ids]);x=(x-model['scales']['mean'])/model['scales']['rms']
    mass=np.zeros((len(groups),len(ids)))
    for j,i in enumerate(ids):mass[groups.index((float(rows[i]['noise_level']),int(rows[i]['label']))),j]=w[j]
    if np.any(mass.sum(1)<=0):raise ValueError('No invented confidence for an all-omission group')
    mass/=mass.sum(1)[:,None];return x,mass


def probabilities(rows,groups,model,levels,theta=None):
    x,mass=matrix(rows,groups,model);t=np.array(model['theta'] if theta is None else theta)
    if model['family']=='ordinal_logistic':cdf=expit(t[2:][None,:]-x@t[:2,None])
    else:
        mu=t[0]+t[1]*x[:,0]+t[2]*x[:,1];v=np.array([np.log((j/levels)/(1-j/levels)) for j in range(1,levels)])
        cdf=ndtr((v[None,:]-mu[:,None])/t[-1]) if t[-1]>1e-12 else (mu[:,None]<=v[None,:]).astype(float)
    p=np.diff(np.column_stack((np.zeros(len(x)),cdf,np.ones(len(x)))),axis=1)
    if np.min(p)<-1e-12 or not np.isfinite(p).all():raise ValueError('Invalid confidence probability mass')
    return mass@p


def rps(h,p):
    total=0.
    for target,pred in zip(h,p):
        for actual,frequency in enumerate(target):
            total+=frequency*sum((sum(pred[:j+1])-(1. if actual<=j else 0.))**2 for j in range(len(target)-1))/(len(target)-1)
    return total/len(h)


def raw_means(rows,groups):
    w=weights(rows,True);means=[]
    for noise,label in groups:
        take=[i for i,r in enumerate(rows) if float(r['noise_level'])==noise and int(r['true_label_vision'])==label]
        means.append(sum(float(w[i])*float(rows[i]['confidence_0_100']) for i in take)/sum(float(w[i]) for i in take))
    return np.array(means)


def review(fits,output):
    fits,output=Path(fits).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every independent ordinal review')
    cpu,tick=time.process_time(),time.monotonic();ledger=read(fits/'outer_ledger.json');reg=read(ledger['registration']['path'])
    if ledger['status']!='all_attempts_terminal' or ledger['error'] or bind(ledger['registration']['path'])!=ledger['registration']:
        raise ValueError('Actual terminal fits and immutable registration required')
    for n,h in reg['source_sha256'].items():
        if sha(ROOT/n)!=h:raise ValueError('Registered confidence source changed')
    _,banks,cells,paths,contexts=inputs(reg['original_policy']['path'],reg['closed_bank_root']);verified={};attempts=0
    for task,saved in ledger['tasks'].items():
        context=contexts[task];rr=context['train'];nn=paths[saved['cell']];split=source_folds(nn);records=[]
        for f in saved['folds']:
            if bind(f['result']['path'])!=f['result']:raise ValueError('Saved fold bytes changed')
            tr=[r for r in rr if split[r['source_id']]!=f['fold']];te=[r for r in rr if split[r['source_id']]==f['fold']]
            nr=[r for r in nn if split[r['source_id']]!=f['fold']];ne=[r for r in nn if split[r['source_id']]==f['fold']]
            if set(f['train_sources'])&set(f['test_sources']) or set(f['train_sources'])!={r['source_id'] for r in tr} or set(f['test_sources'])!={r['source_id'] for r in te}:
                raise ValueError('A held source entered training')
            groups=[tuple(g) for g in f['group_order']];models=f['models'];checked={}
            actual_means=raw_means(te,groups);TRAIN_means=raw_means(tr,groups)
            np.testing.assert_allclose(actual_means,f['observed_raw_means'],rtol=0,atol=1e-10)
            for name in ('numeric','3','5'):
                entry=models[name]
                if entry['status']!='valid':checked[name]=dict(status='invalid_no_valid_score');continue
                spec=entry['model']
                if bind(spec['path'])!=spec:raise ValueError('Fitted confidence bytes changed')
                m=read(spec['path']);s=independent_scales(nr)
                for key in ('mean','rms'):np.testing.assert_allclose(m['scales'][key],s[key],rtol=0,atol=1e-12)
                if name=='numeric':
                    for filename in ('numeric_M0.json','numeric_M1.json'):
                        current=read(Path(f['result']['path']).parent/filename);accepted=[]
                        bounds=np.array([[-10,10],[0,5],[0,3]] if current['family']=='M0' else [[-10,10],[0,5],[-5,0],[0,3]])
                        for a in current['attempts']:
                            if a.get('theta') is None:continue
                            theta=np.array(a['theta'])
                            value=recount(tr,nr,dict(current,theta=a['theta']))['mean_absolute_error_points']/context['fold']['norms']['C']
                            np.testing.assert_allclose(value,a['objective'],rtol=0,atol=1e-9)
                            start=recount(tr,nr,dict(current,theta=a['initial_theta']))['mean_absolute_error_points']/context['fold']['norms']['C']
                            good=bool(a['solver_success'] and value<=start+1e-8 and np.isfinite(theta).all() and np.all(theta>=bounds[:,0]-1e-12) and np.all(theta<=bounds[:,1]+1e-12))
                            if good!=(a['status']=='converged'):raise ValueError('Invalid numeric attempt assigned a score')
                            if good:accepted.append(a)
                        best=min(accepted,key=lambda a:(a['objective'],a['start'])) if accepted else None
                        if best is not None and (best['start']!=current['selected_start'] or best['theta']!=current['theta']):raise ValueError('Numeric attempt selection changed')
                    score=recount(te,ne,m)
                    if score['missing_groups']:raise ValueError('Incomplete numeric test support')
                    np.testing.assert_allclose(score['mean_absolute_error_points'],entry['C_mean_MAE'],rtol=0,atol=1e-9)
                    checked[name]=dict(status='verified',C_mean_MAE=score['mean_absolute_error_points']);continue
                levels=int(name);target,reps=hist(tr,groups,levels)
                np.testing.assert_allclose(m['representatives'],reps,rtol=0,atol=1e-10)
                if m['latent_intercept']!=0. or m['latent_noise_scale']!=1.:raise ValueError('Ordinal location/scale unidentified')
                bounds=np.array([[0,5],[-5,0]]+[[-10,10]]*(levels-1));accepted=[]
                def loss(t):return -float(np.mean(np.sum(target*np.log(probabilities(nr,groups,m,levels,t)+1e-12),axis=1)))+.005*float(np.sum(np.asarray(t)[:2]**2))
                for a in m['attempts']:
                    attempts+=1
                    if a.get('theta') is None:continue
                    t=np.array(a['theta']);v=loss(t);start=loss(np.array(a['initial_theta']));grad=approx_derivative(loss,t,method='3-point').ravel();res=kkt(t,grad,bounds)
                    np.testing.assert_allclose([v,start],[a['loss'],a['initial_loss']],rtol=0,atol=1e-9)
                    good=bool(a['solver_success'] and np.isfinite(t).all() and v<=start+1e-10 and np.min(np.diff(t[2:]))>=1e-4-1e-9
                        and np.all(t>=bounds[:,0]-1e-9) and np.all(t<=bounds[:,1]+1e-9) and res<=1e-4)
                    if good!=(a['status']=='converged'):raise ValueError('Independent finite-difference ordinal KKT guard differs')
                    if good:accepted.append(a)
                best=min(accepted,key=lambda a:(a['loss'],a['start']))
                if best['start']!=m['selected_start']:raise ValueError('Ordinal start selection changed')
                h,_=hist(te,groups,levels);p=probabilities(ne,groups,m,levels);mean=p@reps
                np.testing.assert_allclose(p,entry['predicted_probabilities'],rtol=0,atol=1e-9)
                np.testing.assert_allclose(mean,entry['predicted_raw_means'],rtol=0,atol=1e-9)
                error=float(np.mean(abs(mean-np.array(f['observed_raw_means']))));score=rps(h,p)
                np.testing.assert_allclose([error,score],[entry['C_mean_MAE'],entry['RPS']],rtol=0,atol=1e-9)
                numeric_model=read(models['numeric']['model']['path']);np.testing.assert_allclose(rps(h,probabilities(ne,groups,numeric_model,levels)),entry['numeric_RPS_same_bins'],rtol=0,atol=1e-9)
                noise_prob=np.array([target[[i for i,g in enumerate(groups) if g[0]==noise]].mean(0) for noise,label in groups])
                noise_means=np.array([TRAIN_means[[i for i,g in enumerate(groups) if g[0]==noise]].mean() for noise,label in groups])
                np.testing.assert_allclose([rps(h,noise_prob),np.mean(abs(noise_means-actual_means))],
                    [entry['noimage_RPS'],entry['noimage_numeric_C_mean_MAE']],rtol=0,atol=1e-9)
                checked[name]=dict(status='verified',C_mean_MAE=error,RPS=score,numeric_RPS_same_bins=entry['numeric_RPS_same_bins'])
            records.append(checked)
        summary={}
        for name in ('numeric','3','5'):
            if any(r[name]['status']!='verified' for r in records):summary[name]=dict(status='invalid_incomplete_CV');continue
            v=dict(saved['summary'][name]);np.testing.assert_allclose(v['C_mean_MAE'],np.mean([r[name]['C_mean_MAE'] for r in records]),rtol=0,atol=1e-9)
            if name!='numeric':
                gain=1-v['C_mean_MAE']/saved['summary']['numeric']['C_mean_MAE'];qual=bool(gain>=.05 and v['RPS']<=v['numeric_RPS_same_bins']+1e-12 and sum(r[name]['C_mean_MAE']<r['numeric']['C_mean_MAE'] for r in records)>=3)
                if qual!=v['eligible_for_future_outer_context_test']:raise ValueError('Predeclared confidence gate changed')
            summary[name]=v
        verified[task]=summary
    result=dict(schema='independent_numeric_three_five_confidence_TRAIN_review_v30',status='verified',producer=bind(fits/'outer_ledger.json'),registration=ledger['registration'],
        summary=verified,ordinal_attempts_independently_replayed=attempts,inner_source_separation_verified=True,
        actual_raw_confidence_unchanged=True,numeric_M1_loss_normalizer='Fixed original source0 protocol Cnorm; positive multiplier only, never an input feature or held-score scale. RawCMAE used for CVcomparison.',
        noise_only_RPS_and_raw_means_independently_verified=True,no_final_model_promotion=True,no_neural_choice_or_DT_RT_improvement_claim=True,review_source=bind(__file__),
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,human_fit_accepted=False,goal_complete=False)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('fits','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();r=review(a.fits,a.output);print(json.dumps(dict(status=r['status'],summary=r['summary'])))
