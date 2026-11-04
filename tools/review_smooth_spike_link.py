"""Independent TRAIN-only replay for the new activity-gated positive link.

Rebuild targets/partitions from original metadata-filtered human rows. Recompute
the objective, derivative, all controls, selection and scale without fitting.
"""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_n]='1'
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.special import expit
from tools.fit_smooth_spike_link import inputs,REG,ALPHAS
from tools.review_human_spike_bridge import probabilities,metrics
from tools.log_gain_native_api import read,bind
from tools.kaggle_parallel_vision import write_json


def raw_evidence(x,w):
    z=np.einsum('ntf,fk->ntk',x,w,optimize=True)
    amplitude=np.sqrt(np.einsum('ntf,ntf->nt',x,x,optimize=True))
    return amplitude[...,None]*np.logaddexp(0.,z)


def objective(w,phi,counts,prior,alpha,lengths):
    ids=np.flatnonzero(counts.sum(1)>0);x=np.asarray(phi[ids],float);c=counts[ids]/counts.sum()
    z=np.einsum('ntf,fk->ntk',x,w,optimize=True)
    amp=np.sqrt(np.einsum('ntf,ntf->nt',x,x,optimize=True))
    s=np.einsum('ntk,nt,t->nk',np.logaddexp(0.,z),amp,lengths,optimize=True)
    denominator=s.sum(1)+4e-9
    ce=-float(np.sum(c*(np.log(s+1e-9)-np.log(denominator[:,None]))))
    ds=c.sum(1)[:,None]/denominator[:,None]-c/(s+1e-9)
    derivative=np.einsum('ntf,ntk,nk,nt,t->fk',x,expit(z),ds,amp,lengths,optimize=True)+2*alpha*(w-prior)
    return ce+alpha*float(np.sum((w-prior)**2)),float(abs(derivative).max()),ce


def CE(e,c,dt):
    take=c.sum(1)>0;s=np.einsum('ntk,t->nk',e[take],dt,optimize=True)
    return -float(np.sum(c[take]*(np.log(s+1e-9)-np.log(s.sum(1,keepdims=True)+4e-9)))/c.sum())


def close(a,b):np.testing.assert_allclose(a,b,rtol=1e-9,atol=1e-10)


def review(fits,output):
    fits,output=Path(fits).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every independent review')
    cpu,tick=time.process_time(),time.monotonic();reg,f,ctx,full,tr,va=inputs();saved=read(fits/'result.json')
    if saved['registration']!=bind(REG):raise ValueError('Prospective scope mismatch')
    x=np.load(f['phi']['path'],mmap_mode='r',allow_pickle=False);clean=np.load(f['clean_phi']['path'],mmap_mode='r',allow_pickle=False)
    prior=np.load(f['prior']['path'],allow_pickle=False);dt=np.array(f['lengths_s']);samples=f['samples']
    levels=np.array([s['noise_level'] for s in samples]);baseline=probabilities(np.maximum(x@prior,0.),dt)
    controls=raw_evidence(x,prior);errors={a:[] for a in ALPHAS};records=[]
    if len(saved['attempts'])!=9:raise ValueError('All nine preregistered inner attempts must be retained')
    for r in saved['attempts']:
        w=np.load(r['weights']['path'],allow_pickle=False)
        if bind(r['weights']['path'])!=r['weights']:raise ValueError('Saved attempt weights changed')
        i,a=r['inner'],r['alpha'];v,g,_=objective(w,x,tr[i],prior,a,dt);initial,_,_=objective(prior,x,tr[i],prior,a,dt)
        close([v,g,initial],[r['loss'],r['gradient_inf'],r['initial_loss']])
        valid=bool(r['solver_success'] and np.isfinite(w).all() and np.isfinite(v) and v<=initial+1e-12 and g<=1e-4)
        if valid!=(r['status']=='converged'):raise ValueError('Unchanged numerical acceptance mismatch')
        if valid:
            e=raw_evidence(x,w);loss=CE(e,va[i],dt);new=metrics(va[i],probabilities(e,dt),samples);old=metrics(va[i],baseline,samples)
            close(loss,r['validation_CE']);close(CE(controls,va[i],dt),r['untrained_link_CE'])
            for name,d in [('diagnostic',new),('baseline',old)]:
                for key in ('choice_jsd','accuracy_mae','argmax_balanced_accuracy','recall','human_matrix','model_matrix'):close(d[key],r[name][key])
            noimage=np.zeros((len(x),1,4))
            for level in sorted(set(levels)):
                at=levels==level;p=tr[i,at].sum(0);noimage[at,0]=p/p.sum()
            close(CE(noimage,va[i],np.array([1.])),r['noimage_CE']);errors[a].append(loss)
        elif any(n in r for n in ('validation_CE','diagnostic','baseline')):raise ValueError('Invalidfit exposes a validscore')
        records.append(dict(inner=i,alpha=a,status='verified_valid' if valid else 'verified_invalid_preserved',loss=v,gradient_inf=g))
    eligible={a:float(np.mean(v)) for a,v in errors.items() if len(v)==3}
    if {float(a):v for a,v in saved['eligible_alphas'].items()}!=eligible:
        for a,v in eligible.items():close(v,saved['eligible_alphas'][str(a)])
        if set(map(float,saved['eligible_alphas']))!=set(eligible):raise ValueError('Eligible regularizers changed')
    qualified=False;finalproof=None
    if eligible:
        best=min(eligible.values());chosen=max(a for a,v in eligible.items() if v<=best+1e-12)
        if chosen!=saved['selected_alpha']:raise ValueError('Own-innerTRAIN regularizer selection changed')
        w=np.load(saved['final_weights']['path'],allow_pickle=False)
        if bind(saved['final_weights']['path'])!=saved['final_weights']:raise ValueError('Final head changed')
        v,g,_=objective(w,x,full,prior,chosen,dt);initial,_,_=objective(prior,x,full,prior,chosen,dt);r=saved['final_attempt']
        close([v,g,initial],[r['loss'],r['gradient_inf'],r['initial_loss']])
        valid=bool(r['solver_success'] and np.isfinite(w).all() and np.isfinite(v) and v<=initial+1e-12 and g<=1e-4)
        if valid!=(r['status']=='converged'):raise ValueError('Final numerical status changed')
        if valid:
            ec=raw_evidence(clean,w);ids=np.flatnonzero(full.sum(1)>0);et=raw_evidence(x[ids],w)
            maximum=float(max(ec.max(),et.max())*40*f['native_gain']/f['baseline_scale95']*.0001)
            close(maximum,saved['maximum_ownTRAIN_Poisson_step_probability']);close(np.quantile(ec[ec>0],.95),saved['clean_visual_TRAIN_positive_evidence_q95_diagnostic_only'])
            if saved['actual_native_q95_unchanged']!=f['baseline_scale95']:raise ValueError('Native scale was secretly refit')
            with np.load(saved['ownTRAIN_evidence']['path'],allow_pickle=False) as z:close(et,z['evidence']);np.testing.assert_array_equal(ids,z['indices'])
            rr=[r for r in saved['attempts'] if r['alpha']==chosen and r['status']=='converged']
            old=np.mean([[r['baseline'][k] for k in ('choice_jsd','accuracy_mae')] for r in rr],axis=0)
            new=np.mean([[r['diagnostic'][k] for k in ('choice_jsd','accuracy_mae')] for r in rr],axis=0)
            gains=1-new/old
            qualified=bool(min(gains)>=-1e-12 and np.mean(gains)>=.05 and all(r['diagnostic']['choice_jsd']<r['baseline']['choice_jsd'] for r in rr)
                and all(r['diagnostic']['argmax_balanced_accuracy']>.25 and min(r['diagnostic']['recall'])>0 for r in rr)
                and np.mean([r['validation_CE'] for r in rr])<=.95*min(np.mean([r['noimage_CE'] for r in rr]),np.mean([r['untrained_link_CE'] for r in rr]))
                and np.isfinite(maximum) and 0<=maximum<=1)
            zero=raw_evidence(np.zeros((1,30,256)),w)
            if np.any(zero):raise ValueError('Zero evidence creates input')
            changed=np.array(x[:2],copy=True);changed[:,15:]+=1.;a,b=raw_evidence(x[:2],w),raw_evidence(changed,w)
            np.testing.assert_array_equal(a[:,:15],b[:,:15])
            finalproof=dict(status='verified_valid',loss=v,gradient_inf=g,CPU_diagnostic_relative_gains=gains.tolist(),maximum_step_probability=maximum,zero_exact=True,causality_checked=True)
        else:finalproof=dict(status='verified_invalid_preserved',loss=v,gradient_inf=g)
    if qualified!=saved['CPU_proposal_gate_qualified']:raise ValueError('Prospective proposal qualification changed')
    result=dict(schema='independent_smooth_spike_link_ownTRAIN_review_v30',status='verified',recorded_at=datetime.now(timezone.utc).isoformat(),
        registration=bind(REG),producer=bind(fits/'result.json'),inner_attempts=records,final=finalproof,CPU_proposal_gate_qualified=qualified,
        original_ownTRAIN_rows=11200,original_ownTRAIN_sources=112,held_outcomes_read=False,new_neural_paths=0,new_parameter_fits=0,
        native_Wang_improvement_established=False,protected_best_replaced=False,human_fit_accepted=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fits',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=review(a.fits,a.output);print(json.dumps(dict(status=r['status'],proposal_qualified=r['CPU_proposal_gate_qualified'])))
