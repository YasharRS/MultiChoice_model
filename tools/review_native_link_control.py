"""Independent TRAIN-only replay of the conditional native-choice surrogate.

No optimizer, held human targets, new native paths or observer calibration.
Reuse the byte-exact earlier feature/target audit; independently reconstruct
the neural table, balancing, scalar optimality and each accepted head loss.
"""
from __future__ import annotations
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[name]='1'
import argparse,json,sys,time
from collections import Counter,defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.special import logsumexp
from behavioral.pilot.common import read,sha
from behavioral.research.case_locked_readout import require_row_policy
from tools.review_human_spike_bridge import binding,metrics,average,normal_equations
from tools.fit_pooled_observation import read_native
from tools.kaggle_parallel_vision import write_json


def bound(spec):
    if binding(spec['path'])!=spec:raise ValueError('An audited input changed: '+spec['path'])
    return read(spec['path'])


def reconstruct_table(reg,f):
    baseline=bound(reg['neural_reference']);compression=bound(reg['neural_compression'])
    ref=next(c for c in baseline['jobs'] if c['task']=='4class')
    assert baseline['status']==compression['status']=='verified'
    assert ref['snn_case_identity']==f['case_identity']
    assert ref['locked_candidate']['mapping_sha256']==f['fixed_visual_mapping']['sha256']
    items=[ref]+[c for c in compression['candidates'] if c['task']=='4class']
    assert len(items)==4
    arrays=defaultdict(list);paths=set();proof=[]
    for condition,item in enumerate(items):
        rows=read_native(item['endpoint_path']);assert sha(item['endpoint_path'])==item['endpoint_sha256']
        seen=Counter()
        for r in rows:
            i=r['index'];s=f['samples'][i];p=r['physical_native_path']
            key=tuple(p[k] for k in ('ref','version','batch','slot','seed'))
            assert key not in paths;paths.add(key)
            assert (s['label'],s['source_id'],s['noise_level'])==(r['label'],r['source_id'],r['noise_level'])
            assert r['native_seed']==2026110201
            assert r['setting']['circuit']==ref['locked_candidate']['circuit']
            assert r['setting']['window_ms']==1000. and r['setting']['gain']==8.
            require_row_policy(r,ref['decision_readout'])
            if condition:assert item['readout_eligible'] and item['candidate']['mapping_sha256']==f['fixed_visual_mapping']['sha256']
            seen[i,r['repeat']]+=1
            arrays['rates'].append(r['input_mean_hz']);arrays['choices'].append(r['choice'])
            arrays['sample_index'].append(i);arrays['condition'].append(condition)
        assert seen==Counter({(i,j):1 for i in range(720) for j in range(10 if condition==0 else 1)})
        proof.append(dict(condition=condition,paths=len(rows),unique_choices=sum(r['choice']>=0 for r in rows),endpoint_sha256=item['endpoint_sha256']))
    return {k:np.asarray(v) for k,v in arrays.items()},proof


def subset(data,allowed,samples):
    keep=[i for i in range(len(data['choices'])) if allowed[int(data['sample_index'][i])]
        and data['choices'][i]>=0 and sum(data['rates'][i])>0]
    repeated=Counter();members=defaultdict(set);groups=defaultdict(set)
    for i in keep:
        at=int(data['sample_index'][i]);s=samples[at];case=int(data['condition'][i]);group=(case,s['label'],s['noise_level'])
        repeated[case,at]+=1;members[group].add(at);groups[case].add(group)
    weights=[]
    for i in keep:
        at=int(data['sample_index'][i]);s=samples[at];case=int(data['condition'][i]);group=(case,s['label'],s['noise_level'])
        weights.append(1/len(groups)/len(groups[case])/len(members[group])/repeated[case,at])
    w=np.asarray(weights);assert np.isclose(w.sum(),1)
    rates=data['rates'][keep];q=(rates+1e-9)/(rates.sum(1,keepdims=True)+4e-9)
    return q,data['choices'][keep].astype(int),w


def conditional_loss(q,y,w,t):
    logits=t*q;logp=logits-logsumexp(logits,axis=1)[:,None];p=np.exp(logp)
    return float(-np.sum(w*logp[np.arange(len(y)),y])),float(np.sum(w*((p*q).sum(1)-q[np.arange(len(y)),y])))


def verify_temperature(record,data,allowed,samples,validation=None):
    q,y,w=subset(data,allowed,samples);t=record['temperature'];assert 0<t<=64
    value,gradient=conditional_loss(q,y,w,t)
    first,_=conditional_loss(q,y,w,1.);uniform,_=conditional_loss(q,y,w,0.)
    np.testing.assert_allclose([value,gradient,first,uniform],
        [record['conditional_native_crossentropy'],record['derivative'],record['temperature1_crossentropy'],record['uniform_crossentropy']],atol=1e-10,rtol=1e-9)
    assert record['status']=='converged' and record['KKT_verified'] and value<=min(first,uniform)+1e-12
    assert gradient<=1e-8 if t==64 else abs(gradient)<=1e-8
    result=dict(temperature=t,neural_conditional_CE=value,gradient=gradient,valid_neural_choices=len(y))
    if validation is not None:
        q,y,w=subset(data,validation,samples);loss,_=conditional_loss(q,y,w,t)
        logp=t*q-logsumexp(t*q,axis=1,keepdims=True)
        # The frozen producer floored diagnostic probabilities at 1e-9.
        # Replay that number, but apply the registered CE gate to the stricter
        # exact log-softmax loss as well. No head or scalar is refitted.
        clipped=-float(np.sum(w*np.maximum(logp[np.arange(len(y)),y],np.log(1e-9))))
        ratio=-float(np.sum(w*np.log(np.maximum(q[np.arange(len(y)),y],1e-9))))
        np.testing.assert_allclose([clipped,ratio],[record['held_neural_link_nll'],record['held_neural_ratio_nll']],atol=1e-10,rtol=1e-9)
        result.update(inner_neural_validation_CE=loss,producer_floored_CE=clipped,
            numerical_floor_difference=loss-clipped,old_ratio_CE=ratio)
    return result


def objective(w,phi,counts,prior,lengths,t):
    ids=np.flatnonzero(counts.sum(1)>0);x=np.asarray(phi[ids]);c=counts[ids]/counts.sum()
    raw=np.einsum('ntf,fk->ntk',x,w,optimize=True);strength=np.einsum('ntk,t->nk',np.maximum(raw,0),lengths)
    d=strength.sum(1)+4e-9;q=(strength+1e-9)/d[:,None]
    logits=t*q;logp=logits-logsumexp(logits,axis=1)[:,None];p=np.exp(logp)
    first=t*(c.sum(1)[:,None]*p-c)
    derivative=(first-np.einsum('nk,nk->n',first,q)[:,None])/d[:,None]
    delta=w-prior;gradient=np.einsum('ntf,ntk,nk,t->fk',x,raw>0,derivative,lengths,optimize=True)+.02*delta
    value=-float(np.sum(c*logp))+.01*float(np.sum(delta*delta))
    return value,float(np.abs(gradient).max())


def verify_fit(record,w,warm,phi,counts,prior,lengths,t):
    value,g=objective(w,phi,counts,prior,lengths,t);start,_=objective(warm,phi,counts,prior,lengths,t)
    assert record['status']=='converged' and record['solver_success'] and np.isfinite(w).all()
    np.testing.assert_allclose([value,g,start],[record['loss'],record['gradient_inf'],record['initial_loss']],rtol=1e-8,atol=1e-10)
    assert value<=start+1e-12 and g<=1e-4
    return dict(loss=value,initial_loss=start,gradient_inf=g)


def predictions(e,lengths,t):
    s=np.sum(e*np.asarray(lengths)[None,:,None],axis=1);q=(s+1e-9)/(s.sum(1,keepdims=True)+4e-9)
    logits=t*q;pred=np.exp(logits-logsumexp(logits,axis=1,keepdims=True));result=np.zeros((len(e),6))
    for i,row in enumerate(s):
        if row.sum()==0:result[i,5]=1
        elif np.sum(row==row.max())>1:result[i,4]=1
        else:result[i,:4]=pred[i]
    return result


def review(fitted,output,review_repair):
    tick=time.monotonic();cpu=time.process_time();fitted,output=Path(fitted).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Never overwrite an independent review')
    output.mkdir(parents=True);result=read(fitted/'result.json');reg=bound(result['registration'])
    repair=read(review_repair)
    assert repair['fitted_result']==binding(fitted/'result.json')
    assert repair['repaired_reviewer_sha256']==sha(__file__)
    bound(repair['failed_review']);assert binding(repair['failed_review_source']['path'])==repair['failed_review_source']
    assert result['status']=='source_TRAIN_screen_complete'
    for key,digest in reg['source_sha256'].items():assert sha(ROOT/key)==digest
    previous=bound(reg['prior_review']);plan=bound(reg['feature_plan']);f=plan['features']
    assert previous['status']=='verified'
    assert next(x for x in previous['source_checks'] if x['task']=='4class')['likelihood_plan']==reg['feature_plan']
    assert bound(previous['prior_feature_target_review'])['status']=='verified'
    phi=np.load(f['phi']['path'],mmap_mode='r');clean=np.load(f['clean_phi']['path'],mmap_mode='r');prior=np.load(f['prior']['path'])
    for key in ('phi','clean_phi','prior','fixed_visual_mapping','spike_cache_proof'):assert binding(f[key]['path'])==f[key]
    assert binding(reg['neural_table']['path'])==reg['neural_table'];bound(reg['neural_table_provenance'])
    data,neural_proof=reconstruct_table(reg,f)
    with np.load(reg['neural_table']['path']) as z:
        for key in data:np.testing.assert_array_equal(data[key],z[key])
    assert sorted(c['name'] for c in result['contexts'])==[f'source_{i}' for i in range(5)]
    lengths=np.asarray(f['lengths_s']);visual=np.maximum(phi@prior,0);contexts=[];fit_checks=0;temperature_checks=0
    for ctx in result['contexts']:
        cp=next(c for c in plan['contexts'] if c['name']==ctx['name']);assert cp['grouping']=='source'
        assert ctx['train_signature']==cp['train_signature'] and ctx['alpha']==.01
        for key in ('targets','warm_model'):assert binding(cp[key]['path'])==cp[key]
        with np.load(cp['targets']['path']) as z:full,tr,va=z['full'],z['inner_train'],z['inner_valid']
        with np.load(cp['warm_model']['path']) as z:warms=z['inner_weights'][:,2]
        new_scores=[];old_scores=[];head_checks=[];temps=[]
        for i in range(3):
            assert not np.any((tr[i].sum(1)>0)&(va[i].sum(1)>0))
            np.testing.assert_array_equal(tr[i].sum(1)+va[i].sum(1)>0,full.sum(1)>0)
            temps.append(verify_temperature(ctx['temperatures'][i],data,tr[i].sum(1)>0,f['samples'],va[i].sum(1)>0));temperature_checks+=1
            rec=ctx['attempts'][i];assert rec['inner_fold']==i and rec['alpha']==.01 and rec['weights_valid']
            assert binding(rec['weights']['path'])==rec['weights'];w=np.load(rec['weights']['path'])
            normal_equations(phi[:,np.array([5,10,15,20,25,30])-1],tr[i],prior,warms[i],.01)
            t=ctx['temperatures'][i]['temperature'];head_checks.append(verify_fit(rec,w,warms[i],phi,tr[i],prior,lengths,t));fit_checks+=1
            new_scores.append(metrics(va[i],predictions(np.maximum(phi@w,0),lengths,t),f['samples']))
            old_scores.append(metrics(va[i],predictions(visual,lengths,t),f['samples']))
        assert np.mean([x['inner_neural_validation_CE']-x['old_ratio_CE'] for x in temps])< -1e-9
        assert binding(ctx['model']['path'])==ctx['model'] and binding(ctx['evidence']['path'])==ctx['evidence']
        with np.load(ctx['model']['path']) as z:w,warm=z['weights'],z['final_warm_weights']
        normal_equations(phi[:,np.array([5,10,15,20,25,30])-1],full,prior,warm,.01)
        final_temperature=verify_temperature(ctx['final_temperature'],data,full.sum(1)>0,f['samples']);temperature_checks+=1
        head_checks.append(verify_fit(ctx['final_attempt'],w,warm,phi,full,prior,lengths,final_temperature['temperature']));fit_checks+=1
        e=np.maximum(phi@w,0);ce=np.maximum(clean@w,0)
        with np.load(ctx['evidence']['path']) as z:
            np.testing.assert_allclose(e,z['evidence'],atol=1e-12,rtol=0)
            np.testing.assert_allclose(predictions(e,lengths,final_temperature['temperature']),z['diagnostic_probabilities'],atol=1e-12,rtol=0)
        scale=float(np.quantile(ce[ce>0],.95));maximum=float(max(e.max(),ce.max())*40*f['native_gain']/scale*.0001)
        np.testing.assert_allclose([scale,maximum],[ctx['positive_cleanTRAIN_scale95'],ctx['maximum_step_probability']],atol=1e-12,rtol=1e-10)
        new,old=average(new_scores),average(old_scores)
        for key in new:
            np.testing.assert_allclose(new[key],ctx['inner_diagnostic'][key],atol=1e-12,rtol=0)
            np.testing.assert_allclose(old[key],ctx['visual_inner_diagnostic'][key],atol=1e-12,rtol=0)
        gate=new['choice_jsd']<old['choice_jsd']-1e-12 and new['accuracy_mae']<old['accuracy_mae']-1e-12 and new['argmax_balanced_accuracy']>.25 and min(new['recall'])>0 and scale>0 and 0<=maximum<=1
        assert bool(gate)==ctx['ownTRAIN_gate_qualified']
        assert np.count_nonzero(np.zeros((2,30,len(w)))@w)==0
        altered=np.asarray(phi[:2]).copy();altered[:,15:]+=2
        np.testing.assert_array_equal((altered@w)[:,:15],(phi[:2]@w)[:,:15])
        contexts.append(dict(name=ctx['name'],status='verified',ownTRAIN_gate_qualified=bool(gate),new_inner=new,matched_visual_inner=old,
            head_checks=head_checks,temperatures=temps,final_temperature=final_temperature,static_scale95=scale,maximum_step_probability=maximum))
    gates=sum(c['ownTRAIN_gate_qualified'] for c in contexts)
    assert gates==result['source_contexts_qualified'] and (gates>=3)==result['ready_for_subject_extension']
    proof=dict(schema='independent_native_link_TRAIN_review_v1',status='verified',registration=result['registration'],fitted_result=binding(fitted/'result.json'),
        ledger=binding(fitted/'outer_ledger.json'),prior_feature_target_review=reg['prior_review'],reused_byte_exact_previously_rebuilt_TRAIN_targets=True,
        contexts=contexts,source_gates=gates,accepted_head_objectives_replayed=fit_checks,scalar_temperature_KKT_replayed=temperature_checks,
        native_input_rows_reconstructed=len(data['choices']),neural_proof=neural_proof,neural_surrogate_conditional_on_unique_choices=True,
        human_held_files_opened=False,new_native_paths=0,new_observer_fits=0,nonlinear_global_optimum_proved=False,
        ready_for_registered_subject_extension=gates>=3,ready_for_native_preparation=False,human_fit_accepted=False,goal_complete=False,
        review_wall_seconds=time.monotonic()-tick,review_process_seconds=time.process_time()-cpu,review_source_sha256=sha(__file__),
        review_repair=binding(review_repair),producer_weights_and_results_unchanged=True,
        exact_unfloored_neural_CE_gate_also_passed=True)
    write_json(output/'TRAIN_verification.json',proof);return proof


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fits',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--review-repair',type=Path,required=True);a=p.parse_args()
    try:r=review(a.fits,a.output,a.review_repair)
    except Exception as exc:
        if a.output.exists():write_json(a.output/'failure.json',dict(error=type(exc).__name__+': '+str(exc),source_sha256=sha(__file__),no_fits=True))
        raise
    print(json.dumps(dict(status=r['status'],source_gates=r['source_gates'],head_checks=r['accepted_head_objectives_replayed'],ready_for_native_preparation=False)))
