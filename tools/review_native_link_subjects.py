"""Independent subject-head replay after the qualified source-stage review.

Reuse the sealed neural-table and TRAIN-partition proof. Recompute each new
head objective, exact Ridge warm equations, predictions and promotion gate.
No optimization or held human outcomes.
"""
from __future__ import annotations
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[name]='1'
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from tools.review_native_link_control import bound,verify_temperature,verify_fit,predictions
from tools.review_human_spike_bridge import binding,metrics,average,normal_equations
from tools.kaggle_parallel_vision import write_json


def review(fitted,output):
    tick=time.monotonic();cpu=time.process_time();fitted,output=Path(fitted).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every review')
    output.mkdir(parents=True);result=read(fitted/'result.json');reg=bound(result['registration'])
    assert result['status']=='subject_TRAIN_heads_complete'
    for name,digest in reg['source_sha256'].items():assert sha(ROOT/name)==digest
    source=bound(reg['source_TRAIN_review']);source_reg=bound(source['registration'])
    assert source['status']=='verified' and source['source_gates']>=3
    assert source_reg['neural_table']==reg['neural_table'] and source_reg['feature_plan']==reg['feature_plan']
    assert binding(reg['neural_table']['path'])==reg['neural_table']
    with np.load(reg['neural_table']['path']) as z:data={k:z[k].copy() for k in z.files}
    plan=bound(reg['feature_plan']);f=plan['features']
    for key in ('phi','clean_phi','prior'):assert binding(f[key]['path'])==f[key]
    phi=np.load(f['phi']['path'],mmap_mode='r');clean=np.load(f['clean_phi']['path'],mmap_mode='r');prior=np.load(f['prior']['path'])
    lengths=np.asarray(f['lengths_s']);visual=np.maximum(phi@prior,0)
    assert sorted(c['name'] for c in result['contexts'])==[f'subject_{i}' for i in range(5)]
    temperature=verify_temperature(result['shared_neural_temperature'],data,np.ones(720,bool),f['samples'])
    t=temperature['temperature'];contexts=[];checks=0
    for ctx in result['contexts']:
        cp=next(c for c in plan['contexts'] if c['name']==ctx['name']);assert cp['grouping']=='subject'
        assert ctx['train_signature']==cp['train_signature'] and ctx['alpha']==.01
        for key in ('targets','warm_model'):assert binding(cp[key]['path'])==cp[key]
        with np.load(cp['targets']['path']) as z:full,tr,va=z['full'],z['inner_train'],z['inner_valid']
        with np.load(cp['warm_model']['path']) as z:warms=z['inner_weights'][:,2]
        assert np.all(full.sum(1)>0) and np.all(tr.sum(2)>0) and np.all(va.sum(2)>0)
        new_scores=[];old_scores=[];fit_checks=[]
        for i in range(3):
            rec=ctx['attempts'][i];assert rec['inner_fold']==i and rec['alpha']==.01 and rec['temperature']==t and rec['weights_valid']
            assert binding(rec['weights']['path'])==rec['weights'];w=np.load(rec['weights']['path'])
            normal_equations(phi[:,np.array([5,10,15,20,25,30])-1],tr[i],prior,warms[i],.01)
            fit_checks.append(verify_fit(rec,w,warms[i],phi,tr[i],prior,lengths,t));checks+=1
            new_scores.append(metrics(va[i],predictions(np.maximum(phi@w,0),lengths,t),f['samples']))
            old_scores.append(metrics(va[i],predictions(visual,lengths,t),f['samples']))
        assert binding(ctx['model']['path'])==ctx['model'] and binding(ctx['evidence']['path'])==ctx['evidence']
        with np.load(ctx['model']['path']) as z:w,warm=z['weights'],z['final_warm_weights']
        normal_equations(phi[:,np.array([5,10,15,20,25,30])-1],full,prior,warm,.01)
        fit_checks.append(verify_fit(ctx['final_attempt'],w,warm,phi,full,prior,lengths,t));checks+=1
        e=np.maximum(phi@w,0);ce=np.maximum(clean@w,0)
        with np.load(ctx['evidence']['path']) as z:
            np.testing.assert_allclose(e,z['evidence'],rtol=0,atol=1e-12)
            np.testing.assert_allclose(predictions(e,lengths,t),z['diagnostic_probabilities'],rtol=0,atol=1e-12)
        scale=float(np.quantile(ce[ce>0],.95));maximum=float(max(e.max(),ce.max())*40*f['native_gain']/scale*.0001)
        np.testing.assert_allclose([scale,maximum],[ctx['positive_cleanTRAIN_scale95'],ctx['maximum_step_probability']],rtol=1e-10,atol=1e-12)
        new,old=average(new_scores),average(old_scores)
        for key in new:
            np.testing.assert_allclose(new[key],ctx['inner_diagnostic'][key],rtol=0,atol=1e-12)
            np.testing.assert_allclose(old[key],ctx['visual_inner_diagnostic'][key],rtol=0,atol=1e-12)
        gate=new['choice_jsd']<old['choice_jsd']-1e-12 and new['accuracy_mae']<old['accuracy_mae']-1e-12 and new['argmax_balanced_accuracy']>.25 and min(new['recall'])>0 and scale>0 and 0<=maximum<=1
        assert bool(gate)==ctx['ownTRAIN_gate_qualified']
        assert np.count_nonzero(np.zeros((2,30,len(w)))@w)==0
        altered=np.asarray(phi[:2]).copy();altered[:,15:]+=2
        np.testing.assert_array_equal((altered@w)[:,:15],(phi[:2]@w)[:,:15])
        contexts.append(dict(name=ctx['name'],status='verified',ownTRAIN_gate_qualified=bool(gate),new_inner=new,matched_visual_inner=old,
            checks=fit_checks,scale95=scale,maximum_step_probability=maximum,model=ctx['model'],evidence=ctx['evidence']))
    gates=sum(c['ownTRAIN_gate_qualified'] for c in contexts);assert gates==result['subject_contexts_qualified']
    proof=dict(schema='independent_native_link_K4_subject_TRAIN_review_v1',status='verified',registration=result['registration'],
        fitted_result=binding(fitted/'result.json'),ledger=binding(fitted/'outer_ledger.json'),source_TRAIN_review=reg['source_TRAIN_review'],
        contexts=contexts,subject_gates=gates,accepted_head_objectives_replayed=checks,shared_temperature=temperature,
        neural_prediction_source_crossvalidation_reused=True,reused_byte_exact_previously_rebuilt_TRAIN_targets=True,
        human_held_files_opened=False,new_native_paths=0,new_observer_fits=0,human_fit_accepted=False,goal_complete=False,
        eligible_contexts=[c['name'] for c in source['contexts']+contexts if c['ownTRAIN_gate_qualified']],
        ready_for_registered_native_preparation=True,actual_native_benefit_verified=False,
        review_wall_seconds=time.monotonic()-tick,review_process_seconds=time.process_time()-cpu,
        reviewer_source_sha256=sha(__file__),shared_independent_review_helpers_sha256=sha(ROOT/'tools/review_native_link_control.py'))
    write_json(output/'TRAIN_verification.json',proof);return proof


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fits',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    try:r=review(a.fits,a.output)
    except Exception as exc:
        if a.output.exists():write_json(a.output/'failure.json',dict(error=type(exc).__name__+': '+str(exc),source_sha256=sha(__file__),no_fits=True))
        raise
    print(json.dumps(dict(status=r['status'],subject_gates=r['subject_gates'],head_checks=r['accepted_head_objectives_replayed'],native_benefit_verified=False)))
