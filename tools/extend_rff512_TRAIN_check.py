"""Replicate the qualified K3 RFF512 change across remaining source contexts.

Original source0 pilot must independently pass first. No outer held human
responses, native runs, observer calibration or parameter-grid expansion.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import argparse
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from bridge.frozen_case_data import load_case
from bridge.representation_ablation import design,fit_fractional
from behavioral.research.human_spike_likelihood import loss_gradient
from behavioral.research.human_spike_bridge import diagnostic_probabilities,choice_summary
from tools.run_conv3_rff_ablation import (read,binding,checked,visual_chunks,add_bias,summarize,BASE)
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import write_json


def improved(new,old,k):
    return bool(new['choice_jsd']<old['choice_jsd']-1e-12 and
                new['accuracy_mae']<old['accuracy_mae']-1e-12 and
                new['max_response_bias']<=old['max_response_bias']+1e-12 and
                new['argmax_balanced_accuracy']>1/k)


def run(pilot,output):
    pilot,output=Path(pilot).resolve(),Path(output).resolve()
    review=read(pilot/'review_K3_01/review.json')
    proof=next(c for c in review['tasks']['3class']['candidates'] if c['name']=='rff_512')
    if review['status']!='verified_CPU_diagnostic_only' or not proof['eligible_for_further_validation']:
        raise ValueError('Independently qualified original RFF512 pilot required')
    if output.exists():raise FileExistsError('Preserve replication attempts')
    output.mkdir();start=time.perf_counter();cpu=time.process_time()
    registration=read(pilot/'registration.json')
    plan=read(checked(registration['tasks']['3class']['plan']))
    contexts=[c for c in plan['contexts'] if c['grouping']=='source' and c['name']!='source_0']
    reg=dict(schema='RFF512_same_supervision_replication_v1',pilot_review=binding(pilot/'review_K3_01/review.json'),
        original_plan=registration['tasks']['3class']['plan'],contexts={c['name']:c['targets'] for c in contexts},
        fixed='Use original selected alpha per context, frozen visual-only 512 prior, original source inner folds and clock. No new hyperparameter selection.',
        comparators='Matched original human-CE256 heads AND actual preregistered CE256/visual256 fallback pipeline. New weights shared per class across images.',
        gates='All3 inner fits converge/finite/no-worse-start/gradient_inf<=1e-4; physical domain; nonzero recall each class. Improve mean JSD and accuracy mismatch without worse response bias against BOTH comparators.',
        outcome_scope='Original ownTRAIN inner source folds only. CPU normalized evidence is not a native choice prediction.',
        new_outer_held_scoring=False,new_native_jobs=0,source=binding(__file__))
    write_json(ROOT/'research/CONV3_RFF512_REPLICATION_20261106.json',reg)
    write_json(output/'registration.json',reg)
    result=dict(status='running',contexts=[],SNN_retrained=False,Wang_simulated=False,
                outer_held_outcomes_read=False,protected_best_changed=False,human_fit_accepted=False)
    def progress(**kw):
        d=dict(status='running',phase='RFF512_other_source_contexts',elapsed_seconds=time.perf_counter()-start,**kw)
        write_json(output/'progress.json',d);print('RFF512_REPLICATION',d,flush=True)
    producer=read(pilot/'3class/result.json')
    model_binding=next(c for c in producer['candidates'] if c['name']=='rff_512')['models']
    with np.load(checked(model_binding),allow_pickle=False) as a:
        prior,inverse,gamma=a['visual_prior'].copy(),a['inverse_rms'].copy(),float(a['gamma'])
    cache=checked(plan['features']['spike_cache_proof'])
    data=load_case(cache,'trained','test_noisy','regional_sum');n=len(data['rows']);k=3
    if [{key:r[key] for key in ('source_id','label','noise_level')} for r in data['rows']]!=plan['features']['samples']:
        raise ValueError('Image/class/noise alignment changed')
    x=design(data['matrices']['times'],np.arange(n),inverse,512,gamma)
    phi=x.reshape(n,30,512);clean=[]
    for times,rows in visual_chunks(cache,clean_only=True):
        clean.append(design(times,np.arange(len(rows)),inverse,512,gamma).reshape(len(rows),30,512))
    clean=np.concatenate(clean)
    old_phi=np.load(checked(plan['features']['phi']),mmap_mode='r')
    old_visual=np.load(checked(plan['features']['visual_probabilities']),allow_pickle=False)
    lengths=np.array(plan['features']['lengths_s']);labels=np.array([r['label'] for r in data['rows']]);noise=np.array([r['noise_level'] for r in data['rows']])
    oldroot=BASE/'human_spike_likelihood_fit_01/3class'
    original={c['name']:c for c in read(oldroot/'result.json')['contexts']}
    for context in contexts:
        name=context['name'];alpha=original[name]['alpha'];index=(.0001,.001,.01).index(alpha)
        with np.load(checked(context['targets']),allow_pickle=False) as a:train,valid=a['inner_train'],a['inner_valid']
        with np.load(oldroot/(name+'_inner_checkpoint.npz'),allow_pickle=False) as a:old_weights=a['inner_weights'][:,index].copy()
        record=dict(name=name,alpha=alpha,inner=[],old_pipeline_human_head=original[name]['ownTRAIN_gate_qualified'])
        result['contexts'].append(record);models={};scores=[];matched=[];pipeline=[]
        for fold in range(3):
            progress(context=name,fold=fold)
            old_p=diagnostic_probabilities(np.maximum(old_phi @ old_weights[fold],0),lengths)
            old_score=add_bias(choice_summary(valid[fold],old_p,labels,noise))
            pipeline_p=old_p if record['old_pipeline_human_head'] else old_visual
            pipeline_score=add_bias(choice_summary(valid[fold],pipeline_p,labels,noise))
            w,fit=fit_fractional(x,train[fold],prior,alpha,lengths,seconds=120)
            cell=dict(fold=fold,fit=fit,matched_CE256=old_score,pipeline256=pipeline_score)
            if w is not None:models[f'weights_{fold}']=w
            if fit['status']=='converged':
                counts=train[fold]/train[fold].sum()
                value,grad=loss_gradient(w,phi,counts,prior,alpha,lengths)
                np.testing.assert_allclose(value,fit['loss'],atol=1e-10,rtol=1e-10)
                if np.max(np.abs(grad))>1e-4:raise ValueError('Independent original CE gradient check failed')
                e=np.maximum(phi @ w,0);p=diagnostic_probabilities(e,lengths)
                summary=add_bias(choice_summary(valid[fold],p,labels,noise))
                c=np.maximum(clean @ w,0);positive=c[c>0]
                q95=float(np.quantile(positive,.95)) if len(positive) else None
                maximum=float(e.max()*40*16*.0001/q95) if q95 else None
                domain=bool(q95 and q95>0 and maximum<=1)
                cell.update(score=summary,scale95=q95,maximum_step_probability=maximum,physical_domain_valid=domain,
                            independent_original_loss_gradient_inf=float(np.max(np.abs(grad))))
                scores.append(summary);matched.append(old_score);pipeline.append(pipeline_score)
                models[f'evidence_{fold}']=e
            record['inner'].append(cell)
            np.savez_compressed(output/(name+'_models.npz'),**models)
            write_json(output/'result.json',result)
        complete=len(scores)==3 and all(c.get('physical_domain_valid',False) for c in record['inner'])
        record['status']='valid_CPU_diagnostic' if complete else 'invalid_or_incomplete'
        if len(scores)==3:
            record.update(mean_inner=summarize(scores),matched_CE256=summarize(matched),pipeline256=summarize(pipeline))
        record['qualified']=bool(complete and improved(record['mean_inner'],record['matched_CE256'],3)
            and improved(record['mean_inner'],record['pipeline256'],3)
            and all(min(c['score']['recall'])>0 for c in record['inner']))
        record['models']=binding(output/(name+'_models.npz'))
        write_json(output/'result.json',result)
    result.update(status='CPU_replication_complete',qualified_source_contexts=1+sum(c['qualified'] for c in result['contexts']),
                  source0_reused_independent_pilot=True,wall_seconds=time.perf_counter()-start,process_seconds=time.process_time()-cpu)
    result['meets_three_of_five_CPU_gate']=result['qualified_source_contexts']>=3
    write_json(output/'result.json',result);write_json(output/'progress.json',dict(status=result['status']))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pilot',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    with reserve(ROOT.parent/'work/cpu_fit_slots'):run(a.pilot,a.output)
