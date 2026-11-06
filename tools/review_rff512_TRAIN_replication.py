"""Replay remaining K3 contexts without optimizing or reading outer outcomes."""
from __future__ import annotations
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'
import argparse
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from bridge.frozen_case_data import load_case
from behavioral.research.human_spike_likelihood import loss_gradient
from behavioral.research.human_spike_bridge import diagnostic_probabilities,choice_summary
from tools.run_conv3_rff_ablation import read,binding,checked,visual_chunks,add_bias,summarize,BASE
from tools.review_conv3_rff_ablation import reconstruct
from tools.kaggle_parallel_vision import write_json


def same_score(actual,expected):
    for key in ('choice_jsd','accuracy_mae','argmax_balanced_accuracy','max_response_bias'):
        np.testing.assert_allclose(actual[key],expected[key],atol=1e-10,rtol=1e-10)


def review(pilot,run,output):
    pilot,run,output=map(lambda p:Path(p).resolve(),(pilot,run,output))
    if output.exists():raise FileExistsError('Preserve every independent review')
    output.mkdir();start=time.perf_counter();cpu=time.process_time()
    registration=read(run/'registration.json');checked(registration['source'])
    if read(checked(registration['pilot_review']))['status']!='verified_CPU_diagnostic_only':raise ValueError('Pilot proof required')
    producer=read(run/'result.json')
    if producer['status']!='CPU_replication_complete':raise ValueError('Terminal replication required')
    plan=read(checked(registration['original_plan']));cache=checked(plan['features']['spike_cache_proof'])
    p=read(pilot/'3class/result.json');b=next(c for c in p['candidates'] if c['name']=='rff_512')['models']
    with np.load(checked(b),allow_pickle=False) as a:
        omega,inverse,gamma,prior=a['omega'].copy(),a['inverse_rms'].copy(),float(a['gamma']),a['visual_prior'].copy()
    noisy=load_case(cache,'trained','test_noisy','regional_sum');n=len(noisy['rows'])
    rows=noisy['rows'];labels=np.array([r['label'] for r in rows]);noise=np.array([r['noise_level'] for r in rows])
    phi=[]
    for offset in range(0,n,24):
        ids=np.arange(offset,min(offset+24,n));times=noisy['matrices']['times'][(ids[:,None]*30+np.arange(30)).ravel()]
        phi.append(reconstruct(times,len(ids),inverse,omega,gamma,set(range(1,31))))
    phi=np.concatenate(phi);clean=[]
    for times,chunk_rows in visual_chunks(cache,clean_only=True):
        clean.append(reconstruct(times,len(chunk_rows),inverse,omega,gamma,set(range(1,31))))
    clean=np.concatenate(clean)
    old_phi=np.load(checked(plan['features']['phi']),mmap_mode='r')
    visual_p=np.load(checked(plan['features']['visual_probabilities']),allow_pickle=False)
    lengths=np.array(plan['features']['lengths_s']);contexts={c['name']:c for c in plan['contexts']}
    oldroot=BASE/'human_spike_likelihood_fit_01/3class';old={c['name']:c for c in read(oldroot/'result.json')['contexts']}
    report=dict(schema='independent_RFF512_replication_review_v1',status='running',contexts=[],
        held_outcomes_read=False,new_fits=0,native_Wang_simulated=False,human_fit_accepted=False)
    for context in producer['contexts']:
        name=context['name'];alpha=old[name]['alpha']
        if alpha!=context['alpha']:raise ValueError('Frozen context alpha changed')
        with np.load(checked(context['models']),allow_pickle=False) as a:models={k:a[k].copy() for k in a.files}
        with np.load(checked(contexts[name]['targets']),allow_pickle=False) as a:train,valid,full=a['inner_train'],a['inner_valid'],a['full']
        with np.load(oldroot/(name+'_inner_checkpoint.npz'),allow_pickle=False) as a:ow=a['inner_weights'][:,(.0001,.001,.01).index(alpha)].copy()
        scores=[];matched=[];pipeline=[];cells=[]
        for cell in context['inner']:
            fold=cell['fold'];tr=train[fold].sum(axis=1)>0;va=valid[fold].sum(axis=1)>0
            if (set(rows[i]['source_id'] for i in np.flatnonzero(tr)) & set(rows[i]['source_id'] for i in np.flatnonzero(va))
                    or np.any((tr|va)&(full.sum(axis=1)==0))):raise ValueError('Source grouping / ownTRAIN isolation failed')
            if cell['fit']['status']!='converged':
                if 'score' in cell:raise ValueError('Invalid fit scored')
                cells.append(dict(fold=fold,status='invalid_preserved'));continue
            w=models[f'weights_{fold}'];c=train[fold]/train[fold].sum()
            loss,g=loss_gradient(w,phi,c,prior,alpha,lengths)
            np.testing.assert_allclose(loss,cell['fit']['loss'],atol=1e-10,rtol=1e-10)
            if np.max(np.abs(g))>1e-4 or loss>cell['fit']['initial_loss']+1e-12:raise ValueError('Accepted CE guard failed')
            e=np.maximum(phi @ w,0)
            np.testing.assert_allclose(e,models[f'evidence_{fold}'],atol=1e-9,rtol=1e-9)
            ce=np.maximum(clean @ w,0);q95=float(np.quantile(ce[ce>0],.95))
            np.testing.assert_allclose(q95,cell['scale95'],atol=1e-9,rtol=1e-9)
            maximum=float(e.max()*40*16*.0001/q95)
            np.testing.assert_allclose(maximum,cell['maximum_step_probability'],atol=1e-10,rtol=1e-10)
            s=add_bias(choice_summary(valid[fold],diagnostic_probabilities(e,lengths),labels,noise))
            m=add_bias(choice_summary(valid[fold],diagnostic_probabilities(np.maximum(old_phi @ ow[fold],0),lengths),labels,noise))
            pp=diagnostic_probabilities(np.maximum(old_phi @ ow[fold],0),lengths) if old[name]['ownTRAIN_gate_qualified'] else visual_p
            ps=add_bias(choice_summary(valid[fold],pp,labels,noise))
            same_score(s,cell['score']);same_score(m,cell['matched_CE256']);same_score(ps,cell['pipeline256'])
            scores.append(s);matched.append(m);pipeline.append(ps)
            cells.append(dict(fold=fold,status='verified',gradient_inf=float(np.max(np.abs(g))),physical_domain_valid=maximum<=1))
        qualified=False
        if len(scores)==3:
            new=summarize(scores);old_scores=[summarize(matched),summarize(pipeline)]
            same_score(new,context['mean_inner'])
            qualified=bool(all(new['choice_jsd']<o['choice_jsd']-1e-12 and new['accuracy_mae']<o['accuracy_mae']-1e-12
                and new['max_response_bias']<=o['max_response_bias']+1e-12 for o in old_scores)
                and all(s['argmax_balanced_accuracy']>1/3 and min(s['recall'])>0 for s in scores)
                and all(c['physical_domain_valid'] for c in cells))
        if qualified!=context['qualified']:raise ValueError('Qualification replay differs')
        report['contexts'].append(dict(name=name,qualified=qualified,inner=cells,
            mean_inner=context.get('mean_inner'),matched_CE256=context.get('matched_CE256'),pipeline256=context.get('pipeline256')))
        write_json(output/'review.json',report)
    count=1+sum(c['qualified'] for c in report['contexts'])
    if count!=producer['qualified_source_contexts']:raise ValueError('Source qualification count differs')
    report.update(status='verified_CPU_replication_only',qualified_source_contexts=count,
        meets_three_of_five_CPU_gate=count>=3,wall_seconds=time.perf_counter()-start,process_seconds=time.process_time()-cpu,
        inputs=dict(registration=binding(run/'registration.json'),producer=binding(run/'result.json')))
    write_json(output/'review.json',report)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pilot',required=True);p.add_argument('--run',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();review(a.pilot,a.run,a.output)
