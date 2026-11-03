"""Bounded, checkpointed CPU probe of a restricted human-TRAIN connector.

These are proxy fits only. A qualified direction still requires an actual
paired full-Wang experiment before any behavioral improvement is claimed.
"""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json, shutil, subprocess, sys, time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read
from behavioral.research.native_residual_rank1 import (ALPHAS,residual_target,rank1_ridge,
    weighted_mse,transport_head,select_alpha)
from tools.prepare_native_residual_rank1 import bind,bound,check_sources
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import write_json


def native_domain(phi,head,scale,gain):
    if not len(phi):raise ValueError('Observed TRAIN support required for rate-domain checks')
    e=np.maximum(phi@head,0.)
    maximum=float(e.max()*40.*gain/scale)
    return dict(valid=bool(np.isfinite(e).all() and 0.<=maximum*.0001<=1.),
        maximum_Hz=maximum,maximum_Poisson_step_probability=maximum*.0001,clipping=False)


def worker(plan_path,task):
    cpu,tick=time.process_time(),time.monotonic()
    plan=read(plan_path);reg=bound(plan['registration']);check_sources(reg)
    manifest=bound(plan['inputs']);source=bound(manifest['tasks'][task])
    folder=Path(plan['output'])/task;folder.mkdir()
    result=dict(schema='rank1_actual_native_residual_TRAIN_task_v29',task=task,status='running',contexts=[],
        outer_held_outcomes_used=False,Wang_simulated=False,new_native_paths=0,human_fit_accepted=False)
    def update(value):
        value=dict(value,task=task,wall_seconds=time.monotonic()-tick)
        write_json(folder/'progress.json',value);print('NATIVE_RESIDUAL_FIT '+json.dumps(value),flush=True)
    try:
        z=np.load(source['Z']['path'],allow_pickle=False);bound_Z=bind(source['Z']['path'])
        if bound_Z!=source['Z']:raise ValueError('Prepared Z bytes changed')
        if bind(source['reference_probabilities']['path'])!=source['reference_probabilities']:raise ValueError('Reference outcomes changed')
        p=np.load(source['reference_probabilities']['path'],allow_pickle=False)
        f=source['features']
        for name in ('phi','clean_phi','prior'):
            if bind(f[name]['path'])!=f[name]:raise ValueError('Frozen numerical feature bytes changed')
        phi=np.load(f['phi']['path'],mmap_mode='r',allow_pickle=False)
        clean=np.load(f['clean_phi']['path'],mmap_mode='r',allow_pickle=False)
        prior=np.load(f['prior']['path'],allow_pickle=False)
        ids=np.asarray(source['image_indices'],int);scale=f['baseline_scale95'];gain=source['reference_candidate']['gain']
        with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=60):
            for spec in source['contexts']:
                context_tick=time.monotonic();name=spec['name'];out=folder/name;out.mkdir()
                if bind(spec['targets']['path'])!=spec['targets']:raise ValueError('OwnTRAIN target bytes changed')
                with np.load(spec['targets']['path'],allow_pickle=False) as arrays:
                    counts={key:arrays[key].copy() for key in ('full','inner_train','inner_valid')}
                entry=dict(name=name,TRAIN_proof=spec['TRAIN_proof'],inner_fits=[],selected_alpha=None,
                    inner_scores={},qualified=False,scope='CPU residual-regression proxy, not actual new Wang choices')
                scores={a:[] for a in ALPHAS};baselines=[]
                for inner in range(3):
                    y,a=residual_target(counts['inner_train'][inner],p)
                    valid_y,valid_a=residual_target(counts['inner_valid'][inner],p)
                    baseline=weighted_mse(z,valid_y,valid_a,np.zeros_like(prior));baselines.append(baseline)
                    for alpha in ALPHAS:
                        if time.monotonic()-context_tick>reg['per_context_watchdog_seconds']:
                            raise TimeoutError('Rank1 context operational watchdog')
                        update(dict(context=name,phase='inner_closed_form',inner_fold=inner,alpha=alpha,contexts_done=len(result['contexts'])))
                        d,proof=rank1_ridge(z,y,a,alpha)
                        head,transport=transport_head(prior,d,scale)
                        domain=native_domain(phi[ids[a>0]],head,scale,gain) if head is not None else None
                        eligible=bool(proof['status']=='algebraically_valid' and head is not None and domain['valid'])
                        mse=weighted_mse(z,valid_y,valid_a,d) if eligible else None
                        path=out/f'inner_{inner}_alpha_{alpha:g}.npz';np.savez_compressed(path,direction=d)
                        row=dict(inner_fold=inner,alpha=alpha,algebra=proof,transport=transport,native_domain=domain,
                            eligible=eligible,inner_held_residual_MSE=mse,zero_correction_MSE=baseline,weights=bind(path))
                        entry['inner_fits'].append(row);scores[alpha].append(mse)
                        write_json(out/'TRAIN_result.json',entry)
                selected,means=select_alpha(scores)
                entry.update(selected_alpha=selected,inner_scores={str(a):v for a,v in means.items()},
                    zero_correction_inner_MSE=float(np.mean(baselines)))
                if selected is not None:
                    y,a=residual_target(counts['full'],p);d,proof=rank1_ridge(z,y,a,selected)
                    head,transport=transport_head(prior,d,scale)
                    domain=native_domain(phi[ids[a>0]],head,scale,gain) if head is not None else None
                    clean_domain=native_domain(clean,head,scale,gain) if head is not None else None
                    algebra_valid=proof['status']=='algebraically_valid'
                    improvement=means[selected]<entry['zero_correction_inner_MSE']-1e-12
                    qualified=bool(algebra_valid and head is not None and domain['valid'] and clean_domain['valid'] and improvement)
                    path=out/'final_direction.npz';np.savez_compressed(path,direction=d)
                    entry.update(status='proxy_qualified' if qualified else 'proxy_not_qualified',qualified=qualified,
                        final=dict(algebra=proof,transport=transport,native_domain=domain,clean_visual_TRAIN_domain=clean_domain,
                            direction=bind(path),head=None),inner_residual_MSE=means[selected],
                        inner_relative_improvement=1.-means[selected]/entry['zero_correction_inner_MSE'] if entry['zero_correction_inner_MSE']>0 else 0.)
                    if head is not None:
                        path=out/'head.npy';np.save(path,head);entry['final']['head']=bind(path)
                else:entry.update(status='no_complete_domain_valid_alpha',final=None)
                write_json(out/'TRAIN_result.json',entry)
                result['contexts'].append(dict(name=name,status=entry['status'],qualified=entry['qualified'],TRAIN_result=bind(out/'TRAIN_result.json')))
                write_json(folder/'TRAIN_task.json',result)
                update(dict(context=name,phase='context_terminal',qualified=entry['qualified'],contexts_done=len(result['contexts'])))
        result.update(status='TRAIN_attempts_terminal',qualified_source_contexts=sum(x['qualified'] for x in result['contexts']),
            native_promotion_proxy_gate=sum(x['qualified'] for x in result['contexts'])>=3)
    except Exception as exc:
        result.update(status='failed_or_incomplete',error=type(exc).__name__+': '+str(exc))
    result.update(actual_process_seconds=time.process_time()-cpu,worker_wall_seconds=time.monotonic()-tick)
    write_json(folder/'TRAIN_task.json',result);return result


def run(inputs,output):
    inputs,output=Path(inputs).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Inspect existing active/terminal attempt; never duplicate it')
    manifest=read(inputs);reg=bound(manifest['registration']);check_sources(reg)
    if manifest['status']!='prepared':raise ValueError('Prepared fixed-identity ownTRAIN input proof required')
    if shutil.disk_usage(ROOT.anchor).free<reg['forecast_local_bytes']+reg['save_reserve_bytes']:
        raise OSError('Required output/save reserve not available')
    output.mkdir();plan=dict(schema='rank1_native_residual_fit_plan_v29',inputs=bind(inputs),registration=manifest['registration'],
        output=str(output),maximum_processes=2,threads_per_process=1,outer_held_outcomes_used=False)
    write_json(output/'plan.json',plan)
    def one(task):
        start=time.monotonic();log=output/(task+'.log')
        with log.open('x',encoding='utf8') as stream:
            child=subprocess.Popen([sys.executable,'-X','utf8','-u',__file__,'--worker-plan',str(output/'plan.json'),'--task',task],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            write_json(output/(task+'_process.json'),dict(pid=child.pid,status='running',task=task,script=__file__))
            try:code=child.wait(timeout=reg['worker_watchdog_seconds'])
            except subprocess.TimeoutExpired:code=None
        path=output/task/'TRAIN_task.json'
        rec=dict(task=task,pid=child.pid,returncode=code,status='terminal' if code is not None else 'liveness_unresolved',
            log=bind(log) if code is not None else dict(path=str(log)),result=bind(path) if path.exists() and code is not None else None,
            observed_wall_seconds=time.monotonic()-start)
        write_json(output/(task+'_process.json'),rec);return rec
    with ThreadPoolExecutor(max_workers=2) as pool:attempts=list(pool.map(one,('3class','4class')))
    result=dict(schema='rank1_native_residual_fit_ledger_v29',status='terminal' if all(x['returncode'] is not None for x in attempts) else 'liveness_unresolved',
        inputs=bind(inputs),registration=manifest['registration'],plan=bind(output/'plan.json'),attempts=attempts,
        prior_local_ledger=reg['prior_local_ledger'],prior_GPU_ledger=reg['prior_GPU_ledger'],all_prior_costs_retained=True,
        independent_TRAIN_review_pending=True,outer_held_evaluation=False,Wang_simulated=False,human_fit_accepted=False,goal_complete=False)
    write_json(output/'outer_ledger.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path);p.add_argument('--output',type=Path);p.add_argument('--worker-plan',type=Path);p.add_argument('--task',choices=('3class','4class'));a=p.parse_args()
    value=worker(a.worker_plan,a.task) if a.worker_plan else run(a.inputs,a.output)
    print(json.dumps({key:value[key] for key in ('schema','status','task','error','qualified_source_contexts') if key in value}))
    sys.exit(1 if value['status']=='failed_or_incomplete' else 0)
