"""Registered subject-fold extension after the independent K4 source gate.

The native transfer temperature has no human/subject supervision. Reuse one
calibration on the frozen neural table; all subject TRAIN folds have the same
720 stimulus identities. Human heads still use only their own TRAIN subjects.
"""
from __future__ import annotations
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[name]='1'
import argparse,json,sys,time
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from behavioral.research.native_choice_link import temperature_fit,fit_head,link_probabilities
from behavioral.research.human_spike_bridge import evidence,choice_summary,qualify,ridge_grid,PREFIXES
from tools.run_native_link_control import binding,checked,neural_subset
from tools.run_human_spike_bridge import mean_scores
from tools.kaggle_parallel_vision import write_json


def run(registration,output):
    registration,output=Path(registration).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every completed or incomplete attempt')
    reg=read(registration)
    for name,digest in reg['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Registered extension source changed: '+name)
    previous=checked(reg['source_TRAIN_review']);checked(reg['prior_ledger']);checked(reg['authorization'])
    if previous['status']!='verified' or previous['source_gates']<3 or not previous['ready_for_registered_subject_extension']:
        raise ValueError('No independently qualified source-stage model')
    parent=checked(reg['feature_plan']);f=parent['features']
    for spec in [f[k] for k in ('phi','clean_phi','prior')]+[reg['neural_table']]:
        if binding(spec['path'])!=spec:raise ValueError('Frozen numerical input changed')
    output.mkdir(parents=True);tick=time.monotonic();cpu=time.process_time()
    result=dict(schema='native_link_K4_subject_extension_v1',registration=binding(registration),status='running',contexts=[],
        source_TRAIN_review=reg['source_TRAIN_review'],held_human_outcomes_evaluated=False,new_native_paths=0,
        ready_for_native_preparation=False,human_fit_accepted=False,goal_complete=False)
    write_json(output/'run_record.json',dict(status='running',pid=os.getpid(),started_at=datetime.now(timezone.utc).isoformat(),registration=binding(registration)))
    def progress(**detail):
        if time.monotonic()-tick>3000:raise TimeoutError('Subject-extension operational save watchdog')
        r=dict(pid=os.getpid(),elapsed_seconds=time.monotonic()-tick,measured_at=datetime.now(timezone.utc).isoformat(),**detail)
        write_json(output/'progress.json',r);print('NATIVE_LINK_SUBJECT '+json.dumps(r),flush=True)
    try:
        with np.load(reg['neural_table']['path'],allow_pickle=False) as z:data={k:z[k].copy() for k in z.files}
        temperature=temperature_fit(*neural_subset(data,np.ones(720,bool),f['samples']))
        if temperature['status']!='converged':raise ValueError('Neural temperature is not valid')
        result['shared_neural_temperature']=temperature;write_json(output/'shared_temperature.json',temperature)
        phi=np.load(f['phi']['path'],mmap_mode='r');clean=np.load(f['clean_phi']['path'],mmap_mode='r');prior=np.load(f['prior']['path'])
        lengths=np.asarray(f['lengths_s']);labels=np.array([s['label'] for s in f['samples']]);noise=np.array([s['noise_level'] for s in f['samples']]);visual=evidence(phi,prior)
        t=temperature['temperature']
        for cp in [c for c in parent['contexts'] if c['grouping']=='subject']:
            for key in ('targets','warm_model'):
                if binding(cp[key]['path'])!=cp[key]:raise ValueError('OwnTRAIN target/warm model changed')
            with np.load(cp['targets']['path']) as z:full,tr,va=z['full'],z['inner_train'],z['inner_valid']
            if not np.all(full.sum(1)>0) or not np.all(tr.sum(2)>0):raise ValueError('Subject TRAIN stimulus support differs from shared neural calibration')
            with np.load(cp['warm_model']['path']) as z:warms=z['inner_weights'][:,2]
            folder=output/cp['name'];folder.mkdir();attempts=[];new_scores=[];old_scores=[]
            for i in range(3):
                progress(context=cp['name'],phase='inner_TRAIN_head',inner_fold=i,contexts_done=len(result['contexts']))
                rec,w=fit_head(phi,tr[i],prior,warms[i],.01,lengths,t,seconds=60.)
                rec.update(inner_fold=i,alpha=.01,temperature=t)
                if w is not None:
                    path=folder/f'inner_{i}_weights.npy';np.save(path,w);rec.update(weights=binding(path),weights_valid=rec['status']=='converged')
                if rec['status']=='converged':
                    new_scores.append(choice_summary(va[i],link_probabilities(evidence(phi,w),lengths,t,diagnostic=True),labels,noise))
                    old_scores.append(choice_summary(va[i],link_probabilities(visual,lengths,t,diagnostic=True),labels,noise))
                attempts.append(rec);write_json(folder/'inner_attempts.json',attempts)
            if not all(a['status']=='converged' for a in attempts):
                result['contexts'].append(dict(name=cp['name'],status='invalid_inner_head',attempts=attempts,ownTRAIN_gate_qualified=False));write_json(output/'result.json',result);continue
            warm=ridge_grid(phi[:,np.array(PREFIXES)-1],full,prior,(.01,))[0]['weights']
            progress(context=cp['name'],phase='final_TRAIN_head',contexts_done=len(result['contexts']))
            rec,w=fit_head(phi,full,prior,warm,.01,lengths,t,seconds=60.)
            if w is None or rec['status']!='converged':
                if w is not None:
                    path=folder/'invalid_final_weights.npy';np.save(path,w);rec.update(weights=binding(path),weights_valid=False)
                result['contexts'].append(dict(name=cp['name'],status='invalid_final_head',attempts=attempts,final_attempt=rec,ownTRAIN_gate_qualified=False));write_json(output/'result.json',result);continue
            e=evidence(phi,w);ce=evidence(clean,w);positive=ce[ce>0];scale=float(np.quantile(positive,.95)) if len(positive) else 0.
            maximum=float(max(e.max(),ce.max())*40*f['native_gain']/scale*.0001) if scale>0 else None
            new,old=mean_scores(new_scores),mean_scores(old_scores)
            gate=maximum is not None and qualify(new,old,positive_scale=scale,maximum_step_probability=maximum,k=4)
            model=folder/'model.npz';np.savez_compressed(model,weights=w,final_warm_weights=warm)
            ep=folder/'evidence.npz';np.savez_compressed(ep,evidence=e,diagnostic_probabilities=link_probabilities(e,lengths,t,diagnostic=True))
            result['contexts'].append(dict(name=cp['name'],status='converged',train_signature=cp['train_signature'],attempts=attempts,final_attempt=rec,
                alpha=.01,model=binding(model),evidence=binding(ep),positive_cleanTRAIN_scale95=scale,maximum_step_probability=maximum,
                inner_diagnostic=new,visual_inner_diagnostic=old,ownTRAIN_gate_qualified=bool(gate)))
            write_json(output/'result.json',result)
        valid=len(result['contexts'])==5 and all(c['status']=='converged' for c in result['contexts'])
        result.update(status='subject_TRAIN_heads_complete' if valid else 'subject_TRAIN_heads_partial_or_invalid',
            subject_contexts_qualified=sum(c['ownTRAIN_gate_qualified'] for c in result['contexts']),all_subject_heads_converged=valid,
            requires_independent_TRAIN_review=True,ready_for_native_preparation=False)
    except Exception as exc:result.update(status='failed_or_incomplete',error=type(exc).__name__+': '+str(exc))
    result.update(process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick);write_json(output/'result.json',result)
    write_json(output/'outer_ledger.json',dict(status='terminal',result=binding(output/'result.json'),registration=binding(registration),
        prior_ledger=reg['prior_ledger'],all_prior_costs_retained=True,new_process_seconds={'3class':0.,'4class':result['process_seconds']},
        wall_seconds=result['wall_seconds'],local_numerical_cap_seconds_per_task=None,held_human_outcomes_evaluated=False,human_fit_accepted=False,goal_complete=False))
    write_json(output/'run_record.json',dict(pid=os.getpid(),status='terminal',result=binding(output/'result.json')));return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registration',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    from tools.cpu_fit_slots import reserve
    with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=60):r=run(a.registration,a.output)
    print(json.dumps(dict(status=r['status'],subject_contexts_qualified=r.get('subject_contexts_qualified'),ready_for_native_preparation=False)))
