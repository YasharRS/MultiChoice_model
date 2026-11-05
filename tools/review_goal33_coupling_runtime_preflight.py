"""Offline real-input/serializer review, not a CUDA run or new native result."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_n]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from tools.score_goal33_native_point import read,bind,bound
from tools.kaggle_parallel_vision import write_json
from tools.class_shared_coupling_source import verify
from bridge.class_shared_coupling_capsule import ClassSharedEvidenceCapsule
from behavioral.research.class_shared_coupling_input import batch_input,metadata_capsule,compare_fixed_parent
from behavioral.research.class_shared_coupling_plan import dispatch,DATA_PHASE,PARENT_PHASE
from decision.config import WangConfig


def review(preparation,output):
    output=Path(output)
    if output.exists():raise FileExistsError('Keep each offline native input review')
    cpu,tick=time.process_time(),time.monotonic();p=read(preparation);inputs=bound(p['input_review'])
    capsules=bound(inputs['preparation']);source=verify(ROOT);tasks={}
    for task,spec in p['tasks'].items():
        plan=bound(spec['plan']);dispatch(plan);s=capsules['tasks'][task];root=Path(s['manifest']['path']).parent
        cap=ClassSharedEvidenceCapsule(root,s['manifest']['sha256'],task,s['original_checkpoint_sha256'])
        cfg=WangConfig(int(task[0]),batch_size=20,seed=plan['neural_seed'],stim_on_ms=50,stim_off_ms=1050)
        parent=next(b for b in plan['batches'] if b['phase']==PARENT_PHASE)
        e,gain,slots,phys,schedule,audit=batch_input(cap,parent,cfg)
        if (not audit['technical_fixed_parent_anchor'] or phys.to_dict()!=cap.manifest['parent']['circuit']
                or metadata_capsule(cap,parent) is not cap.base):
            raise ValueError('Fixed-parent technical replay not explicitly routed')
        fixture=spec['actual_parent_fixture']
        if bind(fixture['path'])!=fixture:raise ValueError('Actual parent archive changed')
        with np.load(fixture['path'],allow_pickle=False) as z:flat={n:z[n].copy() for n in z.files}
        raw=dict(pool_counts=flat['pool_counts'].copy(),time_ms=flat['time_ms'].copy())
        for prefix in ('raster','raster_i'):
            raw[prefix]={n:flat[prefix+'_'+n].copy() for n in ('indices','times_ms','trial_ids','pool_ids')}
        replay=compare_fixed_parent(flat,raw,e,gain)
        altered=dict(raw,pool_counts=raw['pool_counts'].copy());altered['pool_counts'][0,0,0]+=1
        try:compare_fixed_parent(flat,altered,e,gain)
        except ValueError:count_rejection=True
        else:raise ValueError('A changed actual native count was tolerated')
        n=0;controls=[]
        for b in plan['batches']:
            evidence,hz,valid,physical,rates,proof=batch_input(cap,b,cfg)
            if (physical.to_dict()!=b['setting']['circuit'] or evidence.shape!=(20,30,int(task[0]))
                    or rates.shape!=(30000,20,int(task[0])) or not np.isfinite(rates).all()
                    or np.any(rates<0) or rates.max()*.0001>1):
                raise ValueError('Full native input/Hz/geometry changed')
            if b['phase']==DATA_PHASE:
                if not proof['class_shared_transfer_applied']:raise ValueError('Image transfer bypassed')
                n+=len(valid)
            elif b['index'] in (4,5):
                if not proof['nominal_controls_are_direct_class_rates_bypassing_transfer']:
                    raise ValueError('Nominal control incorrectly described as image evidence')
                controls.append(b['index'])
        if n!=180*int(task[0]):raise ValueError('Incomplete actual presented noisy image input plan')
        tasks[task]=dict(plan=spec['plan'],capsule=s['manifest'],actual_parent_fixture=fixture,
            original_parent_ref=plan['parent']['anchor']['ref'],parent_raster_nested_flat_replay=replay,
            perturbed_native_counts_rejected=count_rejection,prepared_image_inputs=n,
            nominal_circuit_control_batches=controls,
            status='offline_input_and_actual_saved_parent_serializer_verified_NOT_CUDA_qualification',
            native_simulations_executed=0,neural_paths_created=0)
    r=dict(schema='offline_shared_coupling_native_runtime_preflight_v33',
        status='verified_offline_inputs_and_unchanged_executor_still_requires_actual_CUDA_gates',
        preparation=bind(preparation),source=source,tasks=tasks,
        source_sha256={n:bind(ROOT/n)['sha256'] for n in (
            'behavioral/research/class_shared_coupling_input.py','behavioral/research/class_shared_coupling_gpu.py',
            'behavioral/research/class_shared_coupling_validation.py','tools/collect_class_shared_coupling.py',
            'tools/class_shared_coupling_source.py','tools/review_goal33_coupling_runtime_preflight.py')},
        new_native_paths=0,new_fits=0,held_human_outcomes_read=False,new_remote_submissions=0,
        human_fit_accepted=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,r);return r


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--preparation',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=review(a.preparation,a.output);print(json.dumps(dict(status=r['status'],new_native_paths=0)))
