"""Freeze actual physical-rate programs for the first sensory-precision pilot."""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_key]='1'
from copy import deepcopy
from pathlib import Path
from datetime import datetime,timezone
import argparse
import hashlib
import json
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from decision.config import WangConfig
from decision.recurrence_ablation import RecurrenceCircuit
from bridge.synaptic_image_capsule import batch_input
from bridge.recurrence_image_capsule import batch_input as on_input
from behavioral.research.synaptic_image_plan import make_plan,load_capsule,INITIAL_AMPLITUDES
from tools.prepare_recurrence_image_inputs import read,sha,bind
from tools.kaggle_parallel_vision import write_json


def prepare(control_inputs,output):
    control_inputs,output=Path(control_inputs).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every completed or failed physical preparation')
    output.mkdir(parents=True);started=time.monotonic();cpu=time.process_time();control=read(control_inputs)
    if control['status']!='verified_inputs_not_submitted' or control['human_outcomes_read']:
        raise ValueError('Explicit current-head metadata-only ownTRAIN input proof required')
    for name,digest in control['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Original control preparation source changed')
    proof_path=ROOT.parent/'work/kaggle_parallel_vision/goal30-synapse-path-20261104t103100z/verified_01/comparison.json'
    proof=read(proof_path)
    if proof['status']!='verified' or proof['new_native_control_paths']!=160:raise ValueError('Completed independent physical bank required')
    tasks={}
    for task,spec in control['tasks'].items():
        if not any(j['task']==task and any(c['nominal_control_eligible'] and c['parameters']['sensory_event_scale']==2.5 for c in j['cases']) for j in proof['jobs']):
            raise ValueError('Qualified mean-matched sensory-control point required for each task')
        print('SYNAPTIC_IMAGE_INPUTS '+json.dumps(dict(task=task,phase='load_frozen_capsule')),flush=True)
        capsule=load_capsule(spec['capsule_root'],spec['source_manifest']['sha256'],task,spec['checkpoint_sha256'])
        cfg=WangConfig(int(task[0]),batch_size=20,seed=2026110201,stim_on_ms=50,stim_off_ms=1050)
        points={}
        for amplitude in INITIAL_AMPLITUDES:
            plan=make_plan(capsule,task,spec['reference'],spec['base'],spec['owner'],spec['image_indices'],amplitude)
            checks=[]
            for batch in plan['batches']:
                e,gain,valid,p,schedule,audit=batch_input(capsule,batch,cfg)
                neutral=deepcopy(batch);neutral['setting']['circuit']=RecurrenceCircuit().to_dict()
                oe,og,ov,op,oschedule,oa=on_input(capsule,neutral,cfg)
                a=p.sensory_event_scale
                if not(np.array_equal(e,oe) and valid==ov and np.isclose(gain*a,og,rtol=1e-14,atol=1e-12)
                        and np.allclose(schedule*a,oschedule,rtol=1e-14,atol=1e-12)):
                    raise ValueError('Mean-matched physical program no longer preserves reference sensory expectation')
                if batch['index']<3 and (not np.array_equal(schedule,oschedule) or gain!=og):
                    raise ValueError('Default native replay is not byte-exact input')
                checks.append(dict(batch=batch['index'],phase=batch['phase'],valid_slots=valid,
                    physical_sensory_gain_hz=gain,reference_sensory_gain_hz=og,
                    mean_sensory_area_preserved=True,evidence_unchanged=True,
                    physical_rates_sha256=hashlib.sha256(schedule.tobytes()).hexdigest(),
                    evidence_sha256=hashlib.sha256(e.tobytes()).hexdigest(),max_rate_hz=float(schedule.max())))
            key=f'{amplitude:g}';path=output/f'{task}_a{key}_plan.json';write_json(path,plan)
            points[key]=dict(amplitude=amplitude,plan=bind(path),checks=checks,native_paths_planned=plan['coverage']['native_data_paths'])
        tasks[task]=dict(input=deepcopy(spec),points=points)
        del capsule
    result=dict(schema='sensory_precision_frozen_ownTRAIN_image_programs_v30',status='verified_inputs_not_submitted',
        recorded_at=datetime.now(timezone.utc).isoformat(),control_input_preparation=bind(control_inputs),
        physical_bank=bind(proof_path),tasks=tasks,
        source_sha256={n:sha(ROOT/n) for n in ['bridge/synaptic_image_capsule.py','behavioral/research/synaptic_image_plan.py','tools/prepare_synaptic_image_inputs.py']},
        new_human_fits=0,raw_human_outcomes_read=False,new_GPU_submissions=0,
        initial_points_not_Bayesian_acquisitions=True,each_task_and_context_history_independent=True,
        human_fit_accepted=False,protected_best_changed=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-started)
    write_json(output/'preparation.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--control-inputs',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=prepare(a.control_inputs,a.output)
    print(json.dumps(dict(status=r['status'],tasks=list(r['tasks']))))
