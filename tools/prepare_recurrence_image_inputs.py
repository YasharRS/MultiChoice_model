"""Prepare balanced ownTRAIN same-input controls without reading human outcomes."""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_key]='1'
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from tools.kaggle_parallel_vision import write_json
from bridge.recurrence_image_capsule import batch_input
from behavioral.research.recurrence_image_plan import make_plan,load_capsule,selected_indices
from decision.recurrence_ablation import RecurrenceCircuit
from decision.config import WangConfig

OLD3=ROOT/'dist/kaggle_parallel_vision/20261031t201300z-wang-time-scale-20261103t140957z/jobs_manifest.json'
OLD4=ROOT/'dist/kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z/jobs_manifest.json'
PROTOCOL=ROOT.parent/'work/pooled_human_fit_20261101/protocol_01.json'


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    with Path(p).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def bind(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))


def prepare(output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve previous preparation and failed attempts')
    output.mkdir(parents=True);started=time.monotonic();cpu=time.process_time();protocol=read(PROTOCOL)
    old3=read(OLD3)['jobs'][0];old4=next(j for j in read(OLD4)['jobs'] if j['job']=='wang-r10-4c-s0')
    nominal_path=ROOT/'research/TRUE_RECURRENCE_NOMINAL_RESULT_20261103_v29.json';nominal=read(nominal_path)
    if not nominal['CPU_CUDA_and_old_default_and_concurrent_spikes_verified'] or not nominal['all84actual_argument_and_sensory_payloads_verified']:
        raise ValueError('Completed independent full-neuron recurrence physics required')
    source3=Path(old3['evidence_origin_manifest']).parent
    source4=ROOT.parent/'work/kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z/4class_portable/evidence_inputs'
    records={}
    for task,parent,caproot in [('3class',old3,source3),('4class',old4,source4)]:
        print('RECURRENCE_INPUTS '+json.dumps(dict(task=task,phase='load_frozen_capsule')),flush=True)
        capsule=load_capsule(caproot,parent['evidence_capsule']['manifest_sha256'],task,parent['expected_checkpoint_sha256'][task])
        fold=next(f for f in protocol['tasks'][task]['folds']['source'] if f['fold']==0)
        owner=dict(context='source_0',original_ownTRAIN_signature=fold['train_signature'])
        if task=='3class':
            reference=parent['native_plan']['reference_candidate'];base=parent['time_scale_design']['fixed_link_candidate']
            historical_owner=parent['time_scale_design']['owner']
            if any(historical_owner.get(k)!=v for k,v in owner.items()):raise ValueError('Protected human-head owner differs')
            owner=deepcopy(historical_owner)
        else:reference=base=parent['native_plan']['candidates'][0]
        ids=selected_indices(capsule,fold['train_ids']);plan=make_plan(capsule,task,reference,base,owner,ids)
        if any(capsule.samples['test_noisy'][i]['source_id'] not in set(fold['train_ids']) for i in ids):
            raise ValueError('A source-context held stimulus entered preparation')
        policy=deepcopy(parent['decision_readout']);policy['threshold_hz']=35.
        full_policy=deepcopy(policy);full_policy['threshold_hz']=15. if task=='3class' else 10.
        for recurrence_off,expected in [(True,policy),(False,full_policy)]:
            match=next(c for c in nominal['label_free_calibrations'] if c['task']==task and c['recurrence_off']==recurrence_off)
            if match['selected']['threshold_Hz']!=expected['threshold_hz'] or not match['selected']['eligible']:
                raise ValueError('Frozen symmetric label-free policy differs')
        cfg=WangConfig(int(task[0]),batch_size=20,seed=plan['neural_seed'],stim_on_ms=50,stim_off_ms=1050)
        checks=[];max_rate=0.
        for batch in plan['batches']:
            e,gain,slots,physical,schedule,audit=batch_input(capsule,batch,cfg)
            on=deepcopy(batch);on['setting']['circuit']=RecurrenceCircuit().to_dict()
            oe,og,oslots,op,oschedule,oa=batch_input(capsule,on,cfg)
            if not(np.array_equal(e,oe) and gain==og and slots==oslots and np.array_equal(schedule,oschedule)):
                raise ValueError('Removing recurrence changed actual sensory evidence or program')
            max_rate=max(max_rate,float(schedule.max()))
            checks.append(dict(batch=batch['index'],phase=batch['phase'],valid_slots=slots,
                identical_ON_OFF_evidence=True,identical_ON_OFF_rates=True,
                physical_rates_sha256=hashlib.sha256(schedule.tobytes()).hexdigest(),
                evidence_sha256=hashlib.sha256(e.tobytes()).hexdigest(),gain_hz=gain))
        path=output/(task+'_plan.json');write_json(path,plan)
        records[task]=dict(parent_job=parent,source_manifest=bind(caproot/'manifest.json'),capsule_root=str(caproot),
            owner=owner,base=base,reference=reference,image_indices=ids,plan=bind(path),checks=checks,
            policy_OFF=policy,policy_ON_label_free=full_policy,policy_ON_protected=parent['decision_readout'],
            head_sha256=base['mapping_sha256'],checkpoint_sha256=parent['expected_checkpoint_sha256'][task],
            positive_clean_visual_TRAIN_q95=capsule.cases[base['evidence_case']]['positive_scale95'],
            max_physical_rate_hz=max_rate,people=20,TRAIN_sources=10*int(task[0]),
            TRAIN_human_rows=len(ids)*20,native_paths_planned=3*len(ids))
        del capsule
    result=dict(schema='prospective_same_input_recurrence_image_preparation_v30',status='verified_inputs_not_submitted',
        recorded_at=datetime.now(timezone.utc).isoformat(),protocol=bind(PROTOCOL),nominal_physics_and_policy=bind(nominal_path),
        tasks=records,source_sha256={n:sha(ROOT/n) for n in ['bridge/recurrence_image_capsule.py',
            'behavioral/research/recurrence_image_plan.py','tools/prepare_recurrence_image_inputs.py']},
        human_outcomes_read=False,new_human_fits=0,new_GPU_submissions=0,
        ownTRAIN_scope_only=True,held_behavioral_comparison=False,
        same_input_ablation_not_fully_optimized_model_comparison=True,Wang_added_value_established=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-started,
        protected_best_changed=False,human_fit_accepted=False,goal_complete=False)
    write_json(output/'preparation.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=prepare(a.output)
    print(json.dumps(dict(status=r['status'],paths={k:v['native_paths_planned'] for k,v in r['tasks'].items()})))
