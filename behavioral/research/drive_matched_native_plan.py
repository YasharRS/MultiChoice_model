"""One TRAIN-mean-derived input gain; original heads, sources and streams.

No outcome optimizer or gain grid. The old same-head/gain pilot is the cached
control; only the prescribed physically matched gain gets new native paths.
"""
from copy import deepcopy
import numpy as np
from behavioral.pilot.common import fingerprint
from behavioral.pilot.gpu import validate_plan
from behavioral.research.current_noisy_r10 import make_plan as reference_plan,NATIVE_SEED
from behavioral.research.drive_time_native_plan import selected_indices

STAGE='TRAIN_mean_drive_matched_native_control'
DATA_PHASE='drive_matched_TRAIN_pilot_R1'
BACKEND='two_gpu_drive_matched_connector_v1'


def verify_training_gain(capsule,name,reference,gain):
    """Independent worker-side check, using only transported TRAIN image IDs."""
    samples=capsule.samples['test_noisy'];allowed=set(capsule.human_contexts[name]['allowed_TRAIN_source_ids'])
    ids=[i for i,s in enumerate(samples) if s['source_id'] in allowed]
    boundaries=np.rint(np.linspace(50,1050,31)/.1)*.1
    widths=np.diff(boundaries)/1000
    weights=np.zeros(len(samples));groups={}
    for i in ids:
        groups.setdefault((samples[i]['label'],samples[i]['noise_level']),[]).append(i)
    if len(groups)!=5*len(capsule.classes):
        raise ValueError('Every original TRAIN class/noise required')
    for rows in groups.values():
        weights[rows]=1/(len(groups)*len(rows))
    old=capsule.arrays['causal-kernel']['test_noisy'];head=capsule.arrays[name]['test_noisy']
    a=float(np.sum(np.sum(old*widths[None,:,None],axis=(1,2))*weights))
    b=float(np.sum(np.sum(head*widths[None,:,None],axis=(1,2))*weights))
    if not np.isfinite([a,b,gain]).all() or not 0<a<b or not 0<gain<reference['gain']:
        raise ValueError('Demonstrated excess input and positive lower task gain required')
    if not np.isclose(gain,reference['gain']*a/b,rtol=1e-12,atol=1e-12):
        raise ValueError('Task gain differs from independent ownTRAIN mean-drive rule')


def make_plan(capsule,task,reference,contexts,gains):
    k=len(capsule.classes)
    if task not in ('3class','4class') or reference.get('gain')!={'3class':16.,'4class':8.}[task] or reference.get('evidence_case')!='causal-kernel' or reference.get('window_ms')!=1000. or reference.get('contrast')!=1.:
        raise ValueError('Exact current reference program required')
    if not contexts or len(contexts)!=len(set(contexts)) or set(contexts)!=set(gains) or any(c not in capsule.human_contexts for c in contexts):
        raise ValueError('Registered frozen head subset and one gain each required')
    base=reference_plan(capsule,task,reference,shard_index=0,shard_count=1)
    batches=deepcopy(base['batches'][:3]);batches[2]['phase']='baseline_anchor';items={}
    for batch in base['batches'][2:]:
        for slot,item in enumerate(batch['items']):
            if item is None or item['repeat']!=0:
                continue
            if item['index'] in items or slot!=item['expected_slot']:
                raise ValueError('Duplicate or shifted reference stream')
            items[item['index']]=deepcopy(item)
    if set(items)!=set(range(len(capsule.samples['test_noisy']))):
        raise ValueError('Full original reference stimulus inventory required')
    candidates=[];indices={}
    for name in contexts:
        verify_training_gain(capsule,name,reference,float(gains[name]))
        ids=selected_indices(capsule,name,task);indices[name]=ids
        if len(ids)!=15*k:
            raise ValueError('Same three TRAIN source images/class and all noises required')
        setting=deepcopy(reference)
        setting.update(id='drive-matched-'+name,evidence_case=name,mapping_sha256=capsule.cases[name]['mapping_sha256'],gain=float(gains[name]))
        candidates.append(setting);buckets={slot:[] for slot in range(20)}
        for i in ids:
            buckets[items[i]['expected_slot']].append(items[i])
        for offset in range(max(map(len,buckets.values()))):
            values=[None]*20
            for slot,rows in buckets.items():
                if offset<len(rows):
                    values[slot]=dict(rows[offset],role='prospective_ownTRAIN_mean_drive_R1_control')
            batches.append(dict(index=len(batches),phase=DATA_PHASE,setting=deepcopy(setting),items=values))
    plan=dict(schema='human_pilot_native_plan_v1',stage=STAGE,task=task,seed=1729,neural_seed=NATIVE_SEED,batch_size=20,batches=batches,candidates=candidates,reference_candidate=deepcopy(reference),
              reference_unsharded_plan_sha256=base['plan_sha256'],human_outcomes_included=False,human_supervised_connector=True,raw_human_records_included=False,
              sensory_kind='prepared_evidence_capsule',sensory_training_scope='frozen_human_TRAIN_head_global_gain_control',native_execution=BACKEND,
              calibrated_gain_by_context={c:float(gains[c]) for c in contexts},
              coverage=dict(scope='prospective_ownTRAIN_mean_drive_control_only',contexts=list(contexts),image_indices_by_context=indices,source_images_per_head=3*k,noisy_images_per_head=15*k,
                            native_data_paths=sum(map(len,indices.values())),native_repeats_per_image_per_head=1,full_presented_noisy_coverage=False,final_R10_confirmation=False),
              reference_fallback='Exact visual reference and prior samehead/originalgain native repeat0 are separate cached controls.',
              stream_pairing='Exact reference repeat0seed/physicalslot; old controls/replays are not extra independent repetitions.',goal_complete=False,independent_final_test=False)
    plan['plan_sha256']=fingerprint(plan);dispatch(plan)
    return plan


def dispatch(plan):
    validate_plan(plan)
    if plan['stage']!=STAGE or plan['native_execution']!=BACKEND or plan['neural_seed']!=NATIVE_SEED:
        raise ValueError('Explicit mean-drive control plan required')
    reference=plan['reference_candidate'];known={c['id']:c for c in plan['candidates']}
    seen={c['evidence_case']:set() for c in plan['candidates']}
    for batch in plan['batches']:
        if batch['phase']==DATA_PHASE:
            setting=deepcopy(batch['setting']);name=setting['evidence_case']
            if setting!=known.get(setting['id']) or setting['gain']!=plan['calibrated_gain_by_context'][name]:
                raise ValueError('Unknown or changed mean-matched gain/head')
            for key in ('id','evidence_case','mapping_sha256','gain'):
                setting[key]=reference[key]
            if setting!=reference:
                raise ValueError('Only the registered global gain may change for a frozen head')
            for slot,item in enumerate(batch['items']):
                if item is None:
                    continue
                if item['repeat']!=0 or item['expected_slot']!=slot or item['index'] in seen[name]:
                    raise ValueError('Shifted, duplicated or invented native trial')
                seen[name].add(item['index'])
        elif batch['phase'] not in ('background_control','rotating_control','baseline_anchor') or batch['setting']!=reference:
            raise ValueError('Controls and old native anchor must be exact')
    if {n:sorted(v) for n,v in seen.items()}!=plan['coverage']['image_indices_by_context']:
        raise ValueError('Original TRAIN pilot coverage differs')
    if len(plan['batches'])<4 or plan['batches'][2]['phase']!='baseline_anchor':
        raise ValueError('Actual old-image raw replay required')
    return dict(batches_by_gpu={str(g):list(range(g,len(plan['batches']),2)) for g in (0,1)},replay_batch_index=2,replay_owner=0,native_plan_sha256=plan['plan_sha256'])


def native_seed_for_job(job):
    dispatch(job['native_plan'])
    if job.get('native_seed')!=NATIVE_SEED:
        raise ValueError('Original paired native seed required')
    return NATIVE_SEED


def reconstruct_plan(job,capsule):
    if job.get('native_execution')!=BACKEND or job.get('required_GPU_workers')!=2 or job.get('recurrent_fitting') is not False or job.get('snn_training') is not False or job.get('human_data_uploaded') is not False:
        raise ValueError('Full fixed Wang with private frozen connector required')
    native_seed_for_job(job);p=job['native_plan']
    actual=make_plan(capsule,job['tasks'][0],p['reference_candidate'],p['coverage']['contexts'],p['calibrated_gain_by_context'])
    if actual!=p:
        raise ValueError('Immutable input gain/slot/head schedule differs')
    return actual
