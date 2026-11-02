"""Prospective class-balanced ownTRAIN native probe, paired to original R1.

Three source images/class, every original noise level, per fold/head. This
pilot does NOT replace full540/720 coverage or a final selected-identity R10.
"""
from copy import deepcopy
import hashlib
from behavioral.pilot.common import fingerprint
from behavioral.pilot.gpu import validate_plan
from behavioral.research.current_noisy_r10 import make_plan as reference_plan,NATIVE_SEED

STAGE='drive_time_connector_TRAIN_native_pilot'
DATA_PHASE='drive_time_TRAIN_pilot_R1'
BACKEND='two_gpu_drive_time_connector_v1'


def selected_indices(capsule,name,task):
    case=capsule.human_contexts[name];allowed=set(case['allowed_TRAIN_source_ids']);labels={r['source_id']:r['label'] for r in capsule.samples['test_noisy'] if r['source_id'] in allowed}
    selected=set();rank=lambda s:hashlib.sha256(('drive-time-native-TRAIN-pilot|seed0|'+task+'|'+s).encode()).hexdigest()
    for label in range(len(capsule.classes)):
        sources=sorted((s for s,v in labels.items() if v==label),key=rank)
        if len(sources)<3:raise ValueError('Three original TRAIN sources per class required')
        selected.update(sources[:3])
    return [i for i,r in enumerate(capsule.samples['test_noisy']) if r['source_id'] in selected]


def make_plan(capsule,task,reference,contexts):
    k=len(capsule.classes)
    if task not in ('3class','4class') or reference.get('gain')!={'3class':16.,'4class':8.}[task] or reference.get('evidence_case')!='causal-kernel' or reference.get('window_ms')!=1000. or reference.get('contrast')!=1.:raise ValueError('Exact current reference program required')
    if not contexts or len(contexts)!=len(set(contexts)) or any(c not in capsule.human_contexts for c in contexts):raise ValueError('Registered qualified head subset required')
    base=reference_plan(capsule,task,reference,shard_index=0,shard_count=1);batches=deepcopy(base['batches'][:3]);batches[2]['phase']='baseline_anchor';items={}
    for batch in base['batches'][2:]:
        for slot,item in enumerate(batch['items']):
            if item is None or item['repeat']!=0:continue
            if item['index'] in items or slot!=item['expected_slot']:raise ValueError('Duplicate or shifted reference stream')
            items[item['index']]=deepcopy(item)
    if set(items)!=set(range(len(capsule.samples['test_noisy']))):raise ValueError('The full reference source inventory is required')
    candidates=[];indices={}
    for context in contexts:
        ids=selected_indices(capsule,context,task);indices[context]=ids
        if len(ids)!=3*k*5:raise ValueError('All five noises of every selected TRAIN source required')
        setting=deepcopy(reference);setting.update(id='drive-time-'+context,evidence_case=context,mapping_sha256=capsule.cases[context]['mapping_sha256']);candidates.append(setting)
        buckets={s:[] for s in range(20)}
        for i in ids:buckets[items[i]['expected_slot']].append(items[i])
        for offset in range(max(map(len,buckets.values()))):
            values=[None]*20
            for slot,rows in buckets.items():
                if offset<len(rows):values[slot]=dict(rows[offset],role='prospective_ownTRAIN_connector_R1_probe')
            batches.append(dict(index=len(batches),phase=DATA_PHASE,setting=deepcopy(setting),items=values))
    plan=dict(schema='human_pilot_native_plan_v1',stage=STAGE,task=task,seed=1729,neural_seed=NATIVE_SEED,batch_size=20,batches=batches,candidates=candidates,reference_candidate=deepcopy(reference),
        reference_unsharded_plan_sha256=base['plan_sha256'],human_outcomes_included=False,human_supervised_connector=True,raw_human_records_included=False,
        sensory_kind='prepared_evidence_capsule',sensory_training_scope='human_TRAIN_drive_time_connector_capsule',native_execution=BACKEND,
        coverage=dict(scope='prospective_ownTRAIN_native_connector_probe_only',contexts=list(contexts),image_indices_by_context=indices,source_images_per_head=3*k,noisy_images_per_head=15*k,
            native_data_paths=sum(map(len,indices.values())),native_repeats_per_image_per_head=1,full_presented_noisy_coverage=False,final_R10_confirmation=False),
        reference_fallback='Cached exact reference repeat0 remains the paired control; no held outcome selects a head.',
        stream_pairing='Exact original reference repeat0 seed and physical slot; paired competing conditions are not extra independent repeats.',goal_complete=False,independent_final_test=False)
    plan['plan_sha256']=fingerprint(plan);dispatch(plan);return plan


def dispatch(plan):
    validate_plan(plan)
    if plan['stage']!=STAGE or plan['native_execution']!=BACKEND or plan['neural_seed']!=NATIVE_SEED:raise ValueError('Explicit native TRAIN-probe plan required')
    reference=plan['reference_candidate'];known={c['id']:c for c in plan['candidates']};seen={c['evidence_case']:set() for c in plan['candidates']}
    for batch in plan['batches']:
        if batch['phase']==DATA_PHASE:
            s=deepcopy(batch['setting'])
            if s!=known.get(s['id']):raise ValueError('Unknown connector candidate')
            name=s['evidence_case']
            for key in ('id','evidence_case','mapping_sha256'):s[key]=reference[key]
            if s!=reference:raise ValueError('Only connector weights may differ; physical scale is original visualTRAIN')
            for slot,item in enumerate(batch['items']):
                if item is None:continue
                if item['repeat']!=0 or item['expected_slot']!=slot or item['index'] in seen[name]:raise ValueError('Shifted, duplicated or invented native trial')
                seen[name].add(item['index'])
        elif batch['phase'] not in ('background_control','rotating_control','baseline_anchor') or batch['setting']!=reference:raise ValueError('Native controls and old anchor must remain exact')
    if {n:sorted(v) for n,v in seen.items()}!=plan['coverage']['image_indices_by_context']:raise ValueError('Registered pilot coverage differs')
    if len(plan['batches'])<4 or plan['batches'][2]['phase']!='baseline_anchor':raise ValueError('Actual old-image replay anchor required')
    return dict(batches_by_gpu={str(g):list(range(g,len(plan['batches']),2)) for g in (0,1)},replay_batch_index=2,replay_owner=0,native_plan_sha256=plan['plan_sha256'])


def native_seed_for_job(job):
    dispatch(job['native_plan'])
    if job.get('native_seed')!=NATIVE_SEED:raise ValueError('Old actual native seed required')
    return NATIVE_SEED


def reconstruct_plan(job,capsule):
    if job.get('native_execution')!=BACKEND or job.get('required_GPU_workers')!=2 or job.get('recurrent_fitting') is not False or job.get('snn_training') is not False or job.get('human_data_uploaded') is not False:raise ValueError('Full fixed Wang with private connector evidence required')
    native_seed_for_job(job);p=job['native_plan'];actual=make_plan(capsule,job['tasks'][0],p['reference_candidate'],p['coverage']['contexts'])
    if actual!=p:raise ValueError('Immutable pilot input/slot/head schedule differs')
    return actual
