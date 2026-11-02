"""Disjoint preregistered K3 human-head contrast conditions and exact R1 slots."""
from copy import deepcopy
from behavioral.pilot.common import fingerprint
from behavioral.pilot.gpu import validate_plan
from behavioral.research.current_noisy_r10 import make_plan as original,NATIVE_SEED

STAGE='human_head_contrast_R1'
DATA_PHASE='human_head_contrast_noisy_R1'
BACKEND='two_gpu_human_head_contrast_v1'
HEADS=('source_0','source_2','source_3','subject_4')
IDENTITY=dict(gain_fraction=1.,contrast_fraction=1.)
CONDITIONS=[dict(head=h,contrast=c) for h in HEADS for c in (.5,.25)]


def make_plan(capsule,task,reference,conditions):
    if (task!='3class' or reference['evidence_case']!='causal-kernel' or reference['gain']!=16.
            or reference['contrast']!=1. or reference['window_ms']!=1000.):raise ValueError('Fixed K3 native reference required')
    if not conditions or any(c not in CONDITIONS for c in conditions) or len({(c['head'],c['contrast']) for c in conditions})!=len(conditions):raise ValueError('Only disjoint registered conditions')
    if set(capsule.human_contexts)!=set(HEADS):raise ValueError('The four exact qualified human heads required')
    base=original(capsule,task,reference,shard_index=0,shard_count=1);batches=deepcopy(base['batches'][:3]);batches[2]['phase']='baseline_anchor'
    for b in batches:b['setting']['input_compression']=deepcopy(IDENTITY)
    items={}
    for b in base['batches'][2:]:
        for slot,item in enumerate(b['items']):
            if item is None or item['repeat']!=0:continue
            if item['index'] in items or slot!=item['expected_slot']:raise ValueError('Reference stream duplication')
            items[item['index']]=deepcopy(item)
    if set(items)!=set(range(540)):raise ValueError('All540images required')
    buckets={slot:[] for slot in range(20)}
    for _,item in sorted(items.items()):buckets[item['expected_slot']].append(item)
    candidates=[]
    for c in conditions:
        s=deepcopy(reference);s.update(id=f"hhc-{c['head']}-c{c['contrast']:g}",evidence_case=c['head'],mapping_sha256=capsule.cases[c['head']]['mapping_sha256'],input_compression=dict(gain_fraction=1.,contrast_fraction=c['contrast']))
        candidates.append(s)
        for offset in range(max(map(len,buckets.values()))):
            values=[None]*20
            for slot,bucket in buckets.items():
                if offset<len(bucket):values[slot]=dict(bucket[offset],role='human_head_contrast_R1')
            batches.append(dict(index=len(batches),phase=DATA_PHASE,setting=deepcopy(s),items=values))
    p=dict(schema='human_pilot_native_plan_v1',stage=STAGE,task=task,seed=1729,neural_seed=NATIVE_SEED,batch_size=20,batches=batches,candidates=candidates,
        reference_candidate=deepcopy(reference),reference_unsharded_plan_sha256=base['plan_sha256'],human_outcomes_included=False,human_supervised_connector=True,
        raw_human_records_included=False,sensory_kind='prepared_evidence_capsule',sensory_training_scope='human_TRAIN_supervised_evidence_capsule',native_execution=BACKEND,
        coverage=dict(scope='registered_new_K3_human_head_contrast_R1',noisy_images=540,source_images=108,clean_images_simulated=0,
            conditions=[s['id'] for s in candidates],condition_specifications=deepcopy(conditions),native_data_paths=540*len(conditions),
            native_repeats_per_image=1,technical_replays_excluded=True,controls_bypass_visual_compression=True,final_R10_confirmation=False),
        stream_pairing='Exactcachedreference repeat0 seed/physicalslot for each image; conditions paired,not independent repeats.',goal_complete=False,independent_final_test=False)
    p['plan_sha256']=fingerprint(p);dispatch(p);return p


def dispatch(plan):
    validate_plan(plan)
    if plan['stage']!=STAGE or plan['native_execution']!=BACKEND or plan['neural_seed']!=NATIVE_SEED:raise ValueError('Registered contrast stage required')
    ref=plan['reference_candidate'];known={c['id']:c for c in plan['candidates']}
    if len(known)!=len(plan['candidates']):raise ValueError('Duplicate condition')
    for b in plan['batches']:
        s=deepcopy(b['setting']);spec=s.pop('input_compression')
        if b['phase']==DATA_PHASE:
            if b['setting']!=known.get(s['id']) or spec['gain_fraction']!=1. or spec['contrast_fraction'] not in (.5,.25):raise ValueError('Unregistered contrast')
            if s['evidence_case'] not in HEADS:raise ValueError('Unregistered head')
            for key in ('id','evidence_case','mapping_sha256'):s[key]=ref[key]
        elif b['phase'] not in ('background_control','rotating_control','baseline_anchor') or spec!=IDENTITY:raise ValueError('Old controls must remain exact')
        if s!=ref:raise ValueError('Only the registered head/input contrast may vary')
    if plan['batches'][2]['phase']!='baseline_anchor':raise ValueError('Old-image replay required')
    indices=list(range(len(plan['batches'])))
    return dict(batches_by_gpu={str(g):indices[g::2] for g in (0,1)},replay_batch_index=2,replay_owner=0,native_plan_sha256=plan['plan_sha256'])


def native_seed_for_job(job):
    dispatch(job['native_plan'])
    if job.get('native_seed')!=NATIVE_SEED:raise ValueError('Reference seed changed')
    return NATIVE_SEED


def reconstruct_plan(job,cap):
    if (job.get('native_execution')!=BACKEND or job.get('required_GPU_workers')!=2 or job.get('recurrent_fitting') is not False
            or job.get('snn_training') is not False or job.get('human_data_uploaded') is not False):raise ValueError('Fixed full Wang/private evidence required')
    native_seed_for_job(job);p=job['native_plan'];actual=make_plan(cap,job['tasks'][0],p['reference_candidate'],p['coverage']['condition_specifications'])
    if p!=actual:raise ValueError('Head/condition/image/slot schedule changed')
    return actual
