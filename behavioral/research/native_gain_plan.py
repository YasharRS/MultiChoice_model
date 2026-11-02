"""Disjoint K4 fold-head shards with the exact cached R1 native streams."""
from copy import deepcopy
from behavioral.pilot.common import fingerprint
from behavioral.pilot.gpu import validate_plan
from behavioral.research.current_noisy_r10 import make_plan as reference_plan,NATIVE_SEED

STAGE='native_gain_K4_R1'
DATA_PHASE='native_gain_noisy_R1'
BACKEND='two_gpu_native_gain_v1'


def make_plan(capsule,task,reference,contexts):
    if (task!='4class' or reference.get('evidence_case')!='causal-kernel'
            or reference.get('gain')!=8. or reference.get('contrast')!=1.
            or reference.get('window_ms')!=1000.):raise ValueError('Exact K4 native reference required')
    if not contexts or len(contexts)!=len(set(contexts)) or any(c not in capsule.human_contexts for c in contexts):
        raise ValueError('Registered qualified context subset required')
    base=reference_plan(capsule,task,reference,shard_index=0,shard_count=1)
    batches=deepcopy(base['batches'][:3]);batches[2]['phase']='baseline_anchor';items={}
    for batch in base['batches'][2:]:
        for slot,item in enumerate(batch['items']):
            if item is None or item['repeat']!=0:continue
            if item['index'] in items or slot!=item['expected_slot']:raise ValueError('Duplicated/shifted reference stream')
            items[item['index']]=deepcopy(item)
    if set(items)!=set(range(720)):raise ValueError('All720presented noisy stimuli required')
    buckets={slot:[] for slot in range(20)}
    for _,item in sorted(items.items()):buckets[item['expected_slot']].append(item)
    candidates=[]
    for context in contexts:
        setting=deepcopy(reference);setting.update(id='native-gain-'+context,evidence_case=context,
            mapping_sha256=capsule.cases[context]['mapping_sha256']);candidates.append(setting)
        for offset in range(max(map(len,buckets.values()))):
            values=[None]*20
            for slot,bucket in buckets.items():
                if offset<len(bucket):values[slot]=dict(bucket[offset],role='fold_specific_native_gain_R1')
            batches.append(dict(index=len(batches),phase=DATA_PHASE,setting=deepcopy(setting),items=values))
    plan=dict(schema='human_pilot_native_plan_v1',stage=STAGE,task=task,seed=1729,neural_seed=NATIVE_SEED,batch_size=20,
        batches=batches,candidates=candidates,reference_candidate=deepcopy(reference),reference_unsharded_plan_sha256=base['plan_sha256'],
        human_outcomes_included=False,human_supervised_connector=True,raw_human_records_included=False,
        sensory_kind='prepared_evidence_capsule',sensory_training_scope='human_TRAIN_native_gain_supervised_capsule',native_execution=BACKEND,
        coverage=dict(scope='qualified_K4_native_gain_foldheads_R1',source_images=144,noisy_images=720,clean_images_simulated=0,
            contexts=list(contexts),native_data_paths=720*len(contexts),native_repeats_per_image_per_head=1,final_R10_confirmation=False),
        reference_fallback='Each ownTRAIN-qualified outerfold uses only its head; otherwise matching cachedreferenceR1. No held head selection.',
        stream_pairing='Exactreference repeat0 seed/physicalslot perimage; competing head streams are paired,not additional independent repetitions.',
        goal_complete=False,independent_final_test=False)
    for b in plan['batches']:b['setting']['input_compression']=dict(gain_fraction=.25 if b['phase']==DATA_PHASE else 1.,contrast_fraction=1.)
    for c in plan['candidates']:c['input_compression']=dict(gain_fraction=.25,contrast_fraction=1.)
    plan['coverage']['conditions']=[c['id'] for c in plan['candidates']]
    plan['coverage']['scope']='quarter_gain_K4_human_foldheads_R1'
    plan['plan_sha256']=fingerprint(plan);dispatch(plan);return plan


def dispatch(plan):
    validate_plan(plan)
    if plan['stage']!=STAGE or plan['native_execution']!=BACKEND or plan['neural_seed']!=NATIVE_SEED:
        raise ValueError('Explicit K4 native-link scheduling required')
    known={c['id']:c for c in plan['candidates']};reference=plan['reference_candidate']
    if len(known)!=len(plan['candidates']):raise ValueError('A head was duplicated')
    for batch in plan['batches']:
        if batch['phase']==DATA_PHASE:
            setting=deepcopy(batch['setting']);spec=setting.pop('input_compression')
            if spec!=dict(gain_fraction=.25,contrast_fraction=1.):raise ValueError('Only the registered gain fraction')
            if batch['setting']!=known.get(setting['id']):raise ValueError('Unregistered native head')
            for key in ('id','evidence_case','mapping_sha256'):setting[key]=reference[key]
            if setting!=reference:raise ValueError('Only the head and static TRAIN scale may change')
        elif batch['phase'] not in ('background_control','rotating_control','baseline_anchor') or batch['setting']!=dict(reference,input_compression=dict(gain_fraction=1.,contrast_fraction=1.)):
            raise ValueError('Native controls and old-spike anchor must be retained')
    if len(plan['batches'])<4 or plan['batches'][2]['phase']!='baseline_anchor':raise ValueError('Old raw-image anchor missing')
    indices=list(range(len(plan['batches'])))
    return dict(batches_by_gpu={str(g):indices[g::2] for g in (0,1)},replay_batch_index=2,replay_owner=0,native_plan_sha256=plan['plan_sha256'])


def native_seed_for_job(job):
    dispatch(job['native_plan'])
    if job.get('native_seed')!=NATIVE_SEED:raise ValueError('Reference neuronal seed changed')
    return NATIVE_SEED


def reconstruct_plan(job,capsule):
    if (job.get('native_execution')!=BACKEND or job.get('required_GPU_workers')!=2
            or job.get('recurrent_fitting') is not False or job.get('snn_training') is not False
            or job.get('human_data_uploaded') is not False):raise ValueError('Full fixed native Wang and private trained evidence required')
    native_seed_for_job(job);p=job['native_plan'];actual=make_plan(capsule,job['tasks'][0],p['reference_candidate'],p['coverage']['contexts'])
    if p!=actual:raise ValueError('Declared head/image/seed/slot schedule changed')
    return actual
