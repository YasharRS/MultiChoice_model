"""Paired R3 ownTRAIN transfer, with the reference Wang parameters fixed."""
from copy import deepcopy
from behavioral.pilot.common import fingerprint
from behavioral.pilot.gpu import validate_plan
from behavioral.research.current_noisy_r10 import make_plan as reference_plan,NATIVE_SEED

STAGE='rank1_native_step_connector_TRAIN_transfer_v29'
DATA_PHASE='rank1_native_step_TRAIN_R3'
BACKEND='two_gpu_rank1_native_step_v29'


def make_plan(capsule,task,reference,pilot_indices,contexts):
    k=len(capsule.classes);pilot_indices=list(pilot_indices)
    if (reference['gain']!={'3class':16.,'4class':8.}[task] or reference['contrast']!=1.
            or reference['window_ms']!=1000. or reference['evidence_case']!='causal-kernel'):
        raise ValueError('Exact original current reference Wang required')
    if not contexts or len(contexts)!=len(set(contexts)) or any(n not in capsule.human_contexts for n in contexts):
        raise ValueError('Declared qualified ownTRAIN head subset required')
    if pilot_indices!=sorted(set(pilot_indices)) or len(pilot_indices)!=60*k:
        raise ValueError('Original12sources/class and all5noise pilot required')
    samples=capsule.samples['test_noisy']
    for c in range(k):
        sources={samples[i]['source_id'] for i in pilot_indices if samples[i]['label']==c}
        if len(sources)!=12:raise ValueError('Original class-balanced pilot differs')
        for source in sources:
            if {samples[i]['noise_level'] for i in pilot_indices if samples[i]['source_id']==source}!={.68,.74,.8,.86,.92}:
                raise ValueError('Keep all noise versions of each source')
    base=reference_plan(capsule,task,reference,shard_index=0,shard_count=1)
    batches=deepcopy(base['batches'][:3]);batches[2]['phase']='baseline_anchor';items={}
    for b in base['batches'][2:]:
        for slot,item in enumerate(b['items']):
            if item is None or item['repeat'] not in (0,1,2):continue
            key=item['index'],item['repeat']
            if key in items or slot!=item['expected_slot']:raise ValueError('Original stream duplicated or shifted')
            items[key]=deepcopy(item)
    if set(items)!={(i,r) for i in range(len(samples)) for r in (0,1,2)}:
        raise ValueError('Original complete reference R3 inventory required')
    candidates=[];indices={}
    for name in contexts:
        allowed=set(capsule.human_contexts[name]['allowed_TRAIN_source_ids'])
        ids=[i for i in pilot_indices if samples[i]['source_id'] in allowed]
        if not ids or {samples[i]['label'] for i in ids}!=set(range(k)):raise ValueError('Every class must have ownTRAIN support')
        indices[name]=ids;setting=deepcopy(reference)
        setting.update(id='step-'+task[0]+'c-'+capsule.human_contexts[name]['context']+'-'+capsule.human_contexts[name]['gamma_id'],
            evidence_case=name,mapping_sha256=capsule.cases[name]['mapping_sha256'])
        if capsule.human_contexts[name]['gamma'] not in (.25,.5):raise ValueError('Only the two preregistered new amplitudes')
        candidates.append(setting);buckets={s:[] for s in range(20)}
        for i in ids:
            for repeat in (0,1,2):
                item=items[i,repeat];buckets[item['expected_slot']].append(item)
        for offset in range(max(map(len,buckets.values()))):
            values=[None]*20
            for slot,rows in buckets.items():
                if offset<len(rows):values[slot]=dict(rows[offset],role='ownTRAIN_actual_native_step_R3_probe')
            batches.append(dict(index=len(batches),phase=DATA_PHASE,setting=deepcopy(setting),items=values))
    plan=dict(schema='human_pilot_native_plan_v1',stage=STAGE,task=task,seed=1729,neural_seed=NATIVE_SEED,
        batch_size=20,batches=batches,candidates=candidates,reference_candidate=deepcopy(reference),
        reference_unsharded_plan_sha256=base['plan_sha256'],native_execution=BACKEND,
        human_outcomes_included=False,human_supervised_connector=True,raw_human_records_included=False,
        sensory_kind='prepared_evidence_capsule',sensory_training_scope='human_ownTRAIN_rank1_actual_native_step',
        coverage=dict(scope='ownTRAIN_connector_probe_only',contexts=list(contexts),pilot_image_indices=pilot_indices,
            image_indices_by_context=indices,native_data_paths=3*sum(map(len,indices.values())),
            native_repeats_per_image_per_head=3,full_presented_noisy_coverage=False,final_R10_confirmation=False),
        complexity_penalty=dict(eta=1.,formula='||W-W0||_F^2/||W0||_F^2',
            added_only_in_adapter_history=True,original_unpenalized_objective_retained=True),
        reference_fallback='Actual cached reference repeats0/1/2, same seed/physicalslots; replay and controls add no independent observations.',
        goal_complete=False,independent_final_test=False)
    plan['plan_sha256']=fingerprint(plan);dispatch(plan);return plan


def dispatch(plan):
    validate_plan(plan)
    if plan['stage']!=STAGE or plan['native_execution']!=BACKEND or plan['neural_seed']!=NATIVE_SEED:
        raise ValueError('Explicit rank1-native residual transfer plan required')
    reference=plan['reference_candidate'];known={c['id']:c for c in plan['candidates']}
    seen={c['evidence_case']:set() for c in plan['candidates']};streams={}
    for b in plan['batches']:
        if b['phase']==DATA_PHASE:
            setting=deepcopy(b['setting']);name=setting['evidence_case']
            if setting!=known.get(setting['id']):raise ValueError('Unknown rank1 head')
            for key in ('id','evidence_case','mapping_sha256'):setting[key]=reference[key]
            if setting!=reference:raise ValueError('Only connector weights may change in this transfer')
            for slot,item in enumerate(b['items']):
                if item is None:continue
                key=item['index'],item['repeat']
                if item['repeat'] not in (0,1,2) or slot!=item['expected_slot'] or key in seen[name]:raise ValueError('Duplicated or shifted reference R3 stream')
                seen[name].add(key);streams.setdefault((name,item['index']),set()).add(slot)
        elif b['phase'] not in ('background_control','rotating_control','baseline_anchor') or b['setting']!=reference:
            raise ValueError('Controls and exact old anchor cannot change')
    expected={name:{(i,r) for i in ids for r in (0,1,2)} for name,ids in plan['coverage']['image_indices_by_context'].items()}
    if seen!=expected or any(len(v)!=3 for v in streams.values()):raise ValueError('R3 support or distinct physical slots incomplete')
    if sum(map(len,seen.values()))!=plan['coverage']['native_data_paths'] or plan['batches'][2]['phase']!='baseline_anchor':
        raise ValueError('Registered data path/old-anchor coverage differs')
    return dict(batches_by_gpu={str(g):list(range(g,len(plan['batches']),2)) for g in (0,1)},
        replay_batch_index=2,replay_owner=0,native_plan_sha256=plan['plan_sha256'])


def native_seed_for_job(job):
    dispatch(job['native_plan'])
    if job.get('native_seed')!=NATIVE_SEED:raise ValueError('Exact old native seed required')
    return NATIVE_SEED


def reconstruct_plan(job,capsule):
    if (job.get('native_execution')!=BACKEND or job.get('required_GPU_workers')!=2
            or job.get('recurrent_fitting') is not False or job.get('snn_training') is not False
            or job.get('human_data_uploaded') is not False or job.get('human_supervised_connector') is not True):
        raise ValueError('Full fixed Wang with explicitly supervised connector required')
    native_seed_for_job(job);p=job['native_plan']
    actual=make_plan(capsule,job['tasks'][0],p['reference_candidate'],p['coverage']['pilot_image_indices'],p['coverage']['contexts'])
    if actual!=p:raise ValueError('Immutable ownTRAIN source/head/slot program differs')
    return actual
