"""Same-input source0 TRAIN true-OFF pilot; no new model/observer selection.

Matching full-ON trajectories are reused after exact native stream/head/input
verification. This controlled ablation is not yet a fully optimized comparator.
"""
from copy import deepcopy
import hashlib
from behavioral.pilot.common import fingerprint
from behavioral.pilot.gpu import validate_plan
from behavioral.research.current_noisy_r10 import make_plan as reference_plan,NATIVE_SEED
from behavioral.research.wang_bo_plan import reference_items
from behavioral.research.nmda_charge_image_plan import HEADS,load_capsule
from decision.extended import ExtendedCircuit as RetainedCircuit
from decision.recurrence_ablation import RecurrenceCircuit

STAGE='true_recurrence_OFF_same_input_source0_TRAIN_R3_v30'
DATA_PHASE='true_recurrence_OFF_source0_TRAIN_R3_images'
BACKEND='two_gpu_true_recurrence_OFF_frozen_input_v30'


def selected_indices(capsule,train_sources,per_class=10):
    samples=capsule.samples['test_noisy'];sources=set(train_sources);selected=set()
    for label in range(len(capsule.classes)):
        ids={r['source_id'] for r in samples if r['label']==label and r['source_id'] in sources}
        if len(ids)<per_class:raise ValueError('Class-balanced TRAIN source support missing')
        ordered=sorted(ids,key=lambda s:hashlib.sha256(('goal30-recurrence-source0-seed0|'+str(s)).encode()).hexdigest())
        selected.update(ordered[:per_class])
    result=[i for i,r in enumerate(samples) if r['source_id'] in selected]
    if len(result)!=per_class*len(capsule.classes)*5:raise ValueError('All five noise versions of each TRAIN source required')
    return result


def physical_reference(setting):
    base=deepcopy(setting)
    old=base['circuit'];retained=RetainedCircuit.from_dict(old)
    if retained!=RetainedCircuit() or any(k not in retained.to_dict() for k in old if k!='nmda_conductance_scale'):
        raise ValueError('Unchanged full-ON physical reference required')
    if old.get('nmda_conductance_scale',1.)!=1.:raise ValueError('Reference NMDA amplitude differs')
    base['circuit']=RecurrenceCircuit().to_dict()
    return base


def candidate(task,base):
    if task not in HEADS or base['evidence_case']!=('coupling_positive' if task=='3class' else 'causal-kernel'):
        raise ValueError('Bind the declared protected task input family')
    gain,contrast=(16.,.25) if task=='3class' else (8.,1.)
    if (base['mapping_sha256']!=HEADS[task][base['evidence_case']] or base['gain']!=gain
            or base['contrast']!=contrast or base['window_ms']!=1000.):
        raise ValueError('Protected input identity/scale/contrast/duration changed')
    result=physical_reference(base)
    result.update(id=f'true-OFF-K{task[0]}-source0',
        circuit=RecurrenceCircuit(recurrent_E_switch=0.,recurrent_I_switch=0.).to_dict())
    return result


def make_plan(capsule,task,reference,base,owner,image_indices):
    if owner['context']!='source_0':raise ValueError('Only the declared source0 ownTRAIN pilot')
    samples=capsule.samples['test_noisy'];ids=list(image_indices)
    if not ids or ids!=sorted(set(ids)) or any(not 0<=i<len(samples) for i in ids):
        raise ValueError('Explicit immutable TRAIN image support required')
    if base['mapping_sha256']!=capsule.cases[base['evidence_case']]['mapping_sha256']:
        raise ValueError('Actual frozen capsule head differs')
    original=reference_plan(capsule,task,reference,shard_index=0,shard_count=1)
    streams=[reference_items(original,r,len(samples)) for r in range(3)]
    point=candidate(task,base);batches=deepcopy(original['batches'][:3])
    for batch in batches:batch['setting']=physical_reference(reference)
    batches[2]['phase']='baseline_anchor'
    for batch in original['batches'][:2]:
        control=deepcopy(batch);control.update(index=len(batches),setting=deepcopy(point));batches.append(control)
    buckets={s:[] for s in range(20)}
    for repeat in range(3):
        for i in ids:
            item=dict(streams[repeat][i],role='same_input_source0_TRAIN_true_recurrence_OFF')
            buckets[item['expected_slot']].append(item)
    for offset in range(max(map(len,buckets.values()))):
        items=[buckets[s][offset] if offset<len(buckets[s]) else None for s in range(20)]
        batches.append(dict(index=len(batches),phase=DATA_PHASE,setting=deepcopy(point),items=items))
    plan=dict(schema='human_pilot_native_plan_v1',stage=STAGE,task=task,seed=1729,neural_seed=NATIVE_SEED,
        batch_size=20,batches=batches,candidates=[point],reference_candidate=physical_reference(reference),
        fixed_link_candidate=deepcopy(base),owner=deepcopy(owner),native_execution=BACKEND,
        reference_unsharded_plan_sha256=original['plan_sha256'],human_outcomes_included=False,
        raw_human_records_included=False,human_supervised_connector=task=='3class',new_SNN_training=False,
        sensory_kind='prepared_evidence_capsule',connector_weights_changed=False,
        parameter_order=['recurrent_E_switch','recurrent_I_switch'],
        coverage=dict(scope='source0_same_input_true_OFF_control_R3',image_indices=ids,
            candidate_ids=[point['id']],candidate_owners={point['id']:[dict(owner,logical_candidate_id=point['id'])]},
            noisy_images=len(ids),native_repeats_per_image=3,native_data_paths=3*len(ids),
            logical_context_path_views=3*len(ids),full_presented_noisy_coverage=False,final_R10_confirmation=False),
        stream_pairing='Exact original repeats0/1/2,seed2026110201 and physical slots; cached matching full-ON paths are not new trials.',
        selection_policy='Controlled ownTRAIN ablation first; same input, ownTRAIN observer family and loss. No retrospective held selection.',
        limitation='This fixed-setting pilot does not establish superiority after equal model optimization or recurrent necessity.',
        independent_final_test=False,goal_complete=False)
    plan['plan_sha256']=fingerprint(plan);dispatch(plan);return plan


def dispatch(plan):
    validate_plan(plan);task=plan['task'];coverage=plan['coverage']
    if (task not in HEADS or plan['stage']!=STAGE or plan['native_execution']!=BACKEND
            or plan['neural_seed']!=NATIVE_SEED or plan['batch_size']!=20
            or plan['human_outcomes_included'] or plan['raw_human_records_included']
            or plan['human_supervised_connector']!=(task=='3class')
            or plan['new_SNN_training'] or plan['connector_weights_changed'] or plan['owner']['context']!='source_0'):
        raise ValueError('Declared full-neuron, no-new-connector ownTRAIN control required')
    point=candidate(task,plan['fixed_link_candidate']);ids=coverage['image_indices'];seen=set();controls=set();slots={}
    if ids!=sorted(set(ids)) or plan['candidates']!=[point] or coverage['candidate_ids']!=[point['id']]:
        raise ValueError('Candidate or image support changed')
    for batch in plan['batches']:
        if batch['index']<3:
            if (batch['setting']!=plan['reference_candidate'] or batch['setting']['circuit']!=RecurrenceCircuit().to_dict()
                    or batch['phase']!=('background_control','rotating_control','baseline_anchor')[batch['index']]):
                raise ValueError('Old full-ON replay/reference controls changed')
            continue
        if batch['setting']!=point:raise ValueError('Unregistered OFF physical/input setting')
        if batch['phase'] in ('background_control','rotating_control'):
            if batch['phase'] in controls:raise ValueError('Duplicated nominal control')
            controls.add(batch['phase']);continue
        if batch['phase']!=DATA_PHASE:raise ValueError('Foreign scored data phase')
        for slot,item in enumerate(batch['items']):
            if item is None:continue
            key=item['index'],item['repeat']
            if (key in seen or item['index'] not in ids or item['repeat'] not in (0,1,2)
                    or item['expected_slot']!=slot or item['split']!='test_noisy' or 'control' in item):
                raise ValueError('Image/repeat/slot identity changed')
            seen.add(key);slots.setdefault(item['index'],set()).add(slot)
    if (seen!={(i,r) for i in ids for r in range(3)} or any(len(s)!=3 for s in slots.values())
            or coverage['native_data_paths']!=len(seen) or controls!={'background_control','rotating_control'}):
        raise ValueError('Complete distinct-slot R3 and both controls required')
    return dict(batches_by_gpu={str(g):list(range(g,len(plan['batches']),2)) for g in (0,1)},
        replay_batch_index=2,replay_owner=0,native_plan_sha256=plan['plan_sha256'])


def native_seed_for_job(job):
    dispatch(job['native_plan'])
    if job['native_seed']!=NATIVE_SEED:raise ValueError('Original paired native seed required')
    return NATIVE_SEED


def reconstruct_plan(job,capsule):
    if (job.get('current_recurrence_image_v30') is not True or job['native_execution']!=BACKEND
            or job['required_GPU_workers']!=2 or job['human_supervised_connector']!=(job['tasks'][0]=='3class')
            or job['snn_training'] or job['human_data_uploaded']):raise ValueError('Explicit ablation scientific scope required')
    spec=job['recurrence_image_design'];plan=make_plan(capsule,job['tasks'][0],spec['reference'],spec['base'],spec['owner'],spec['image_indices'])
    if plan!=job['native_plan']:raise ValueError('Submitted native plan differs')
    return plan
