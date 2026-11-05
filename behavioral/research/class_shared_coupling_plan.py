"""Separate native R1 identity for a human-TRAIN class-shared connection.

The parent intrinsic point and readout are fixed. Legacy fixed-head/six-variable
histories cannot be used as this family's search history. All original physical
image slots are retained; raw-reference and fixed-parent anchors add no data.
"""
from copy import deepcopy
from behavioral.pilot.common import fingerprint
from behavioral.pilot.gpu import validate_plan
from behavioral.research.current_noisy_r10 import make_plan as reference_plan, NATIVE_SEED
from behavioral.research.wang_bo_plan import reference_items
from bridge.class_shared_coupling_capsule import ClassSharedEvidenceCapsule, CASE, ORDER
from decision.extended import ExtendedCircuit
from decision.synaptic_precision import SynapticCircuit

STAGE = 'class_shared_coupling_full_noisy_source0_R1_v33'
DATA_PHASE = 'class_shared_coupling_actual_native_R1'
BACKEND = 'two_gpu_class_shared_coupling_v33'
PARENT_PHASE = 'fixed_parent_native_anchor'


def key(capsule):
    m = capsule.manifest
    return fingerprint(dict(schema=STAGE, task=m['task'], context=m['context'],
        effective_mapping_sha256=m['mapping_sha256'], parent=m['parent'],
        TRAIN_signature=m['TRAIN_signature'], parameters=m['parameters']))


def load_capsule(root, digest, task, checkpoint):
    return ClassSharedEvidenceCapsule(root, digest, task, checkpoint)


def make_plan(capsule, task, spec):
    if (task not in ('3class','4class') or spec['task'] != task or spec['context'] != 'source_0'
            or capsule.task != task or spec['parameter_key'] != key(capsule)
            or spec['parameters'] != capsule.settings):
        raise ValueError('Bound explicit shared connection and ownTRAIN task required')
    k = int(task[0]); n = 180*k; m = capsule.manifest
    if len(capsule.samples['test_noisy']) != n:
        raise ValueError('All presented noisy images required')
    reference = deepcopy(spec['reference_candidate'])
    reference['circuit'] = ExtendedCircuit().to_dict()
    if (reference['evidence_case'] != 'causal-kernel' or reference['contrast'] != 1.
            or reference['gain'] != (16. if k==3 else 8.) or reference['window_ms'] != 1000.
            or reference['mapping_sha256'] != capsule.base.cases['causal-kernel']['mapping_sha256']):
        raise ValueError('Original guarded visual replay input required')
    original = reference_plan(capsule.base, task, reference, shard_index=0, shard_count=1)
    items = reference_items(original, 0, n)
    candidate = dict(id='coupling-'+key(capsule)[:12], gain=16. if k==3 else 8.,
        contrast=1., window_ms=1000., evidence_case=CASE,
        mapping_sha256=m['mapping_sha256'], circuit=deepcopy(m['parent']['circuit']))
    batches = deepcopy(spec['anchor_batches'])
    if len(batches) != 3:
        raise ValueError('Original default controls and visual actual-image replay required')
    for b in batches: b['setting']['circuit'] = SynapticCircuit().to_dict()
    fixed_reference = deepcopy(reference); fixed_reference['circuit'] = SynapticCircuit().to_dict()
    if any(b['setting'] != fixed_reference for b in batches):
        raise ValueError('Default visual anchor may not change')
    parent = deepcopy(spec['parent_anchor_batch'])
    parent.update(index=3, phase=PARENT_PHASE)
    expected = dict(gain=candidate['gain'], contrast=m['parent']['contrast'], window_ms=1000.,
        evidence_case=m['parent']['case'], mapping_sha256=m['parent']['mapping_sha256'],
        circuit=m['parent']['circuit'])
    if {n:parent['setting'][n] for n in expected} != expected:
        raise ValueError('Actual qualified parent anchor input/circuit differs')
    for slot, item in enumerate(parent['items']):
        if item is None: continue
        if ('control' in item or item['split'] != 'test_noisy' or item['repeat'] != 0
                or item['expected_slot'] != slot):
            raise ValueError('Parent replay cannot add behavioral paths or change slots')
        sample = capsule.samples['test_noisy'][item['index']]
        if any(item[n] != sample[n] for n in ('source_id','label','noise_level')):
            raise ValueError('Parent replay image metadata differs')
    batches.append(parent)
    for phase in ('background_control','rotating_control'):
        row = deepcopy(next(b for b in batches[:2] if b['phase']==phase))
        row.update(index=len(batches), setting=deepcopy(candidate)); batches.append(row)
    ordered = [[] for _ in range(20)]
    for i in range(n):
        item = deepcopy(items[i]); item['role'] = 'actual_class_shared_coupling_full_noisy_R1'
        ordered[item['expected_slot']].append(item)
    for offset in range(max(map(len,ordered))):
        values = [rows[offset] if offset<len(rows) else None for rows in ordered]
        batches.append(dict(index=len(batches), phase=DATA_PHASE, setting=deepcopy(candidate), items=values))
    plan = dict(schema='human_pilot_native_plan_v1', stage=STAGE, task=task, seed=1729,
        neural_seed=NATIVE_SEED, batch_size=20, batches=batches, candidates=[candidate],
        reference_candidate=deepcopy(batches[0]['setting']), native_execution=BACKEND,
        human_outcomes_included=False, raw_human_records_included=False,
        human_supervised_connector=True, connector_weights_changed=True, new_SNN_training=False,
        intrinsic_parameters_fitted_in_this_block=False, parameter_order=list(ORDER),
        point=dict(parameter_key=key(capsule), parameters=capsule.settings, method=spec['method']),
        parent=dict(anchor=deepcopy(spec['parent_anchor']), setting=deepcopy(parent['setting'])),
        owner=dict(context='source_0',task=task), effective_mapping_sha256=m['mapping_sha256'],
        TRAIN_signature=m['TRAIN_signature'], frozen_checkpoint_sha256=m['identity']['checkpoint_sha256'],
        coverage=dict(scope='all_presented_noisy_R1_shared_coupling', image_indices=list(range(n)),
            noisy_images=n, source_images=36*k, candidate_ids=[candidate['id']], native_repeats_per_image=1,
            native_data_paths=n, full_presented_noisy_coverage=True, full_presented_stimulus_coverage=True,
            clean_images_simulated=0, final_R10_confirmation=False),
        control_scope='Direct nominal class-rate circuit controls bypass the learned image transfer; not an end-to-end image quality test.',
        interpretation='New human-TRAIN class-shared family. Only ownTRAIN may enter fitting. R1 pilot, not ten-fold validation, finalR10 or accepted human fit.',
        goal_complete=False)
    plan['plan_sha256'] = fingerprint(plan); dispatch(plan); return plan


def dispatch(plan):
    validate_plan(plan); task=plan['task']; k=int(task[0]); c=plan['coverage']; point=plan['candidates'][0]
    if (task not in ('3class','4class') or plan['stage']!=STAGE or plan['native_execution']!=BACKEND
            or len(plan['candidates'])!=1 or plan['neural_seed']!=NATIVE_SEED
            or not plan['human_supervised_connector'] or not plan['connector_weights_changed']
            or plan['new_SNN_training'] or plan['intrinsic_parameters_fitted_in_this_block']
            or plan['raw_human_records_included'] or plan['parameter_order']!=list(ORDER)
            or plan['owner']!=dict(context='source_0',task=task)
            or point['id']!='coupling-'+plan['point']['parameter_key'][:12]
            or point['mapping_sha256']!=plan['effective_mapping_sha256']
            or (point['evidence_case'],point['gain'],point['contrast'],point['window_ms'])!=(CASE,16. if k==3 else 8.,1.,1000.)
            or point['circuit']!=plan['parent']['setting']['circuit']
            or c['native_data_paths']!=180*k or c['image_indices']!=list(range(180*k))
            or c['candidate_ids']!=[point['id']] or c['native_repeats_per_image']!=1
            or c['noisy_images']!=180*k or c['source_images']!=36*k
            or not c['full_presented_noisy_coverage'] or not c['full_presented_stimulus_coverage']
            or c['clean_images_simulated']!=0 or c['final_R10_confirmation']
            or not plan['point']['method']):
        raise ValueError('Explicit fixed-parent shared-coupling scope changed')
    from bridge.class_shared_coupling_capsule import parameters
    parameters(plan['point']['parameters'])
    SynapticCircuit.from_dict(point['circuit'])
    seen=set(); source_noise={}; source_labels={}; control_phases=[]
    for b in plan['batches']:
        i=b['index']
        if i<3:
            if (b['phase']!=('background_control','rotating_control','baseline_anchor')[i]
                    or b['setting']!=plan['reference_candidate'] or b['setting']['circuit']!=SynapticCircuit().to_dict()):
                raise ValueError('Original visual/default physical replay changed')
            continue
        if i==3:
            if b['phase']!=PARENT_PHASE or b['setting']!=plan['parent']['setting']:
                raise ValueError('Fixed parent actual input replay changed')
            continue
        if b['setting']!=point: raise ValueError('Foreign connection/circuit entered native job')
        if i in (4,5):
            if b['phase']!=('background_control','rotating_control')[i-4]:
                raise ValueError('Nominal direct circuit control changed')
            control_phases.append(b['phase']);continue
        if b['phase']!=DATA_PHASE: raise ValueError('Unregistered native phase')
        for slot,item in enumerate(b['items']):
            if item is None: continue
            if (type(item['index']) is not int or item['index'] in seen or item['repeat']!=0
                    or item['expected_slot']!=slot or item['split']!='test_noisy'
                    or 'control' in item or not 0<=item['label']<k):
                raise ValueError('Image/repeat/physical-slot alignment changed')
            seen.add(item['index']); source_noise.setdefault(item['source_id'],set()).add(item['noise_level'])
            source_labels.setdefault(item['source_id'],set()).add(item['label'])
    if (seen!=set(range(180*k)) or control_phases!=['background_control','rotating_control']
            or len(source_noise)!=36*k or any(v!={.68,.74,.8,.86,.92} for v in source_noise.values())
            or any(len(v)!=1 for v in source_labels.values())):
        raise ValueError('Incomplete original noisy image coverage')
    return dict(batches_by_gpu={str(g):list(range(g,len(plan['batches']),2)) for g in (0,1)},
        replay_batch_index=2, replay_owner=0, parent_anchor_batch_index=3,
        native_plan_sha256=plan['plan_sha256'])


def native_seed_for_job(job):
    dispatch(job['native_plan'])
    if job['native_seed']!=NATIVE_SEED: raise ValueError('Paired original physical seed required')
    return NATIVE_SEED


def reconstruct_plan(job,capsule):
    if (job.get('class_shared_coupling_v33') is not True or job.get('coupling_fitting') is not True
            or job.get('recurrent_fitting') is not False or job.get('snn_training') is not False
            or job.get('human_data_uploaded') is not False or job.get('required_GPU_workers')!=2
            or job.get('human_supervised_connector') is not True or job.get('native_execution')!=BACKEND
            or job.get('native_seed')!=NATIVE_SEED):
        raise ValueError('Separate explicit supervised connection execution required')
    actual=make_plan(capsule,job['tasks'][0],job['class_shared_coupling_design'])
    if actual!=job['native_plan']: raise ValueError('Immutable effective connection or native plan changed')
    return actual
