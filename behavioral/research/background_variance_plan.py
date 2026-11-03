"""Two prospective mean-preserving noise points, original balanced paired R3.

Common image/parameter selection reads no human outcomes. Each source and all
its noise versions/repeats belong to one of three disjoint account shards.
Adaptive or report fitting later remains separate per original ownTRAIN fold.
"""
from copy import deepcopy
from behavioral.pilot.common import fingerprint
from behavioral.pilot.gpu import validate_plan
from behavioral.research.current_noisy_r10 import make_plan as reference_plan, NATIVE_SEED
from behavioral.research.wang_bo_plan import selected_indices, reference_items
from decision.extended import ExtendedCircuit
from decision.background_variance import BackgroundVarianceCircuit

STAGE = 'native_mean_preserving_background_variance_v29'
DATA_PHASE = 'background_variance_paired_R3_images'
BACKEND = 'two_gpu_background_variance_v29'
ETAS = (1.5,2.)


def setting(reference, eta):
    if (eta not in (1.,*ETAS) or reference['circuit'] != ExtendedCircuit().to_dict()
            or reference['evidence_case'] != 'causal-kernel' or reference['contrast'] != 1.
            or reference['window_ms'] != 1000.):
        raise ValueError('Only the registered noise factor on frozen W0 is allowed')
    result=deepcopy(reference)
    result.update(id={1.:'bgvar-reference',1.5:'bgvar-1p5',2.:'bgvar-2'}[eta],
        background_variance=dict(eta=float(eta)),
        circuit=BackgroundVarianceCircuit(background_jump_scale=eta).to_dict())
    return result


def shard_indices(capsule, shard):
    if type(shard) is not int or shard not in (0,1,2):
        raise ValueError('Exactly three source-disjoint account shards')
    ids=selected_indices(capsule)
    sources=set()
    for c in range(len(capsule.classes)):
        pool=sorted({capsule.samples['test_noisy'][i]['source_id'] for i in ids
                     if capsule.samples['test_noisy'][i]['label']==c})
        if len(pool)!=12:raise ValueError('Original twelve balanced pilot sources/class required')
        sources.update(pool[shard::3])
    return [i for i in ids if capsule.samples['test_noisy'][i]['source_id'] in sources]


def make_plan(capsule,task,reference,shard_index):
    if task not in ('3class','4class') or reference['gain']!={'3class':16.,'4class':8.}[task]:
        raise ValueError('Frozen task input gain required')
    base=reference_plan(capsule,task,reference,shard_index=0,shard_count=1)
    streams=[reference_items(base,r,len(capsule.samples['test_noisy'])) for r in (0,1,2)]
    ids=shard_indices(capsule,shard_index)
    anchor=setting(reference,1.)
    batches=deepcopy(base['batches'][:3])
    for b in batches:b['setting']=deepcopy(anchor)
    batches[2]['phase']='baseline_anchor'
    candidates=[setting(reference,eta) for eta in ETAS]
    for candidate in candidates:
        for b in base['batches'][:2]:
            control=deepcopy(b);control.update(index=len(batches),setting=deepcopy(candidate));batches.append(control)
        effect=deepcopy(batches[2]);effect.update(index=len(batches),phase='parameter_effect_anchor',setting=deepcopy(candidate));batches.append(effect)
        buckets={s:[] for s in range(20)}
        for repeat in (0,1,2):
            for index in ids:
                item=dict(streams[repeat][index],role='background_variance_R3')
                buckets[item['expected_slot']].append(item)
        for offset in range(max(map(len,buckets.values()))):
            items=[buckets[s][offset] if offset<len(buckets[s]) else None for s in range(20)]
            batches.append(dict(index=len(batches),phase=DATA_PHASE,setting=deepcopy(candidate),items=items))
    result=dict(schema='human_pilot_native_plan_v1',stage=STAGE,task=task,seed=1729,
        neural_seed=NATIVE_SEED,batch_size=20,batches=batches,candidates=candidates,
        reference_candidate=deepcopy(reference),reference_unsharded_plan_sha256=base['plan_sha256'],
        native_execution=BACKEND,human_outcomes_included=False,human_supervised_connector=False,
        raw_human_records_included=False,sensory_kind='prepared_evidence_capsule',
        parameter_order=['background_jump_scale'],candidate_values=list(ETAS),
        initial_design='Outcome-independent mean-preserving physical variance sensitivity; not a reused old BO history',
        coverage=dict(scope='balanced_native_background_variance_paired_R3',shard_index=shard_index,
            shard_count=3,candidate_ids=[c['id'] for c in candidates],image_indices=ids,
            source_images=4*int(task[0]),source_images_per_class=4,noisy_images=len(ids),
            native_repeats_per_image=3,native_data_paths=2*len(ids)*3,
            full_presented_noisy_coverage=False,final_R10_confirmation=False),
        stream_pairing='Actual reference seed2026110201/repeats0,1,2/exactslots. Different images/eta share streams; preserve clustering.',
        sensory_training_scope='Fixed visual TRAIN-only reference W0 and q95; no human rows/targets.',
        technical_controls_not_extra_data=True,goal_complete=False,independent_final_test=False)
    result['plan_sha256']=fingerprint(result);dispatch(result)
    return result


def dispatch(plan):
    validate_plan(plan)
    if (plan['stage']!=STAGE or plan['native_execution']!=BACKEND
            or plan['neural_seed']!=NATIVE_SEED or plan['human_supervised_connector']):
        raise ValueError('Explicit frozen input/native variance design required')
    ref=plan['reference_candidate'];known={s['id']:s for s in [setting(ref,1.),*[setting(ref,v) for v in ETAS]]}
    if plan['candidates']!=[setting(ref,v) for v in ETAS]:raise ValueError('Unregistered noise point')
    coverage=plan['coverage'];seen=set();controls={n:set() for n in known};effects=set()
    if coverage['shard_index'] not in (0,1,2) or coverage['shard_count']!=3:
        raise ValueError('Changed shard allocation')
    for b in plan['batches']:
        name=b['setting']['id']
        if b['setting']!=known.get(name):raise ValueError('A sensory or recurrent parameter changed')
        phase=b['phase']
        if phase in ('background_control','rotating_control'):
            if phase in controls[name]:raise ValueError('Duplicate control')
            controls[name].add(phase)
        elif phase=='baseline_anchor':
            if b['index']!=2 or name!='bgvar-reference':raise ValueError('Old raw-image anchor required')
        elif phase=='parameter_effect_anchor':
            if name=='bgvar-reference' or name in effects or b['items']!=plan['batches'][2]['items']:
                raise ValueError('Parameter sensitivity must use the old identical image/slots')
            effects.add(name)
        elif phase==DATA_PHASE:
            if name=='bgvar-reference':raise ValueError('Cached reference cannot become new data')
            for slot,item in enumerate(b['items']):
                if item is None:continue
                key=name,item['index'],item['repeat']
                if (key in seen or item['index'] not in coverage['image_indices']
                        or item['repeat'] not in (0,1,2) or slot!=item['expected_slot']
                        or item['split']!='test_noisy' or 'control' in item):
                    raise ValueError('Duplicated or misaligned image/repeat/slot')
                seen.add(key)
        else:raise ValueError('Unexpected phase')
    expected={(s['id'],i,r) for s in plan['candidates'] for i in coverage['image_indices'] for r in (0,1,2)}
    if (seen!=expected or len(seen)!=coverage['native_data_paths']
            or effects!={c['id'] for c in plan['candidates']}
            or any(v!={'background_control','rotating_control'} for v in controls.values())):
        raise ValueError('Full R3/technical control coverage required')
    return dict(batches_by_gpu={str(g):list(range(g,len(plan['batches']),2)) for g in (0,1)},
        replay_batch_index=2,replay_owner=0,native_plan_sha256=plan['plan_sha256'])


def native_seed_for_job(job):
    dispatch(job['native_plan'])
    if job.get('native_seed')!=NATIVE_SEED:raise ValueError('Original physical seed required')
    return NATIVE_SEED


def reconstruct_plan(job,capsule):
    if (job.get('current_background_variance_v29') is not True
            or job.get('native_execution')!=BACKEND or job.get('required_GPU_workers')!=2
            or job.get('circuit_variant')!='background_variance_runtime_v1'
            or job.get('recurrent_fitting') is not True
            or any(job.get(k) is not False for k in ('snn_training','human_data_uploaded','human_supervised_connector'))):
        raise ValueError('Declared full native mean-preserving background variance stage required')
    native_seed_for_job(job);p=job['native_plan']
    result=make_plan(capsule,job['tasks'][0],p['reference_candidate'],p['coverage']['shard_index'])
    if result!=p:raise ValueError('Exact common parameter/source/slot plan changed')
    return result
