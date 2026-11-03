"""Prospective full-Wang Sobol initialization; visual-only frozen connector.

No human outcomes or fit scores enter these points or source selection. The
subsequent GP history is separate for every original human outerTRAIN context.
"""
from copy import deepcopy
import hashlib
from behavioral.pilot.common import fingerprint
from behavioral.pilot.gpu import validate_plan
from behavioral.research.current_noisy_r10 import make_plan as reference_plan, NATIVE_SEED
from decision.extended import ExtendedCircuit

STAGE='native_Wang_BO_initial_points_v29'
DATA_PHASE='Wang_BO_initial_R3_images'
BACKEND='two_gpu_native_Wang_BO_v29'
BOUNDS=((-2.,1.),(.0625,1.),(1.4,1.9),(.75,1.25))
PARAMETERS=('log2_gain_multiplier','contrast','w_plus','inhibition_scale')
# scipy.stats.qmc.Sobol(4,scramble=True,seed=0).random_base2(3), saved
# explicitly so portable workers do not depend on a different SciPy RNG API.
UNIT_POINTS=(
(.8505854671820998,.9313660049811006,.36271759029477835,.36455016024410725),
(.4420024938881397,.48888443037867546,.6360237915068865,.9242593152448535),
(.007640637457370758,.5392799573019147,.15397841669619083,.22258308809250593),
(.6618094397708774,.098751500248909,.849157034419477,.5359553340822458),
(.5971338795498013,.6860420778393745,.5651584668084979,.694798213429749),
(.18855567835271358,.2379447938874364,.4322396796196699,.0002613849937915802),
(.2522964868694544,.7959015853703022,.9184279348701239,.8299307785928249),
(.9064700538292527,.34585116896778345,.08238864224404097,.39735776651650667))


def initial_candidates(reference):
    if reference['evidence_case']!='causal-kernel' or reference['contrast']!=1. or reference['window_ms']!=1000.:
        raise ValueError('Exact visual-only reference required')
    result=[]
    for i,u in enumerate(UNIT_POINTS):
        values=[lo+v*(hi-lo) for v,(lo,hi) in zip(u,BOUNDS)]
        params=ExtendedCircuit.from_dict(dict(reference['circuit'],w_plus=values[2],inhibition_scale=values[3]))
        c=deepcopy(reference);c.update(id=f'bo-init-{i:02d}',gain=reference['gain']*2**values[0],contrast=values[1],circuit=params.to_dict())
        result.append(c)
    return result


def selected_indices(capsule):
    samples=capsule.samples['test_noisy'];selected=set()
    for c in range(len(capsule.classes)):
        sources=sorted({s['source_id'] for s in samples if s['label']==c},
            key=lambda x:hashlib.sha256(('Wang-BO-v29|seed0|'+x).encode()).hexdigest())
        if len(sources)!=36:raise ValueError('All36original sources/class required')
        selected.update(sources[:12])
    ids=[i for i,s in enumerate(samples) if s['source_id'] in selected]
    if len(ids)!=60*len(capsule.classes):raise ValueError('Twelve balanced sources/class, all five noises')
    return ids


def reference_items(base,repeat,n):
    result={}
    for batch in base['batches'][2:]:
        for slot,item in enumerate(batch['items']):
            if item is None or item['repeat']!=repeat:continue
            if item['index'] in result or item['expected_slot']!=slot:raise ValueError('Reference stream changed')
            result[item['index']]=deepcopy(item)
    if set(result)!=set(range(n)):raise ValueError('Complete native reference repetition required')
    return result


def make_plan(capsule,task,reference,shard_index,shard_count=3):
    if task not in ('3class','4class') or shard_count!=3 or shard_index not in (0,1,2):
        raise ValueError('Exactly three disjoint initial-point shards/task')
    if reference['gain']!={'3class':16.,'4class':8.}[task]:raise ValueError('Original native gain changed')
    base=reference_plan(capsule,task,reference,shard_index=0,shard_count=1)
    streams=[reference_items(base,r,len(capsule.samples['test_noisy'])) for r in (0,1,2)]
    ids=selected_indices(capsule)
    if any(len({streams[r][i]['expected_slot'] for r in (0,1,2)})!=3 for i in ids):
        raise ValueError('Each image must use three distinct actual reference slots')
    batches=deepcopy(base['batches'][:3]);batches[2]['phase']='baseline_anchor'
    candidates=[c for i,c in enumerate(initial_candidates(reference)) if i%3==shard_index]
    for candidate in candidates:
        for control in base['batches'][:2]:
            b=deepcopy(control);b.update(index=len(batches),setting=deepcopy(candidate));batches.append(b)
        buckets={slot:[] for slot in range(20)}
        for repeat in (0,1,2):
            for i in ids:
                item=dict(streams[repeat][i],role='native_Wang_BO_initial_paired_R3')
                buckets[item['expected_slot']].append(item)
        for offset in range(max(map(len,buckets.values()))):
            items=[buckets[s][offset] if offset<len(buckets[s]) else None for s in range(20)]
            batches.append(dict(index=len(batches),phase=DATA_PHASE,setting=deepcopy(candidate),items=items))
    plan=dict(schema='human_pilot_native_plan_v1',stage=STAGE,task=task,seed=1729,
        neural_seed=NATIVE_SEED,batch_size=20,batches=batches,candidates=candidates,
        reference_candidate=deepcopy(reference),reference_unsharded_plan_sha256=base['plan_sha256'],
        native_execution=BACKEND,human_outcomes_included=False,human_supervised_connector=False,
        raw_human_records_included=False,sensory_kind='prepared_evidence_capsule',
        sensory_training_scope='fixed_visual_TRAIN_only_reference_connector',
        parameter_order=list(PARAMETERS),bounds=[list(b) for b in BOUNDS],
        initial_design=dict(method='scrambled_Sobol',seed=0,count=8,unit_points=[list(u) for u in UNIT_POINTS],
            GP_adaptive_proposals_started=False,selection_from_human_outcomes=False),
        coverage=dict(scope='native_Wang_BO_initial_points_balanced_R3_only',shard_index=shard_index,shard_count=3,
            candidate_ids=[c['id'] for c in candidates],image_indices=ids,source_images=12*len(capsule.classes),
            noisy_images=len(ids),native_repeats_per_image=3,native_data_paths=len(candidates)*len(ids)*3,
            full_presented_noisy_coverage=False,final_R10_confirmation=False),
        stream_pairing='Seed2026110201 and cached reference repeats0/1/2 with exact rotated slots; different images and candidate conditions reuse streams. Cluster uncertainty accordingly.',
        controls='Every point has its own background and rotating-preference controls; first three canonical batches preserve the exact reference controls and old raw-image anchor.',
        goal_complete=False,independent_final_test=False)
    plan['plan_sha256']=fingerprint(plan);dispatch(plan);return plan


def dispatch(plan):
    validate_plan(plan)
    if (plan['stage']!=STAGE or plan['native_execution']!=BACKEND or plan['neural_seed']!=NATIVE_SEED
            or plan['human_outcomes_included'] or plan['human_supervised_connector']):
        raise ValueError('Explicit human-free initial-point native plan required')
    reference=plan['reference_candidate'];coverage=plan['coverage'];known={c['id']:c for c in plan['candidates']}
    expected=[c for i,c in enumerate(initial_candidates(reference)) if i%3==coverage['shard_index']]
    if expected!=plan['candidates'] or coverage['shard_count']!=3:raise ValueError('Changed initial point/shard')
    seen=set();controls={name:set() for name in known}
    for b in plan['batches']:
        setting=b['setting']
        if b['index']<3:
            if setting!=reference or b['phase']!=('background_control','rotating_control','baseline_anchor')[b['index']]:
                raise ValueError('Reference controls/actual anchor changed')
            continue
        if setting!=known.get(setting['id']):raise ValueError('Unregistered candidate')
        if b['phase'] in ('background_control','rotating_control'):
            if b['phase'] in controls[setting['id']]:raise ValueError('Repeated control batch')
            controls[setting['id']].add(b['phase']);continue
        if b['phase']!=DATA_PHASE:raise ValueError('Unexpected phase')
        for slot,item in enumerate(b['items']):
            if item is None:continue
            key=setting['id'],item['index'],item['repeat']
            if (key in seen or item['index'] not in coverage['image_indices'] or item['repeat'] not in (0,1,2)
                    or item['expected_slot']!=slot or item['split']!='test_noisy' or 'control' in item):
                raise ValueError('Duplicated/misaligned image/repeat/slot')
            seen.add(key)
    required={(c,i,r) for c in known for i in coverage['image_indices'] for r in (0,1,2)}
    if (seen!=required or len(seen)!=coverage['native_data_paths']
            or any(v!={'background_control','rotating_control'} for v in controls.values())):
        raise ValueError('Point data/control coverage incomplete')
    return dict(batches_by_gpu={str(g):list(range(g,len(plan['batches']),2)) for g in (0,1)},
        replay_batch_index=2,replay_owner=0,native_plan_sha256=plan['plan_sha256'])


def native_seed_for_job(job):
    dispatch(job['native_plan'])
    if job.get('native_seed')!=NATIVE_SEED:raise ValueError('Reference physical seed required')
    return NATIVE_SEED


def reconstruct_plan(job,capsule):
    if (job.get('current_Wang_BO_initial_v29') is not True or job.get('native_execution')!=BACKEND
            or job.get('required_GPU_workers')!=2 or job.get('recurrent_fitting') is not True
            or any(job.get(k) is not False for k in ('snn_training','human_data_uploaded','human_supervised_connector'))):
        raise ValueError('Explicit full native parameter-search/frozen visual-only evidence scope required')
    native_seed_for_job(job);p=job['native_plan']
    actual=make_plan(capsule,job['tasks'][0],p['reference_candidate'],p['coverage']['shard_index'])
    if actual!=p:raise ValueError('Input/parameter/stream plan changed')
    return actual
