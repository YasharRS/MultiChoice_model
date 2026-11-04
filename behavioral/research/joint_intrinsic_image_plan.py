"""Full noisy coverage for one owned six-dimensional native objective call."""
from copy import deepcopy
from behavioral.pilot.common import fingerprint
from behavioral.pilot.gpu import validate_plan
from behavioral.research.current_noisy_r10 import make_plan as full_reference,NATIVE_SEED
from behavioral.research.wang_bo_plan import reference_items
from behavioral.research.joint_intrinsic_domain import circuit,key,ORDER
from decision.extended import ExtendedCircuit
from decision.synaptic_precision import SynapticCircuit

STAGE='six_intrinsic_full_noisy_source0_R1_v30'
DATA_PHASE='six_intrinsic_full_noisy_native_objective_R1'
BACKEND='two_gpu_six_intrinsic_full_noisy_v30'
HEADS={'3class':'9506e75dee5b07623b66fcde7646c6b8a285ff5203bb350a0c99e801ed1f8591',
       '4class':'03ab44a8d98c7a2e80d1847a450060a20842b4130fb01264c744c8b1fd7bc14c'}


def load_capsule(root,manifest_sha256,task,checkpoint_sha256):
    if task=='3class':
        from bridge.incumbent_wang_capsule import EvidenceCapsule
    elif task=='4class':
        from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule as EvidenceCapsule
    else:raise ValueError('Original independent three/fourchoice tasks only')
    return EvidenceCapsule(root,manifest_sha256,task,checkpoint_sha256)


def make_plan(capsule,task,spec):
    if task not in HEADS:raise ValueError('Original independent three/fourchoice tasks only')
    k=int(task[0]);n=180*k;case='source_0' if task=='3class' else 'causal-kernel'
    if spec['context']!='source_0' or spec['task']!=task or len(capsule.samples['test_noisy'])!=n or capsule.cases[case]['mapping_sha256']!=HEADS[task]:
        raise ValueError('Exact protected input and original owncontext required')
    point=circuit(spec['unit_point']);identity=key(task,'source_0',spec['unit_point'])
    if spec['parameter_key']!=identity:raise ValueError('Native objective parameter identity changed')
    reference=deepcopy(spec['reference_candidate']);reference['circuit']=ExtendedCircuit().to_dict()
    if (reference['evidence_case']!='causal-kernel' or reference['contrast']!=1
            or reference['gain']!=({'3class':16.,'4class':8.}[task]) or reference['window_ms']!=1000.
            or reference['mapping_sha256']!=capsule.cases['causal-kernel']['mapping_sha256']):
        raise ValueError('Keep the exact default visual raw-image replay interface')
    original=full_reference(capsule,task,reference,shard_index=0,shard_count=1)
    items=reference_items(original,0,n)
    candidate=dict(id='joint-'+identity[:12],gain=16. if k==3 else 8.,contrast=.25 if k==3 else 1.,
        window_ms=1000.,evidence_case=case,mapping_sha256=HEADS[task],circuit=point.to_dict())
    batches=deepcopy(spec['anchor_batches'])
    if len(batches)!=3:raise ValueError('Original background/rotating/old-image anchor required')
    for b in batches:b['setting']['circuit']=SynapticCircuit().to_dict()
    canonical_reference=deepcopy(reference);canonical_reference['circuit']=SynapticCircuit().to_dict()
    if any(b['setting']!=canonical_reference for b in batches):
        raise ValueError('All original controls and raw anchor must retain the exact default visual reference')
    for item in batches[2]['items']:
        if item is None:continue
        if 'control' in item or item['split']!='test_noisy' or item['repeat']!=0:
            raise ValueError('The original raw-image anchor is not an extra behavioral repetition')
        sample=capsule.samples['test_noisy'][item['index']]
        if any(item[name]!=sample[name] for name in ('source_id','label','noise_level')):
            raise ValueError('Original raw-image anchor metadata changed')
    for phase in ('background_control','rotating_control'):
        row=deepcopy(next(b for b in batches if b['phase']==phase));row.update(index=len(batches),setting=deepcopy(candidate));batches.append(row)
    ordered=[[] for _ in range(20)]
    for i in range(n):
        item=deepcopy(items[i]);item['role']='complete_presented_noisy_native_parameter_fit_R1'
        ordered[item['expected_slot']].append(item)
    for offset in range(max(map(len,ordered))):
        values=[values[offset] if offset<len(values) else None for values in ordered]
        batches.append(dict(index=len(batches),phase=DATA_PHASE,setting=deepcopy(candidate),items=values))
    plan=dict(schema='human_pilot_native_plan_v1',stage=STAGE,task=task,seed=1729,neural_seed=NATIVE_SEED,batch_size=20,
        batches=batches,candidates=[candidate],reference_candidate=deepcopy(batches[0]['setting']),native_execution=BACKEND,
        human_outcomes_included=False,raw_human_records_included=False,human_supervised_connector=k==3,
        connector_weights_changed=False,new_SNN_training=False,parameter_order=list(ORDER),
        point=dict(parameter_key=identity,unit_point=spec['unit_point'],method=spec['method']),
        owner=dict(context='source_0',task=task),coverage=dict(scope='all_presented_noisy_R1_six_intrinsic',
            image_indices=list(range(n)),noisy_images=n,source_images=36*k,candidate_ids=[candidate['id']],
            native_repeats_per_image=1,native_data_paths=n,full_presented_noisy_coverage=True,
            full_presented_stimulus_coverage=True,clean_images_simulated=0,final_R10_confirmation=False),
        interpretation='Fullnativeimagebank; onlyownTRAINhumanmask mayenter optimizer. R1screeningnotprecise perimagechoiceprobability orfinalR10.',goal_complete=False)
    plan['plan_sha256']=fingerprint(plan);dispatch(plan);return plan


def dispatch(plan):
    validate_plan(plan);c=plan['coverage'];task=plan['task']
    if task not in HEADS or len(plan['candidates'])!=1:raise ValueError('One parameter point in an original task required')
    n=180*int(task[0]);point=plan['candidates'][0];case='source_0' if task=='3class' else 'causal-kernel'
    identity=key(task,'source_0',plan['point']['unit_point'])
    if (plan['stage']!=STAGE or plan['native_execution']!=BACKEND
            or plan['neural_seed']!=NATIVE_SEED or c['native_data_paths']!=n or c['image_indices']!=list(range(n))
            or plan['human_outcomes_included'] or plan['raw_human_records_included']
            or plan['human_supervised_connector']!=(task=='3class') or plan['connector_weights_changed'] or plan['new_SNN_training']
            or plan['owner']!=dict(context='source_0',task=task) or plan['parameter_order']!=list(ORDER)
            or plan['point']['parameter_key']!=identity or point['id']!='joint-'+identity[:12]
            or not isinstance(plan['point']['method'],str) or not plan['point']['method']
            or point['mapping_sha256']!=HEADS[task] or point['circuit']!=circuit(plan['point']['unit_point']).to_dict()
            or (point['evidence_case'],point['gain'],point['contrast'],point['window_ms'])!=(case,16. if task=='3class' else 8.,.25 if task=='3class' else 1.,1000.)
            or c['native_repeats_per_image']!=1 or c['noisy_images']!=n or c['source_images']!=36*int(task[0])
            or c['candidate_ids']!=[point['id']] or not c['full_presented_noisy_coverage']
            or not c['full_presented_stimulus_coverage'] or c['clean_images_simulated']!=0 or c['final_R10_confirmation']):
        raise ValueError('Prospective complete native objective identity changed')
    seen=set();controls=set();source_noise={};metadata={}
    for b in plan['batches']:
        if b['index']<3:
            if (b['phase']!=('background_control','rotating_control','baseline_anchor')[b['index']]
                    or b['setting']!=plan['reference_candidate'] or b['setting']['circuit']!=SynapticCircuit().to_dict()):
                raise ValueError('Original default raw-anchor gate changed')
            continue
        if b['setting']!=point:raise ValueError('Another parameter point entered the job')
        if b['phase'] in ('background_control','rotating_control'):
            if b['phase'] in controls:raise ValueError('Duplicate nominal control')
            controls.add(b['phase']);continue
        if b['phase']!=DATA_PHASE:raise ValueError('Foreign phase')
        for slot,item in enumerate(b['items']):
            if item is None:continue
            if (item['index'] in seen or item['repeat']!=0 or item['expected_slot']!=slot
                    or item['split']!='test_noisy' or 'control' in item or not 0<=item['label']<int(task[0])):
                raise ValueError('Changed native image/repeat/slot alignment')
            seen.add(item['index'])
            source_noise.setdefault(item['source_id'],set()).add(item['noise_level'])
            metadata.setdefault(item['source_id'],set()).add(item['label'])
    if (seen!=set(range(n)) or controls!={'background_control','rotating_control'}
            or len(source_noise)!=36*int(task[0]) or any(v!={.68,.74,.8,.86,.92} for v in source_noise.values())
            or any(len(v)!=1 for v in metadata.values())):
        raise ValueError('Incomplete original stimulus coverage')
    return dict(batches_by_gpu={str(g):list(range(g,len(plan['batches']),2)) for g in (0,1)},
        replay_batch_index=2,replay_owner=0,native_plan_sha256=plan['plan_sha256'])


def native_seed_for_job(job):
    dispatch(job['native_plan'])
    if job['native_seed']!=NATIVE_SEED:raise ValueError('Paired original physical seed required')
    return NATIVE_SEED


def reconstruct_plan(job,capsule):
    if (job.get('current_joint_intrinsic_v30') is not True or job.get('snn_training') is not False
            or job.get('human_data_uploaded') is not False or job.get('required_GPU_workers')!=2
            or job.get('native_execution')!=BACKEND or job.get('native_seed')!=NATIVE_SEED
            or job.get('human_supervised_connector')!=(job['tasks'][0]=='3class')):
        raise ValueError('Explicit frozen six-intrinsic native execution required')
    plan=make_plan(capsule,job['tasks'][0],job['joint_intrinsic_design'])
    if plan!=job['native_plan']:raise ValueError('Immutable complete image plan changed')
    return plan
