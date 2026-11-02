"""Two fixed additional native streams, paired to cached reference repeats1/2.

R1 is reused, not rerun. Rotated replica slots provide independent streams for
the same image under the exact cached R10 protocol. Different images/conditions
reuse streams; uncertainty must retain that clustering. No new parameter point.
"""
from copy import deepcopy
from behavioral.pilot.common import fingerprint
from behavioral.pilot.gpu import validate_plan
from behavioral.research.current_noisy_r10 import make_plan as reference_plan,NATIVE_SEED
from behavioral.research.drive_time_native_plan import selected_indices
from behavioral.research.drive_matched_native_plan import verify_training_gain

STAGE='fixed_parameter_source_TRAIN_MC_precision_R3'
DATA_PHASE='native_precision_TRAIN_R3_extension'
BACKEND='two_gpu_fixed_parameter_precision_v1'


def reference_items(base,repeat,n):
    rows={}
    for batch in base['batches'][2:]:
        for slot,item in enumerate(batch['items']):
            if item is None or item['repeat']!=repeat:continue
            if item['index'] in rows or item['expected_slot']!=slot:raise ValueError('Changed reference repeat/slot')
            rows[item['index']]=deepcopy(item)
    if set(rows)!=set(range(n)):raise ValueError('Full exact reference repetition required')
    return rows


def make_plan(capsule,task,reference,contexts,gains,*,repeat,gain_rule):
    if task not in ('3class','4class') or repeat not in (1,2) or type(repeat) is not int:
        raise ValueError('Only fixed additional reference repeats1/2')
    if gain_rule not in ('original','mean_matched') or (task=='4class' and gain_rule!='mean_matched'):
        raise ValueError('Only registered frozen gain variants')
    family={'3class':'drive_time','4class':'full'}[task]
    if contexts!=['source_'+str(i)+'__'+family for i in range(5)] or set(gains)!=set(contexts):
        raise ValueError('Exactly the five original source contexts, no selected subset')
    if (reference.get('evidence_case')!='causal-kernel' or reference.get('gain')!={'3class':16.,'4class':8.}[task]
            or reference.get('window_ms')!=1000. or reference.get('contrast')!=1.):
        raise ValueError('Original fixed visual reference required')
    base=reference_plan(capsule,task,reference,shard_index=0,shard_count=1)
    n=len(capsule.samples['test_noisy']);streams=[reference_items(base,r,n) for r in (0,1,2)]
    if any(len({s[i]['expected_slot'] for s in streams})!=3 for i in range(n)):
        raise ValueError('Same-image native streams must be distinct; never count R1 again')
    items=streams[repeat];batches=deepcopy(base['batches'][:3]);batches[2]['phase']='baseline_anchor'
    candidates=[];indices={}
    for name in contexts:
        gain=float(gains[name])
        if gain_rule=='mean_matched':verify_training_gain(capsule,name,reference,gain)
        elif gain!=reference['gain']:raise ValueError('Original gain may not be optimized')
        ids=selected_indices(capsule,name,task);indices[name]=ids
        if len(ids)!=15*len(capsule.classes):raise ValueError('Same three sources/class and all five noises required')
        setting=deepcopy(reference);setting.update(id='precision-'+gain_rule+'-'+name,evidence_case=name,
            mapping_sha256=capsule.cases[name]['mapping_sha256'],gain=gain);candidates.append(setting)
        buckets={s:[] for s in range(20)}
        for i in ids:buckets[items[i]['expected_slot']].append(items[i])
        for offset in range(max(map(len,buckets.values()))):
            values=[None]*20
            for slot,rows in buckets.items():
                if offset<len(rows):values[slot]=dict(rows[offset],role='fixed_parameter_source_TRAIN_precision_extension')
            batches.append(dict(index=len(batches),phase=DATA_PHASE,setting=deepcopy(setting),items=values))
    plan=dict(schema='human_pilot_native_plan_v1',stage=STAGE,task=task,seed=1729,neural_seed=NATIVE_SEED,batch_size=20,
        batches=batches,candidates=candidates,reference_candidate=deepcopy(reference),reference_unsharded_plan_sha256=base['plan_sha256'],
        reference_repeat=repeat,gain_rule=gain_rule,calibrated_gain_by_context={c:float(gains[c]) for c in contexts},
        human_outcomes_included=False,human_supervised_connector=True,raw_human_records_included=False,
        sensory_kind='prepared_evidence_capsule',sensory_training_scope='frozen_human_TRAIN_heads_fixed_parameter_precision_only',native_execution=BACKEND,
        coverage=dict(scope='source_TRAIN_fixed_parameter_MC_precision_only',contexts=list(contexts),image_indices_by_context=indices,
            source_images_per_head=3*len(capsule.classes),noisy_images_per_head=15*len(capsule.classes),
            native_data_paths=sum(map(len,indices.values())),new_reference_repeat=repeat,new_native_repeats_per_image_per_head=1,
            combined_R3_requires_cached_R1_and_both_extensions=True,full_presented_noisy_coverage=False,final_R10_confirmation=False),
        reference_fallback='Use actual cached reference repeats0,1,2, never an R10 average or generated response.',
        stream_pairing='Exact cached reference seed and per-repeat slot. Counterfactual conditions and different images reuse streams; cluster accordingly.',
        goal_complete=False,independent_final_test=False)
    plan['plan_sha256']=fingerprint(plan);dispatch(plan);return plan


def dispatch(plan):
    validate_plan(plan)
    if plan['stage']!=STAGE or plan['native_execution']!=BACKEND or plan['neural_seed']!=NATIVE_SEED or plan['reference_repeat'] not in (1,2):
        raise ValueError('Explicit fixed source-precision plan required')
    reference=plan['reference_candidate'];known={c['id']:c for c in plan['candidates']};seen={c['evidence_case']:set() for c in plan['candidates']}
    for b in plan['batches']:
        if b['phase']==DATA_PHASE:
            s=deepcopy(b['setting']);name=s['evidence_case']
            if s!=known.get(s['id']) or s['gain']!=plan['calibrated_gain_by_context'][name]:raise ValueError('Changed frozen head/gain')
            for key in ('id','evidence_case','mapping_sha256','gain'):s[key]=reference[key]
            if s!=reference:raise ValueError('No circuit/contrast/timing parameter search allowed')
            for slot,item in enumerate(b['items']):
                if item is None:continue
                if item['repeat']!=plan['reference_repeat'] or item['expected_slot']!=slot or item['index'] in seen[name]:
                    raise ValueError('Changed/duplicated stream or a cached R1 counted as new')
                seen[name].add(item['index'])
        elif b['phase'] not in ('background_control','rotating_control','baseline_anchor') or b['setting']!=reference:
            raise ValueError('Old canonical controls/anchor must remain exact')
    if {n:sorted(v) for n,v in seen.items()}!=plan['coverage']['image_indices_by_context']:raise ValueError('Precision coverage differs')
    if plan['batches'][2]['phase']!='baseline_anchor':raise ValueError('Old actual spike replay required')
    return dict(batches_by_gpu={str(g):list(range(g,len(plan['batches']),2)) for g in (0,1)},
        replay_batch_index=2,replay_owner=0,native_plan_sha256=plan['plan_sha256'])


def native_seed_for_job(job):
    dispatch(job['native_plan'])
    if job.get('native_seed')!=NATIVE_SEED:raise ValueError('Preserved reference physical seed required')
    return NATIVE_SEED


def reconstruct_plan(job,capsule):
    if job.get('native_execution')!=BACKEND or job.get('required_GPU_workers')!=2 or any(job.get(k) is not False for k in ('recurrent_fitting','snn_training','human_data_uploaded')):
        raise ValueError('Full fixed Wang and frozen human-TRAIN evidence required')
    native_seed_for_job(job);p=job['native_plan']
    actual=make_plan(capsule,job['tasks'][0],p['reference_candidate'],p['coverage']['contexts'],p['calibrated_gain_by_context'],repeat=p['reference_repeat'],gain_rule=p['gain_rule'])
    if actual!=p:raise ValueError('Frozen repeat/head/input/slot plan differs')
    return actual
