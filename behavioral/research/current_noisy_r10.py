"""Full presented-stimulus repetitions of the already locked trained model.

Only native sampling changes. Keep the legacy repeated-stage dispatcher while
declaring full noisy coverage explicitly. Clean images are not human trials.
"""
from __future__ import annotations
from collections import defaultdict
from copy import deepcopy
from behavioral.pilot.common import fingerprint
from behavioral.research.locked_full_pilot import make_plan as validate_locked_model
from behavioral.research.repeated_subset_plan import make_subset_plan
from behavioral.research.case_locked_readout import require_row_policy,validate_policy

NATIVE_SEED=2026110201
PHASE='full_current_noisy_repeated_evaluation'


def make_plan(capsule,task,candidate,*,shard_index,shard_count):
    validate_locked_model(capsule,task,candidate,neural_seed=NATIVE_SEED)
    k=int(task[0]);sources=sorted({r['source_id'] for r in capsule.samples['test_noisy']})
    if len(sources)!=36*k:raise ValueError('All original source images required')
    p=make_subset_plan(capsule,task,candidate,sources,repeats=10,shard_index=shard_index,
        shard_count=shard_count,neural_seed=NATIVE_SEED)
    for batch in p['batches'][2:]:
        batch['phase']=PHASE
        for item in batch['items']:
            if item is not None:item['role']='full_current_noisy_R10'
    p['coverage'].update(scope='all_presented_noisy_R10',full_evaluation=True,
        source_images=36*k,noisy_images=180*k,clean_images_simulated=0,
        complete_coverage_requires_all_shards=True,final_R10_confirmation=False)
    p.update(confirmation_scope='All presented noisy stimuli; actualR10 is established only by verified disjoint shard union.',
        current_trained_R10=True,goal_complete=False,
        native_random_policy='One fresh seed; each image rotates through10 distinct replica slots. Same seed/slot streams are reused across different images and shards. Repeated controls and serial/concurrent replays are not extra independent observations.',
        neural_uncertainty_policy='Cluster native uncertainty by actual(seed,slot) streams; do not treat12600paths as independent human observations or report-layer quadrature as neural repetitions.')
    p.pop('plan_sha256');p['plan_sha256']=fingerprint(p)
    return p


def reconstruct_plan(job,capsule):
    if (job.get('current_trained_R10') is not True or job.get('recurrent_fitting') is not False
            or job.get('snn_training') is not False or job.get('human_data_uploaded') is not False
            or job.get('native_seed')!=NATIVE_SEED or job.get('required_GPU_workers')!=2
            or job.get('native_execution')!='two_gpu_case_policy_v1'):
        raise ValueError('Exact fixed-model two-deviceR10 scope required')
    validate_policy(job['decision_readout']);p=job['native_plan'];c=p['coverage']
    if len(p['candidates'])!=1:raise ValueError('This confirmation cannot select a new model')
    actual=make_plan(capsule,job['tasks'][0],p['candidates'][0],
        shard_index=c['shard_index'],shard_count=c['shard_count'])
    if actual!=p:raise ValueError('Full noisy image/repeat/slot/shard plan differs')
    return actual


def validate_rows(rows,capsule,candidate,policy,plan):
    """Reconcile actual paths against every exact scheduled image/repeat/slot."""
    validate_policy(policy)
    expected={}
    for batch in plan['batches'][2:]:
        for slot,item in enumerate(batch['items']):
            if item is not None:expected[(item['index'],item['repeat'])]=(batch['index'],slot,item)
    seen=set();paths=set();streams=defaultdict(set)
    for row in rows:
        if row['phase']!=PHASE:continue
        key=row['index'],row['repeat']
        if key not in expected or key in seen:raise ValueError('Unexpected or duplicated image repetition')
        batch,slot,item=expected[key];sample=capsule.samples['test_noisy'][row['index']]
        if (row['split']!='test_noisy' or row['setting']!=candidate or row['candidate']!=candidate['id']
                or row['batch']!=batch or row['slot']!=slot or row['expected_slot']!=slot
                or any(row[n]!=sample[n] for n in ('source_id','noise_level','label'))):
            raise ValueError('Actual image/label/noise/slot/model alignment differs')
        require_row_policy(row,policy);p=row['physical_native_path']
        if (row['native_seed']!=NATIVE_SEED or p['seed']!=NATIVE_SEED or p['version']!=1
                or p['batch']!=batch or p['slot']!=slot):raise ValueError('Native stream identity differs')
        path=p['ref'],p['version'],batch,slot,p['seed']
        stream=p['seed'],slot
        if path in paths or stream in streams[row['index']]:raise ValueError('A path or same-image random stream was reused')
        paths.add(path);streams[row['index']].add(stream);seen.add(key)
    if seen!=set(expected):raise ValueError('Native shard is incomplete')
    return dict(status='verified',native_data_paths=len(paths),shard_index=plan['coverage']['shard_index'],
        shard_count=plan['coverage']['shard_count'],native_repeats_per_image_planned=10,
        final_R10_confirmation=False,full_coverage_requires_shard_union=True,goal_complete=False)


def validate_union(shards,capsule,candidate,policy):
    """Require all10 distinct actual native streams for all540/720 images."""
    k=len(capsule.classes);count=len(shards)
    if count not in (2,3):raise ValueError('Registered two/three-shard task required')
    plans=[s['plan'] for s in shards]
    if {p['coverage']['shard_index'] for p in plans}!=set(range(count)) or any(p['coverage']['shard_count']!=count for p in plans):
        raise ValueError('Missing or duplicated native shard')
    seen=set();streams=defaultdict(set);paths=set()
    for shard in shards:
        validate_rows(shard['rows'],capsule,candidate,policy,shard['plan'])
        for row in shard['rows']:
            if row['phase']!=PHASE:continue
            key=row['index'],row['repeat'];p=row['physical_native_path'];stream=p['seed'],p['slot']
            path=p['ref'],p['version'],p['batch'],p['slot'],p['seed']
            if key in seen or path in paths or stream in streams[row['index']]:
                raise ValueError('Duplicate native repetition/stream across shards')
            seen.add(key);paths.add(path);streams[row['index']].add(stream)
    expected={(i,r) for i in range(180*k) for r in range(10)}
    if seen!=expected or any(len(v)!=10 for v in streams.values()):raise ValueError('Actual completeR10 coverage is unproven')
    return dict(status='verified',noisy_images=180*k,source_images=36*k,clean_images_simulated=0,
        native_repeats_per_image=10,native_data_paths=len(paths),full_presented_stimulus_coverage=True,
        final_R10_confirmation=True,goal_complete=False,independent_final_test=False,
        stream_correlation='Different images reuse(seed,slot) streams; neural uncertainty must preserve this clustering.')
