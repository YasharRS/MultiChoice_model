"""Prepare both full-corpus Goal38 native paired transfers, offline."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import time

import numpy as np

from behavioral.pilot.common import fingerprint
from behavioral.research.case_locked_readout import apply_policy
from behavioral.research.intrinsic_plan import control_evidence
from bridge.descriptive_native_capsule import CASE, REFERENCE_CASE, SCHEMA, WINDOW, DescriptiveNativeEvidence, require
from bridge.schedule import construct_schedule
from decision.readout import causal_rates
from tools.fit_goal38_descriptive_connectors import ARCHIVE, R10, ROOT, WORK, TASKS, protected_contrast
from tools.kaggle_parallel_vision import state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha


STAGE = 'goal38_descriptive_shared_head_paired_R0'
BACKEND = 'two_gpu_goal38_descriptive_shared_head_v1'
PLAN_SCHEMA = 'human_pilot_native_plan_v1'
PREPARATION_SCHEMA = 'goal38_descriptive_native_inputs_v1'
TECHNICAL = ('background_control', 'rotating_control', 'protected_exact_anchor', 'protected_masked_anchor')
SEED = 2026110201
NOISES = {.68, .74, .8, .86, .92}
EXPECTED_REVIEW = '71923efc54c8cce0a4b95e4438549c1ac6e06f776f742911604bf0f32b2cebfc'
BALANCED_MANIFEST = ROOT / 'dist/kaggle_parallel_vision/column-joint-matched-20261110t171700z/jobs_manifest.json'
K3_RUN = ARCHIVE / 'goal33-Ax-native-20261104t233000z'
BASELINES = {
    '3class': dict(run=K3_RUN, archive=K3_RUN/'verified_native_01/comparison.json',
                   archive_sha='94dfe82fb4ebbcc9691297d277b45702378c4a3e40bce173dab2c46eb7ed990a',
                   ref='aahm18766/wang-g33ax-3c-t11-20261104t233000z', count=27, controls=(3,4), anchor=5,
                   raw='d9da3c7bde398c9e4e1e7d441324a3430158d2d1df0502addbe4f6bf2bf39914',
                   readout='59037acfe28be24f1dee290e03e095a18ac632bb28116446a12c19bf075094e7',
                   balanced='114b54b02ef1bbf25592efbc07a99d2d8c7779faccf7b22c5450da4940535fd5'),
    '4class': dict(run=R10, archive=R10/'verified_01/comparison.json',
                   archive_sha='e08f53671b6da50d35f3cd13a8c4c7414d39027f2892463b06214bfc8999e8fe',
                   ref='yasharrshahir/wang-r10-4c-s0-20261101t213001z', count=36, controls=(0,1), anchor=2,
                   raw='5b6b12a77e1e134d1c57635525a435d5152c38b57cb2ef95ff8f6f921022de92',
                   readout='f68146f0db08ecbd7d6054cb0fed86fb9893d657c02af69c06a477a2aef70aae',
                   balanced='bab10930e27b8cc6c0c5e43b6c2c644b874080efdd8250eea28041e63e91978c'),
}
ANCHOR_RAW_MEMBER = 'protected_descriptive_anchor/activity.npz'
ANCHOR_READOUT_MEMBER = 'protected_descriptive_anchor/selected_readout.npz'


def checked(spec):
    require(bind(spec['path']) == spec, 'Immutable path/hash changed: ' + spec['path'])
    return Path(spec['path']).resolve()


def records(job, run):
    path = run / 'artifact_inventory' / (job['job'] + '.json')
    inv = read(path)
    require(inv['ref'] == job['kernel_slug'] and inv['version_number'] == 1
            and inv['session_status'] == 'COMPLETE' and inv['backup_complete'] is True,
            'Only terminal preserved exact-v1 protected native artifacts can be compared')
    return bind(path), {item['name']: item for item in inv['files']}


def native_artifact(run, inventory, batch, basename):
    item = inventory[f'human_outputs/batches/batch_{batch:04d}/{basename}']
    spec = dict(path=item['local_path'], sha256=item['sha256'])
    require(checked(spec).is_relative_to(run.resolve()), 'Protected archive path escaped its preserved run')
    return spec


def balanced_report_support(task, samples):
    require(sha(BALANCED_MANIFEST) == '450f16a349fe639ae8a4fd43aed7c585984e2e30c2d349f4dc975aacf2cf1550',
            'The original outcome-free balanced manifest changed')
    old = read(BALANCED_MANIFEST)
    spec = next(j['column_joint_spec']['pilot_selection'] for j in old['jobs'] if j['tasks'] == [task])
    rows = spec['rows']
    no_held = spec['held_human_outcomes_used'] is False if task == '3class' else 'held_human_outcomes_used' not in spec
    require(spec['human_outcomes_used'] is False and no_held
            and fingerprint(rows) == spec['table_sha256'] == BASELINES[task]['balanced']
            and len(rows) == int(task[0]) * 50
            and all(all(row[key] == samples[row['index']][key] for key in ('source_id','label','noise_level'))
                    for row in rows)
            and Counter((row['label'],row['noise_level']) for row in rows)
                == Counter({(label,noise):10 for label in range(int(task[0])) for noise in NOISES}),
            'Exact prior balanced support is required as a descriptive subset only')
    return sorted(row['index'] for row in rows), dict(manifest=bind(BALANCED_MANIFEST), rows_sha256=spec['table_sha256'])


def selected_anchor_readout(raw_path, selected_path, policy):
    with np.load(checked(raw_path), allow_pickle=False) as data:
        counts, clock = data['pool_counts'], data['time_ms']
    rebuilt = apply_policy(causal_rates(counts, dt_ms=.1, pool_size=240, window_ms=50), clock, policy, window_ms=1000.)
    with np.load(checked(selected_path), allow_pickle=False) as archive:
        require(set(rebuilt) == set(archive.files)
                and all(archive[name].dtype == rebuilt[name].dtype
                        and np.array_equal(archive[name],rebuilt[name],equal_nan=True) for name in rebuilt),
                'Protected selected-readout does not reproduce from its original raw integer counts')


def baseline(task, samples, reference, registration):
    cfg, old = TASKS[task], BASELINES[task]
    archive_ref = dict(path=str(old['archive']),sha256=old['archive_sha'])
    bank = read(checked(archive_ref))
    require(bank['status'] == 'verified', 'A verified historical full native archive is required')
    if task == '3class':
        jobs_path = checked(bank['jobs_manifest'])
    else:
        jobs_path = ROOT / 'dist/kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z/jobs_manifest.json'
        require(sha(jobs_path) == bank['jobs_manifest_sha256'], 'Protected K4 job manifest changed')
    jobs = {j['kernel_slug']:j for j in read(jobs_path)['jobs'] if j['tasks'] == [task]}
    original = jobs[old['ref']]
    template = original['native_plan']['batches']
    setting = template[old['anchor']]['setting']
    policy = original['decision_readout']
    require(setting['gain'] == cfg['gain'] and setting['contrast'] == cfg['contrast'] and setting['window_ms'] == 1000.
            and original['native_plan']['neural_seed'] == SEED
            and policy == dict(rule='gated_sustained_same_winner', threshold_hz=20., margin_hz=0.,
                               dwell_ms=50., gate_fraction=.25 if task == '3class' else 0.)
            and all(template[i]['setting'] == setting for i in old['controls']),
            'Protected physical settings and selected readout must remain exactly fixed')
    groups, selected = defaultdict(list), {}
    endpoints = registration['inputs'][task]['native_reference']
    require(endpoints['sha256'] == cfg['reference_sha'], 'Protected endpoint bank changed')
    with checked(endpoints).open(encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['repeat'] != 0:
                continue
            i, p = row['index'], row['physical_native_path']
            require(type(i) is int and 0 <= i < len(samples) and i not in selected
                    and all(row[key] == samples[i][key] for key in ('source_id','label','noise_level'))
                    and row['split'] == 'test_noisy' and row['setting'] == setting and p['ref'] in jobs
                    and p['version'] == 1 and p['seed'] == row['native_seed'] == SEED
                    and row['batch'] == p['batch'] and row['slot'] == p['slot'] == row['expected_slot']
                    and (row['threshold_hz'], row['readout_rule'], row['readout_margin_hz'],
                         row['readout_dwell_ms'], row['readout_gate_fraction']) ==
                        (policy['threshold_hz'], policy['rule'], policy['margin_hz'], policy['dwell_ms'], policy['gate_fraction']),
                    'Protected actual native R0 endpoint pairing changed')
            selected[i] = p
            groups[p['ref'],p['batch']].append(i)
    require(set(selected) == set(range(cfg['n'])) and len(groups) == old['count'],
            'Expected every exact full protected R0 group and presented stimulus')
    inventories = {ref:records(jobs[ref],old['run']) for ref in {ref for ref,_ in groups}}
    observations = []
    physical_gain = 40. * cfg['gain'] / cfg['scale']
    transformed = protected_contrast(reference,cfg['contrast'])
    for (ref,batch), indices in sorted(groups.items()):
        locked = jobs[ref]['native_plan']['batches'][batch]
        require(locked['setting'] == setting and len(indices) == len(locked['items']) == 20,
                'Full matched original physical groups must be unmasked')
        raw = native_artifact(old['run'], inventories[ref][1], batch, 'activity.npz')
        with np.load(checked(raw),allow_pickle=False) as data:
            evidence, gain = data['input_evidence'], float(data['gain_hz'])
        require(gain == physical_gain and evidence.shape == (20,30,cfg['k'])
                and evidence.dtype == np.float64, 'Protected raw physical rate payload differs')
        for i in indices:
            slot = selected[i]['slot']
            item = locked['items'][slot]
            require(item['repeat'] == 0 and item['index'] == i and item['expected_slot'] == slot
                    and all(item[key] == samples[i][key] for key in ('source_id','label','noise_level'))
                    and np.array_equal(evidence[slot], transformed[i]),
                    'Protected old actual native evidence, slot or noise alignment changed')
        observations.append(dict(protected_ref=ref,protected_version=1,protected_batch=batch,indices=sorted(indices),
                                 inventory=inventories[ref][0], activity=raw))
    origin_inventory = inventories[old['ref']][1]
    raw = native_artifact(old['run'],origin_inventory,old['anchor'],'activity.npz')
    readout = native_artifact(old['run'],origin_inventory,old['anchor'],'selected_readout.npz')
    require(raw['sha256'] == old['raw'] and readout['sha256'] == old['readout'],
            'Exact original protected whole-group anchor changed')
    selected_anchor_readout(raw,readout,policy)
    return setting, policy, groups, selected, observations, template, dict(
        archive=archive_ref, jobs=bind(jobs_path), endpoints=endpoints,
        protected_anchor=dict(raw=dict(relative_path=ANCHOR_RAW_MEMBER, sha256=raw['sha256'],
                                       ref=old['ref'], version=1, batch=old['anchor']),
                              readout=dict(relative_path=ANCHOR_READOUT_MEMBER,sha256=readout['sha256']),
                              retained_slots=list(range(0,20,2))),
        anchor_sources=dict(raw=raw,readout=readout))


def plan(task, samples, start, policy, groups, selected, template, model_hash, balanced, proof):
    info = BASELINES[task]
    reference = dict(start,evidence_case=REFERENCE_CASE)
    candidate = dict(reference,id='goal38-shared-' + model_hash[:12],evidence_case=CASE,mapping_sha256=model_hash)
    original = template[info['anchor']]
    masked = [item if i % 2 == 0 else None for i,item in enumerate(original['items'])]
    batches = [dict(index=i,phase=phase,setting=reference,items=items)
               for i,(phase,items) in enumerate(zip(TECHNICAL,[
                   template[info['controls'][0]]['items'], template[info['controls'][1]]['items'], original['items'], masked], strict=True))]
    for (ref,batch),indices in sorted(groups.items()):
        slots = [None] * 20
        for i in indices:
            slot = selected[i]['slot']
            require(slots[slot] is None, 'Duplicate physical slot')
            slots[slot] = dict(samples[i],index=i,split='test_noisy',expected_slot=slot,repeat=0,role=STAGE)
        require(all(item is not None for item in slots), 'Keep complete original physical batches')
        batches.append(dict(index=len(batches),phase=STAGE,setting=candidate,items=slots,
                            protected_ref=ref,protected_version=1,protected_batch=batch))
    data = dict(schema=PLAN_SCHEMA,task=task,stage=STAGE,seed=1729,neural_seed=SEED,native_execution=BACKEND,batch_size=20,
                human_outcomes_included=False,full_corpus_descriptive_scope=True,candidates=[candidate],
                reference_candidate=reference,batches=batches,
                coverage=dict(image_indices=list(range(len(samples))),native_data_paths=len(samples),
                              balanced_report_indices=balanced,native_repeats_per_image=1,final_R10_confirmation=False,
                              original_protected_groups=len(groups),all_presented_stimuli=True),
                protected_anchor=proof['protected_anchor'],decision_readout=policy)
    data['plan_sha256'] = fingerprint(data)
    return data


def schedule_proof(capsule, plan, candidate_raw):
    k = len(capsule.classes)
    maximum = 0.
    static = capsule.gain_hz(CASE,plan['candidates'][0]['gain'])
    for batch in plan['batches']:
        case, multiplier = batch['setting']['evidence_case'], batch['setting']['contrast']
        evidence = np.zeros((20,30,k),dtype=np.float64)
        for slot,item in enumerate(batch['items']):
            if item is None:
                continue
            if 'control' in item:
                evidence[slot] = control_evidence(item,k,static)
            else:
                raw = capsule.evidence(case,item)
                evidence[slot] = protected_contrast(raw,multiplier)
        schedule = construct_schedule(evidence,static,onset_ms=WINDOW[0],offset_ms=WINDOW[1])
        require(not np.any(schedule[:500]) and not np.any(schedule[10500:])
                and not np.any(schedule[:,[i for i,item in enumerate(batch['items']) if item is None]]),
                'No sensory input outside the exact old clock or in padding')
        if batch['phase'] == STAGE:
            maximum = max(maximum,float(schedule.max()))
    require(np.all(candidate_raw >= 0.) and 0. < maximum <= 10000., 'Invalid actual candidate Hz')
    return dict(maximum_candidate_hz=maximum,maximum_step_probability=maximum*.0001,control_and_native_schedules_valid=True,
                one_fixed_scale_and_contrast=True,zero_padding_and_clock_verified=True,canonical_batches=len(plan['batches']))


def task_inputs(task, report, independent, registration, root):
    cfg = TASKS[task]
    prior = registration['inputs'][task]
    result = read(checked(report['result']))
    require(report['status'] == result['status'] == 'accepted_descriptive_CPU_head'
            and result['head'] == independent['head'] and result['raw_evidence'] == independent['evidence']
            and result['support']['stimuli'] == cfg['n'] and result['support']['observations'] == cfg['rows']
            and result['support']['participants'] == 20 and all(result['guards'].values()),
            'Only independently checked exact full-corpus heads can enter this native transfer')
    f = read(checked(prior['worker']))['features']
    samples = f['samples']
    with np.load(checked(prior['starting_raw_evidence']),allow_pickle=False) as data:
        reference = data['evidence']
        require(all(np.array_equal(data[key],[row[field] for row in samples])
                    for key,field in (('source_ids','source_id'),('labels','label'),('noise','noise_level'))),
                'Protected original raw evidence alignment changed')
    with np.load(checked(result['raw_evidence']),allow_pickle=False) as data:
        require(set(data.files) == {'index','evidence'} and np.array_equal(data['index'],np.arange(cfg['n'])),
                'Candidate payload must contain only aligned raw stimulus evidence')
        candidate = data['evidence']
    require(candidate.shape == reference.shape == (cfg['n'],30,cfg['k'])
            and all(value.dtype == np.float64 and np.isfinite(value).all() and np.all(value >= 0.)
                    for value in (candidate,reference)) and not np.array_equal(candidate,reference),
            'Both head arms require distinct aligned raw nonnegative spike-derived evidence')
    start, policy, groups, selected, observed, template, proof = baseline(task,samples,reference,registration)
    balanced, prior_balanced = balanced_report_support(task,samples)
    require({(selected[i]['ref'],selected[i]['batch']) for i in balanced} == set(groups),
            'Preregistered balanced support must use the same exact physical batches as full coverage')
    native = plan(task,samples,start,policy,groups,selected,template,result['head']['sha256'],balanced,proof)
    directory = root / task
    evidence_dir = directory / 'descriptive_evidence'
    evidence_dir.mkdir(parents=True)
    archive = evidence_dir / 'evidence.npz'
    np.savez_compressed(archive,indices=np.arange(cfg['n'],dtype=np.int64),
                        source_ids=np.asarray([row['source_id'] for row in samples]),
                        labels=np.asarray([row['label'] for row in samples],dtype=np.int64),
                        noise=np.asarray([row['noise_level'] for row in samples],dtype=np.float64),
                        reference_raw_evidence=reference,candidate_raw_evidence=candidate)
    manifest_path = evidence_dir / 'manifest.json'
    manifest = dict(schema=SCHEMA,task=task,classes=f['classes'],frozen_checkpoint_sha256=cfg['checkpoint'],
                    frozen_rff_mapping_sha256=f['fixed_visual_mapping']['sha256'],
                    reference_mapping_sha256=start['mapping_sha256'],candidate_mapping_sha256=result['head']['sha256'],
                    gain_multiplier=cfg['gain'],contrast=cfg['contrast'],visual_scale95=cfg['scale'],
                    input_window_ms=list(WINDOW),stimulus_count=len(samples),stimulus_identity_sha256=fingerprint(samples),
                    evidence_sha256=sha(archive),full_corpus_descriptive_scope=True,raw_human_rows_included=False,
                    human_response_targets_included=False,normalized_probabilities_are_sensory_input=False)
    write_json(manifest_path,manifest)
    capsule = DescriptiveNativeEvidence(evidence_dir,sha(manifest_path),task)
    parity = schedule_proof(capsule,native,candidate)
    require(parity['maximum_candidate_hz'] == result['maximum_noisy_Hz'], 'Full native rate peak differs from CPU candidate')
    plan_path = directory / 'native_plan.json'
    write_json(plan_path,native)
    check = directory / 'input_review.json'
    write_json(check,dict(schema='goal38_descriptive_native_task_inputs_v1',status='verified_offline',
                          task=task,plan=bind(plan_path),evidence_manifest=bind(manifest_path),evidence_archive=bind(archive),
                          balanced_report=prior_balanced,paired_paths=cfg['n'],actual_old_raw_groups=observed,
                          head=result['head'], new_native_paths=0,exact_protected_readout_replayed=True,
                          raw_human_rows_uploaded=False,physical=parity,**proof))
    return dict(plan=bind(plan_path),manifest=bind(manifest_path),evidence=bind(archive),input_review=bind(check),
                protected_anchor=proof['protected_anchor'],anchor_sources=proof['anchor_sources'],
                paths=cfg['n'],canonical_batches=len(native['batches']),balanced_report_paths=len(balanced))


def prepare(fit, review, output):
    started, wall = time.process_time(), time.monotonic()
    fit, review, output = (Path(path).resolve() for path in (fit,review,output))
    require(output.is_relative_to(WORK/'pooled_human_fit_20261111_v38') and not output.exists(),
            'Use a fresh Goal38 scope; never overwrite an earlier preparation')
    fit_data, independent = read(fit), read(review)
    require(sha(review) == EXPECTED_REVIEW and independent['schema'] == 'goal38_descriptive_connectors_independent_v1'
            and independent['status'] == 'verified' and independent['verified_heads'] == 2
            and independent['producer'] == bind(fit) and independent['registration'] == fit_data['registration']
            and independent['original_observations'] == 25200 and independent['held_pipeline_changed'] is False
            and fit_data['accepted'] == list(TASKS) and independent['new_native_paths'] == fit_data['new_native_paths'] == 0,
            'Exact independent full-corpus CPU scope and both accepted heads are required')
    registration = read(checked(fit_data['registration']))
    require(registration['scope'] == 'same_cohort_full_corpus_descriptive' and registration['data_observations'] == 25200,
            'Full descriptive scope must remain explicit')
    require(shutil.disk_usage(WORK).free >= 520 * 2**20, 'Insufficient reserve for offline input verification')
    report = {item['task']:item for item in fit_data['tasks']}
    verified = {item['task']:item for item in independent['checks']}
    with state_lock(output):
        require(not output.exists(), 'Never reuse a descriptive preparation path')
        output.mkdir()
        tasks = {task:task_inputs(task,report[task],verified[task],registration,output) for task in TASKS}
        receipt = output / 'preparation.json'
        write_json(receipt,dict(schema=PREPARATION_SCHEMA,status='inputs_verified_not_submitted',
                               recorded_at=datetime.now(timezone.utc).isoformat(),
                               goal=registration['goal'],source=bind(Path(__file__)),
                               capsule_source=bind(ROOT/'bridge/descriptive_native_capsule.py'),
                               fit=bind(fit), independent_fit_review=bind(review),
                               tasks=tasks,scope=registration['scope'],planned_paired_stimuli=1260,
                               balanced_report_subset_only=True,
                               new_native_paths=0,raw_human_rows_uploaded=False,held_pipeline_changed=False,
                               actual_process_seconds=time.process_time()-started,
                               actual_wall_seconds=time.monotonic()-wall))
    return bind(receipt)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('fit','review','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.fit,args.review,args.output)))
