"""Fit one full-corpus shared RFF connector per task, with immutable scope."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

import numpy as np
from threadpoolctl import threadpool_limits

from behavioral.research.human_spike_bridge import evidence, human_counts
from behavioral.research.pooled_protocol import read_rows, training_signature
from tools import fit_goal37_k4_constrained_brier as constrained
from tools import fit_goal37_k4_physical_brier as brier
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / 'work'
BASE = WORK / 'pooled_human_fit_20261101'
PROTOCOL = BASE / 'protocol_01.json'
PROTOCOL_SHA = 'a66fc488cf004c2e5ac901cb6a610832ca799befbf8ab0bbff03d07472541518'
TRIALS_SHA = '590c2c6d5cca779476997af94557e560766297ae6a45e1f734850b3336c6ef45'
FEATURES = BASE / 'human_spike_bridge_inputs_01'
ARCHIVE = WORK / 'kaggle_parallel_vision'
R10 = ARCHIVE / '20261031t201300z-current-r10-20261101t213001z'
K3_CAPSULE = ARCHIVE / '20261031t201300z-incumbent-wang-20261103t103824z/portable/human_evidence'
K3_HEAD = '9506e75dee5b07623b66fcde7646c6b8a285ff5203bb350a0c99e801ed1f8591'
K4_MAPPING = '03ab44a8d98c7a2e80d1847a450060a20842b4130fb01264c744c8b1fd7bc14c'
STEP, ALPHA, WATCHDOG = .5, .01, 120.
SCOPE = 'same_cohort_full_corpus_descriptive'
REG_SCHEMA = 'goal38_descriptive_connector_registration_v1'
TASKS = {
    '3class': dict(k=3, n=540, clean=1122, rows=10800, scale=1.0730018794008156, gain=16., contrast=.25,
                   checkpoint='616ebd934558704b008775f0004190416cc52743733284bab47b030aded5a966',
                   reference=ARCHIVE/'goal33-Ax-native-20261104t233000z/verified_native_01/wang-g33ax-3c-t11_endpoints.jsonl',
                   reference_sha='bd1a5fbe0b9d77ca490781701b73b1bdef5a01834224890d36a79bf24c58e9ca'),
    '4class': dict(k=4, n=720, clean=1496, rows=14400, scale=1.1304641207245285, gain=8., contrast=1.,
                   checkpoint='295e4889600b15f6f86ed8dee88c305fce7e50600f6c3e4242073087acf0d54b',
                   reference=R10/'verified_01/4class_endpoints.jsonl',
                   reference_sha='43478151524cdf44b4913fec496b5bb1a8878fed657c1f96920b8a168e522a7c'),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def utc():
    return datetime.now(timezone.utc).isoformat()


def checked(ref):
    require(bind(ref['path']) == ref, 'Immutable input binding changed: ' + ref['path'])
    return Path(ref['path']).resolve()


def new_work(path):
    path = Path(path).resolve()
    require(path.is_relative_to(WORK) and not path.exists(), 'Use a new separate descriptive work path')
    return path


def source_bindings():
    names = ('tools/fit_goal38_descriptive_connectors.py', 'tools/fit_goal37_k4_constrained_brier.py',
             'tools/fit_goal37_k4_physical_brier.py', 'behavioral/pilot/protocol.py',
             'behavioral/research/human_spike_bridge.py', 'behavioral/research/pooled_protocol.py')
    return [bind(ROOT / name) for name in names]


def input_bindings(task):
    cfg = TASKS[task]
    worker = bind(FEATURES / task / 'worker_plan.json')
    w = read(checked(worker))
    f = w['features']
    require(w['task'] == task and f['case_identity']['checkpoint_sha256'] == cfg['checkpoint'],
            'Wrong immutable frozen spike task/checkpoint')
    feature_inputs = {key: f[key] for key in ('phi', 'clean_phi', 'prior', 'spike_cache_proof', 'fixed_visual_mapping',
                                             'fixed_basis_manifest')}
    proof = read(checked(f['spike_cache_proof']))
    meta = proof['splits']['train_augmented']
    samples = dict(path=meta['samples_path'], sha256=meta['samples_sha256'])
    require(proof['status'] == 'verified' and proof['task'] == task and proof['classes'] == f['classes'],
            'Clean visual labels require the independently preserved spike-cache proof')
    if task == '3class':
        start_manifest = bind(K3_CAPSULE / 'manifest.json')
        archived = read(checked(start_manifest))
        ctx = archived['contexts']['source_0']
        require(ctx['mapping_sha256'] == K3_HEAD and ctx['positive_scale95'] == cfg['scale']
                and ctx['source_frozen_RFF_mapping_sha256'] == f['fixed_visual_mapping']['sha256']
                and archived['identity'] == f['case_identity'] and not ctx['held_responses_used_for_learning'],
                'Protected K3 basis or scale changed')
        head = dict(path=str(K3_CAPSULE / ctx['head_path']), sha256=K3_HEAD)
        raw = dict(path=str(K3_CAPSULE / ctx['evidence_path']), sha256=ctx['evidence_sha256'])
    else:
        directory = R10 / '4class_portable/evidence_inputs'
        start_manifest = bind(directory / 'manifest.json')
        archived = read(checked(start_manifest))
        case = archived['cases']['causal-kernel']
        spec = case['splits']['test_noisy']
        require(case['mapping_sha256'] == f['fixed_visual_mapping']['sha256'] == K4_MAPPING
                and case['positive_scale95'] == f['baseline_scale95'] == cfg['scale']
                and archived['identity'] == f['case_identity'], 'Protected K4 basis or scale changed')
        head = f['prior']
        raw = dict(path=str(directory / spec['relative_path']), sha256=spec['sha256'])
    reference = dict(path=str(cfg['reference']), sha256=cfg['reference_sha'])
    for ref in (*feature_inputs.values(), samples, start_manifest, head, raw, reference):
        checked(ref)
    return dict(worker=worker, frozen=feature_inputs, clean_visual_samples=samples, starting_manifest=start_manifest,
                starting_head=head, starting_raw_evidence=raw, native_reference=reference,
                physical=dict(gain=cfg['gain'], contrast=cfg['contrast'], q95=cfg['scale'], input_window_ms=[50., 1050.]))


def protected_contrast(raw, value):
    if value == 1.:
        return raw
    if value != .25:
        raise ValueError('Only the protected sensory contrast is registered')
    return value * raw + (1. - value) * raw.mean(axis=-1, keepdims=True)


def verify_schedule_reference(ref, cfg, samples, raw, lengths):
    means = np.einsum('itk,t->ik', protected_contrast(raw, cfg['contrast']), lengths) * (40. * cfg['gain'] / cfg['scale'])
    found = {}
    with checked(ref).open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['repeat'] != 0:
                continue
            index = row['index']
            require(0 <= index < len(samples) and index not in found, 'Protected starting reference has duplicate paths')
            require(all(row[key] == samples[index][key] for key in ('source_id','label','noise_level'))
                    and row['setting']['gain'] == cfg['gain'] and row['setting']['contrast'] == cfg['contrast']
                    and row['setting']['window_ms'] == 1000. and row['native_seed'] == 2026110201,
                    'Protected starting endpoint identity or physical policy differs')
            actual = np.asarray(row['input_mean_hz'])
            error = float(np.max(np.abs(actual - means[index])))
            require(error <= 1e-8, 'Archived native input summary does not reproduce starting head')
            found[index] = error
    require(len(found) == cfg['n'], 'All actual reference R0 paths are required')
    return max(found.values())


def setup(task, spec, full_rows):
    cfg = TASKS[task]
    worker = read(checked(spec['worker']))
    f = worker['features']
    samples, lengths = f['samples'], np.asarray(f['lengths_s'], dtype=np.float64)
    shape = cfg['k'], cfg['n'], cfg['clean']
    k, n, nclean = shape
    require(len(samples) == n and len(full_rows) == cfg['rows'] == 20 * n, 'Full original human coverage required')
    n_subject = len({row['subject_id'] for row in full_rows})
    ids = {(row['source_id'], row['noise_level']) for row in samples}
    by_image = Counter((row['source_id'], row['noise_level']) for row in full_rows)
    require(n_subject == 20 and set(by_image) == ids and set(by_image.values()) == {20}
            and len({(r['source_id'], r['noise_level'], r['subject_id']) for r in full_rows}) == len(full_rows),
            'Exactly 20 original people per actually presented stimulus required')
    counts = human_counts(full_rows, samples, k)
    require(np.all(counts.sum(1) > 0), 'Each presented image needs observed choices; missing values stay missing')
    x = np.load(checked(f['phi']), mmap_mode='r', allow_pickle=False)
    clean = np.load(checked(f['clean_phi']), mmap_mode='r', allow_pickle=False)
    old = np.load(checked(spec['starting_head']), allow_pickle=False)
    require(x.shape == (n,30,256) and clean.shape == (nclean,30,256) and old.shape == (256,k)
            and all(v.dtype == np.float64 and np.isfinite(v).all() for v in (x,clean,old))
            and np.array_equal(lengths, np.diff(np.rint(np.linspace(50.,1050.,31)/.1)*.1)/1000.),
            'Original causal features, float64 and sensory clock required')
    clean_meta = [row for row in read(checked(spec['clean_visual_samples'])) if row['noise_level'] == 0.]
    labels = np.asarray([row['label'] for row in clean_meta], dtype=np.int64)
    require(len(labels) == nclean and set(np.bincount(labels)) == {nclean//k}
            and all(row['split'] == 'train_augmented' and row['input']['kind'] == 'generated_visual_TRAIN'
                    for row in clean_meta)
            and not {row['source_id'] for row in clean_meta} & {row['source_id'] for row in samples},
            'Clean visual supervision must be separate, balanced and ordered')
    starting = evidence(x, old)
    with np.load(checked(spec['starting_raw_evidence']), allow_pickle=False) as archive:
        stored = archive['evidence']
        require(stored.shape == starting.shape, 'Archived stimulus evidence geometry differs')
        raw_error = float(np.max(np.abs(stored - starting)))
        # The independently frozen K4 cache used a different dot-product
        # accumulation. Preserve exact zeros and confirm float64 round-off.
        require(raw_error <= (0. if task == '3class' else 1e-13)
                and np.array_equal(stored > 0., starting > 0.), 'Archived evidence or ReLU support changed')
        require(np.array_equal(archive['labels'], [row['label'] for row in samples])
                and np.array_equal(archive['noise'], [row['noise_level'] for row in samples])
                and np.array_equal(archive['source_ids'], [row['source_id'] for row in samples]),
                'Archived raw evidence support changed')
    clean_start = evidence(clean, old)
    require(float(np.quantile(clean_start[clean_start > 0.], .95)) == cfg['scale'],
            'Starting clean visual TRAIN scale does not reproduce exactly')
    error = verify_schedule_reference(spec['native_reference'], cfg, samples, stored, lengths)
    proof = dict(scope=SCOPE, input_binding=spec, task=task, observations=len(full_rows), participants=n_subject,
                 stimuli=n, classes=f['classes'], full_corpus_signature=training_signature(full_rows),
                 valid_endpoints={key: sum(row[key] for row in full_rows)
                                  for key in ('valid_choice','valid_DT','valid_RT','valid_C')},
                 starting_raw_evidence_bitwise=(raw_error == 0.), starting_raw_evidence_max_abs_error=raw_error,
                 starting_relu_support_exact=True, starting_clean_q95_exact=True,
                 archived_input_mean_max_error_Hz=error, held_pipeline_changed=False)
    return x, clean, old, lengths, counts, labels, proof


def load_people():
    require(sha(PROTOCOL) == PROTOCOL_SHA, 'Original protocol changed')
    protocol = read(PROTOCOL)
    dataset = protocol['dataset']
    trials = dict(path=dataset['trials_path'], sha256=dataset['trials_sha256'])
    require(trials['sha256'] == TRIALS_SHA, 'Use the original preserved complete corpus')
    rows = read_rows(checked(trials))
    require(len(rows) == 25200 and len({row['trial_id'] for row in rows}) == 25200,
            'All original observations must remain distinct and present')
    return rows, trials


def register(goal, path, output):
    started = time.process_time()
    path, output = new_work(path), new_work(output)
    goal = Path(goal).resolve(strict=True)
    require(goal.is_relative_to(ROOT / 'research') and 'v38' in goal.name.lower() and goal.suffix == '.json',
            'An explicit immutable Goal38 JSON definition is required')
    inputs = {task: input_bindings(task) for task in TASKS}
    rows, trials = load_people()
    proofs = {}
    for task in TASKS:
        *_, proof = setup(task, inputs[task], [row for row in rows if row['task'] == task])
        proofs[task] = proof
    with state_lock(path):
        require(not path.exists() and not output.exists(), 'Preserve the immutable original registration')
        write_json(path, dict(schema=REG_SCHEMA, status='registered_before_one_step_fits', recorded_at=utc(),
                              goal=bind(goal), protocol=bind(PROTOCOL), trials=trials, sources=source_bindings(),
                              scope=SCOPE, data_observations=25200, inputs=inputs, preflight=proofs,
                              output=str(output), step=STEP, alpha=ALPHA, watchdog_seconds_per_task=WATCHDOG,
                              max_processes=2, threads_per_process=1, new_native_paths=0,
                              method='One regularized Gauss–Newton step per task with local clean visual Brier nonincrease; '
                                     'fixed half-step and exact nonlinear acceptance relative to the protected starting head.',
                              registration_process_seconds=time.process_time()-started))
    return bind(path)


def physical(weights, x, scale, gain, contrast_value):
    raw = evidence(x, weights)
    return raw, float(np.max(protected_contrast(raw, contrast_value)) * 40. * gain / scale)


def worker(task, registration, digest, output):
    began, cpu = time.monotonic(), time.process_time()
    require(sha(registration) == digest, 'Prospective registration changed')
    plan = read(registration)
    spec = plan['inputs'][task]
    cfg = TASKS[task]
    rows, _ = load_people()
    x, clean, prior, lengths, counts, labels, support = setup(task, spec, [row for row in rows if row['task'] == task])
    require(support == plan['preflight'][task], 'Recorded data proof changed')
    output.mkdir()
    attempt = dict(schema='goal38_descriptive_connector_task_v1', task=task, scope=SCOPE, status='started',
                   prospective_registration=bind(registration), support=support)
    write_json(output / 'progress.json', attempt)
    try:
        with reserve(WORK / 'cpu_fit_slots', timeout=30), threadpool_limits(limits=1):
            start = time.monotonic()
            human = brier.balanced_targets(counts)
            visual = brier.balanced_targets(np.eye(cfg['k'])[labels])
            h = brier.normal_equations(x, prior, lengths, human)
            v = brier.normal_equations(clean, prior, lengths, visual)
            direction, solver = constrained.solve_constrained(h, v, prior, start + WATCHDOG)
            w = prior + STEP * direction
            baseline, old_mass = constrained.exact_scores(prior, prior, x, clean, human, visual, lengths,
                                                          cfg['scale'], cfg['gain'])
            candidate, new_mass = constrained.exact_scores(w, prior, x, clean, human, visual, lengths,
                                                           cfg['scale'], cfg['gain'])
            ex, hz = physical(w, x, cfg['scale'], cfg['gain'], cfg['contrast'])
            _, clean_hz = physical(w, clean, cfg['scale'], cfg['gain'], cfg['contrast'])
            added_zero = [int(np.sum((a > 0.) & (b == 0.))) for a,b in zip(old_mass,new_mass,strict=True)]
            guards = dict(exact_human_plus_ridge_decrease=candidate['human_regularized_Brier'] < baseline['human_regularized_Brier']-1e-12,
                          exact_clean_visual_nonincrease=candidate['clean_visual_Brier'] <= baseline['clean_visual_Brier'],
                          zero_feature_stays_zero=candidate['zero_feature_probe_exact'], no_added_zero_paths=not any(added_zero),
                          actual_hz_domain=0. <= min(hz,clean_hz) <= max(hz,clean_hz) <= 10000.,
                          finished_before_watchdog=time.monotonic() < start + WATCHDOG)
            accepted = all(guards.values())
            attempt.update(status='accepted_descriptive_CPU_head' if accepted else 'fixed_step_rejected',
                           start=baseline, proposed_half_step=candidate, solver=solver, guards=guards,
                           exact_half_step=STEP, additional_zero_paths=added_zero, maximum_noisy_Hz=hz,
                           maximum_clean_visual_Hz=clean_hz)
            if accepted:
                model = output / 'head.npy'
                payload = output / 'raw_evidence.npz'
                np.save(model, w, allow_pickle=False)
                np.savez_compressed(payload, evidence=ex, index=np.arange(cfg['n'],dtype=np.int64))
                attempt.update(head=bind(model), raw_evidence=bind(payload),
                               capsule_provenance=dict(frozen_SNN_checkpoint=cfg['checkpoint'],
                                                       fixed_RFF_mapping=spec['frozen']['fixed_visual_mapping'],
                                                       frozen_stimulus_identity=spec['worker'], physical=spec['physical'],
                                                       supervision=SCOPE, human_rows_in_payload=False,
                                                       target_probabilities_in_payload=False))
    except (ValueError, np.linalg.LinAlgError, TimeoutError, FloatingPointError) as error:
        attempt.update(status='invalid_preserved', error_type=type(error).__name__, error=str(error))
    attempt.update(new_native_paths=0, native_qualified=False, held_pipeline_changed=False,
                   independently_validated_generalization=False, actual_process_seconds=time.process_time()-cpu,
                   actual_wall_seconds=time.monotonic()-began)
    write_json(output / 'result.json', attempt)
    print(json.dumps(dict(task=task,status=attempt['status'],actual_process_seconds=attempt['actual_process_seconds'])),flush=True)
    return attempt


def run(registration, digest):
    require(sha(registration) == digest, 'Exact prospective registration required')
    plan = read(registration)
    require(plan['schema'] == REG_SCHEMA and plan['status'] == 'registered_before_one_step_fits'
            and plan['scope'] == SCOPE and plan['step'] == STEP and plan['alpha'] == ALPHA
            and plan['sources'] == source_bindings(), 'Scope or source changed after registration')
    checked(plan['goal'])
    output = new_work(plan['output'])
    require(shutil.disk_usage(WORK).free >= 520 * 2**20, 'Insufficient space for full-corpus output and save reserve')
    with state_lock(output):
        require(not output.exists(), 'Never duplicate a descriptive fit attempt')
        output.mkdir()
        write_json(output / 'run.json', dict(status='running', controller_pid=os.getpid(),
                                             registration=bind(registration), tasks=list(TASKS), new_native_paths=0))

        def launch(task):
            folder, log = output / task, output / (task+'.log')
            command = [sys.executable, '-B','-X','utf8','-u','-m','tools.fit_goal38_descriptive_connectors','worker',
                       '--registration',str(registration),'--sha256',digest,'--task',task,'--worker-output',str(folder)]
            started = time.monotonic()
            with log.open('x',encoding='utf-8') as stream:
                child = subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
                write_json(output / (task+'-process.json'),dict(task=task,pid=child.pid,log=str(log),command=command))
                try:
                    code = child.wait(timeout=WATCHDOG+60.)
                except subprocess.TimeoutExpired:
                    child.kill()
                    code = child.wait()
            path = folder / 'result.json'
            return dict(task=task, exit_code=code, log=bind(log), result=bind(path) if path.is_file() else None,
                        status=read(path)['status'] if path.is_file() else 'invalid_no_result',
                        actual_wall_seconds=time.monotonic()-started)

        with ThreadPoolExecutor(max_workers=2) as executor:
            tasks = list(executor.map(launch,TASKS))
        summary = dict(schema='goal38_descriptive_connector_result_v1', scope=SCOPE, registration=bind(registration),
                       status='terminal',tasks=tasks, accepted=[t['task'] for t in tasks if t['status']=='accepted_descriptive_CPU_head'],
                       new_native_paths=0, held_pipeline_changed=False, held_generalization_established=False)
        write_json(output / 'comparison.json',summary)
        write_json(output / 'run.json',summary)
    return bind(output/'comparison.json')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action',required=True)
    reg = sub.add_parser('register')
    reg.add_argument('--goal',type=Path,required=True)
    reg.add_argument('--output',type=Path,required=True)
    for name in ('run','worker'):
        command = sub.add_parser(name)
        command.add_argument('--sha256',required=True)
        if name == 'worker':
            command.add_argument('--task',choices=tuple(TASKS),required=True)
            command.add_argument('--worker-output',type=Path,required=True)
    for command in (reg,sub.choices['run'],sub.choices['worker']):
        command.add_argument('--registration',type=Path,required=True)
    args = parser.parse_args()
    if args.action == 'register':
        value = register(args.goal,args.registration,args.output)
    elif args.action == 'worker':
        value = worker(args.task,args.registration,args.sha256,args.worker_output)
    else:
        value = run(args.registration,args.sha256)
    print(json.dumps(value))
