"""Check paired native TRAIN choices only after the six-shard bank is verified.

Preflight reads no new native responses. The review never opens raw human rows
or held-target files, fits parameters, submits jobs or declares a human fit.
"""
from __future__ import annotations
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_name] = '1'
import argparse
import hashlib
from datetime import datetime, timezone
from pathlib import Path
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from behavioral.pilot.common import read, sha
from behavioral.research.drive_time_native_choice import (
    require, train_counts, subset_counts, paired_choices, score, noimage_choices,
    coverage, original_gate, pilot_gate, followup_family, matched_families,
)
from tools.fit_pooled_observation import read_native
from tools.kaggle_parallel_vision import write_json


def binding(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def bound(ref):
    require(binding(ref['path']) == ref, 'Registered immutable bytes changed: ' + ref['path'])
    return read(ref['path'])


def load_plan(registration):
    reg = read(registration)
    require(reg['schema'] == 'prospective_drive_time_native_TRAIN_choice_review_v1', 'Explicit TRAIN pilot policy required')
    for name, digest in reg['source_sha256'].items():
        require(sha(ROOT/name) == digest, 'Registered prospective reviewer changed: ' + name)
    jobs = bound(reg['native_jobs'])
    inputs = bound(reg['inputs'])
    reviewed = bound(reg['connector_TRAIN_review'])
    protocol = bound(reg['protocol'])
    require(reviewed['status'] == 'verified' and len(jobs['jobs']) == 6 and not inputs['held_target_paths_included'],
            'Six exact jobs and independently sealed TRAIN inputs required')
    expected = {(r['task'], r['context']+'__'+r['family']) for r in reviewed['records'] if r['native_probe_eligible']}
    planned = {}
    for job in jobs['jobs']:
        task, plan = job['tasks'][0], job['native_plan']
        require(job['expected_version_number'] == 1 and not job['raw_human_records_included'], 'Exact private task version required')
        for candidate in plan['candidates']:
            name = candidate['evidence_case']
            require((task, name) not in planned, 'Duplicated context/family shard')
            planned[task, name] = dict(indices=plan['coverage']['image_indices_by_context'][name],
                                       candidate=candidate, policy=job['decision_readout'], job=job['job'])
    require(set(planned) == expected and sum(len(v['indices']) for v in planned.values()) == 1920,
            'Original36heads/1920prospective paths required')
    tasks, cover = {}, []
    for task, spec in inputs['tasks'].items():
        task_plan = bound(spec)
        require(task_plan['protocol'] == reg['protocol'] and not task_plan['held_target_paths_included'],
                'Original protocol and ownTRAIN-only targets required')
        samples = task_plan['features']['samples']
        require(len(samples) == {'3class':540, '4class':720}[task], 'Original complete noisy stimulus inventory required')
        contexts = {}
        for context in task_plan['contexts']:
            folds = protocol['tasks'][task]['folds'][context['grouping']]
            fold = next(v for v in folds if v['fold'] == context['fold'])
            require(context['train_signature'] == fold['train_signature'], 'Original ownTRAIN grouping changed')
            require(binding(context['targets']['path']) == context['targets'], 'Frozen TRAIN targets changed')
            with np.load(context['targets']['path'], allow_pickle=False) as archive:
                counts = train_counts(archive['full'], samples)
            require(counts.shape[1] == len(task_plan['features']['classes']), 'Task class order changed')
            contexts[context['name']] = dict(context=context, counts=counts)
            for family in ('full', 'drive_time'):
                key = (task, context['name']+'__'+family)
                if key not in planned:
                    continue
                ids = planned[key]['indices']
                subset_counts(counts, ids)
                if context['grouping'] == 'source':
                    require(all(samples[i]['source_id'] in fold['train_ids'] for i in ids),
                            'A held source entered the TRAIN pilot')
                require(len(ids) == 15*counts.shape[1] and len({samples[i]['source_id'] for i in ids}) == 3*counts.shape[1],
                        'Exactly three TRAIN source images/class and all five noises required')
                selected = set()
                for label in range(counts.shape[1]):
                    sources = {samples[i]['source_id'] for i in range(len(samples))
                               if samples[i]['label'] == label and counts[i].sum() > 0}
                    ranked = sorted(sources, key=lambda s:hashlib.sha256(
                        ('drive-time-native-TRAIN-pilot|seed0|'+task+'|'+s).encode()).hexdigest())
                    selected.update(ranked[:3])
                require(ids == [i for i, s in enumerate(samples) if s['source_id'] in selected],
                        'Original class-balanced hash-selected ownTRAIN images changed')
                by_source = {}
                for i in ids:
                    by_source.setdefault(samples[i]['source_id'], set()).add(samples[i]['noise_level'])
                require(all(len(v) == 5 for v in by_source.values()), 'All five original noise levels must stay together')
                cover.append(dict(task=task, context=context['name'], family=family,
                                  images=len(ids), blocks=coverage(counts, samples, ids)))
        require(set(contexts) == {g+'_'+str(i) for g in ('source','subject') for i in range(5)},
                'Original ten contexts required')
        tasks[task] = dict(plan=task_plan, contexts=contexts)
    bound(reg['reference_bank'])
    bound(reg['prior_ledger'])
    return reg, jobs, planned, tasks, cover


def preflight(registration, output):
    tick, cpu = time.monotonic(), time.process_time()
    output = Path(output)
    if output.exists():
        raise FileExistsError('Preserve each prospective preflight')
    reg, jobs, planned, tasks, cover = load_plan(registration)
    result = dict(schema='drive_time_native_TRAIN_choice_preflight_v1', status='verified',
                  registration=binding(registration), run_id=jobs['run_id'], contexts=len(planned),
                  coverage=cover, new_native_outcomes_read=False, held_human_outcomes_read=False,
                  human_rows_opened=False, original_block_gate_not_replaced=True,
                  note='Partial original source blocks are pending, never counted as source-stability wins.',
                  new_fits=0, new_native_paths=0, goal_complete=False,
                  prior_ledger=reg['prior_ledger'], all_prior_costs_retained=True,
                  actual_process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-tick)
    write_json(output, result)
    return result


def check_bank(bank_path, reg, jobs, planned):
    bank = read(bank_path)
    require(bank.get('schema') == 'drive_time_connector_prospective_TRAIN_native_bank_v1' and bank.get('status') == 'verified',
            'Complete independently verified native bank required before outcome access')
    require(bank['run_id'] == jobs['run_id'] and bank['jobs_manifest_sha256'] == reg['native_jobs']['sha256'] and
            bank['collector_sha256'] == sha(ROOT/'tools/collect_drive_time_native.py'),
            'Native bank/source identity changed')
    require(len(bank['jobs']) == 6 and all(e['status'] == 'verified' for e in bank['jobs']) and
            bank['native_data_paths'] == 1920 and not bank['final_R10_confirmation'],
            'All six gates, backups and1920paths must be independently verified')
    entries = {(e['task'], e['context']):e for e in bank['candidates']}
    require(len(entries) == len(bank['candidates']) and set(entries) == set(planned), 'Native head coverage differs')
    for key, entry in entries.items():
        plan = planned[key]
        require(entry['candidate'] == plan['candidate'] and entry['image_indices'] == plan['indices'] and
                entry['native_paths'] == len(plan['indices']) and entry['native_repeats_per_image'] == 1 and
                not entry['full_presented_stimulus_coverage'] and not entry['final_R10_confirmation'] and
                sha(entry['endpoint_path']) == entry['endpoint_sha256'], 'Changed/incomplete native pilot entry')
    return bank, entries


def review(bank_path, registration, output):
    tick, cpu = time.monotonic(), time.process_time()
    output = Path(output)
    if output.exists():
        raise FileExistsError('Preserve each native TRAIN review')
    reg, jobs, planned, tasks, cover = load_plan(registration)
    bank, entries = check_bank(bank_path, reg, jobs, planned)
    old = bound(reg['reference_bank'])
    require(old['status'] == 'verified', 'Independently verified exact current reference required')
    reference = {}
    for task in tasks:
        spec = next(v for v in old['jobs'] if v['task'] == task)
        require(spec['readout_eligible'] and sha(spec['endpoint_path']) == spec['endpoint_sha256'],
                'Matching reference native paths changed or controls failed')
        rows = [r for r in read_native(spec['endpoint_path']) if r['repeat'] == 0 and r['split'] == 'test_noisy']
        reference[task] = {r['index']:r for r in rows}
        n = len(tasks[task]['plan']['features']['samples'])
        require(len(rows) == len(reference[task]) == n and set(reference[task]) == set(range(n)),
                'Full actual reference repeat0 required; R10 cannot be averaged as a paired R1')
    records = []
    for (task, name), entry in sorted(entries.items()):
        context, family = name.split('__')
        task_plan = tasks[task]['plan']
        samples = task_plan['features']['samples']
        counts = tasks[task]['contexts'][context]['counts']
        ids = planned[task, name]['indices']
        actual = read_native(entry['endpoint_path'])
        paired = [reference[task][i] for i in ids]
        require(all(r['candidate'] == entry['candidate']['id'] and r['setting'] == entry['candidate'] for r in actual),
                'A different family/head supplied the native responses')
        from behavioral.research.case_locked_readout import require_row_policy
        for row in actual + paired:
            require_row_policy(row, planned[task, name]['policy'])
        p, ref = paired_choices(actual, paired, samples, ids, counts.shape[1])
        cc = subset_counts(counts, ids)
        candidate, baseline = score(cc, p, samples), score(cc, ref, samples)
        noimage = score(cc, noimage_choices(counts, samples), samples)
        native_gate = pilot_gate(candidate, baseline, counts.shape[1], entry['readout_eligible'])
        gain = 1. - candidate['choice_jsd']/baseline['choice_jsd'] if baseline['choice_jsd'] > 0 else 0.
        stability = original_gate(counts, p, ref, samples, ids)
        records.append(dict(task=task, context=context, family=family,
                            ownTRAIN_signature=tasks[task]['contexts'][context]['context']['train_signature'],
                            endpoint=dict(path=entry['endpoint_path'], sha256=entry['endpoint_sha256']),
                            native_paths=len(ids), candidate=candidate, reference=baseline, noimage=noimage,
                            readout_eligible=bool(entry['readout_eligible']), pilot_gate_passed=native_gate,
                            relative_jsd_gain=float(gain), original_source_stability=stability,
                            eligible_for_held_scoring=bool(native_gate and stability['original_stability_pass']),
                            final_model=False))
    summary = {}
    for task in tasks:
        selected = [r for r in records if r['task'] == task]
        summary[task] = dict(followup_family(selected), matched_full_control=matched_families(selected))
    result = dict(schema='independent_drive_time_native_ownTRAIN_choice_review_v1', status='verified',
                  created_at=datetime.now(timezone.utc).isoformat(), registration=binding(registration),
                  native_bank=binding(bank_path), records=records, summary=summary,
                  all_original_context_fallback='Reference remains locked until original full TRAIN gates pass.',
                  actual_native_paths_reviewed=sum(r['native_paths'] for r in records),
                  no_pilot_selection_is_final_human_fit=True, human_fit_accepted=False,
                  held_human_outcomes_read=False, human_rows_opened=False, observer_fitting_performed=False,
                  new_fits=0, new_native_paths=0, final_R10_confirmation=False, goal_complete=False,
                  actual_process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-tick,
                  prior_ledger=reg['prior_ledger'], all_prior_costs_retained=True)
    write_json(output, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registration', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--preflight', action='store_true')
    group.add_argument('--bank', type=Path)
    args = parser.parse_args()
    result = preflight(args.registration, args.output) if args.preflight else review(args.bank, args.registration, args.output)
    print({'status':result['status'], 'held_outcomes_read':result['held_human_outcomes_read'], 'goal_complete':False})
