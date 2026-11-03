"""Scalar, independently balanced response counts for the coupling TRAIN screen."""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_name] = '1'
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from behavioral.pilot.common import read, sha
from behavioral.research.pooled_protocol import training_signature
from tools.fit_pooled_observation import read_native
from tools.kaggle_parallel_vision import write_json


def response_counts(rows, human, k=3):
    cells = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: [0]*(k+2))))
    for row in rows:
        if human and not row['valid_choice']:
            continue
        label = row['true_label_vision'] if human else row['label']
        choice = row['choice_vision'] if human else row['choice']
        if human and choice < 0:
            continue
        group = float(row['noise_level']), int(label)
        person = row['subject_id'] if human else 'native'
        column = choice if choice >= 0 else k if row['tie'] else k+1
        cells[group][person][row['source_id']][column] += 1
    result = {}
    for group, people in cells.items():
        value = [0.]*(k+2)
        for sources in people.values():
            for counts in sources.values():
                total = sum(counts)
                for col in range(k+2):
                    value[col] += counts[col]/total/len(sources)/len(people)
        result[group] = value
    return result


def scalar_metrics(human, native, k=3):
    if set(human) != set(native) or len(human) != 5*k:
        raise ValueError('Every original class/noise cell is required')
    groups = sorted(human)
    jsd = accuracy = 0.
    for group in groups:
        h, m = human[group], native[group]
        for a, b in zip(h, m):
            midpoint = (a+b)/2
            if a > 0:
                jsd += .5*a*math.log2(a/midpoint)/len(groups)
            if b > 0:
                jsd += .5*b*math.log2(b/midpoint)/len(groups)
        accuracy += abs(h[group[1]]-m[group[1]])/len(groups)
    bias = max(abs(sum(native[g][c]-human[g][c] for g in groups)/len(groups)) for c in range(k))
    return dict(choice_jsd=jsd, accuracy_mae=accuracy, max_response_bias=bias,
                tie_fraction=sum(native[g][k] for g in groups)/len(groups),
                timeout_fraction=sum(native[g][k+1] for g in groups)/len(groups))


def independent_train(path, fold):
    rows = []
    allowed = set(fold['train_ids'])
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['task'] != '3class' or row['source_id'] not in allowed:
                continue
            for key in ('decision_time_s', 'reaction_time_s', 'confidence_0_100', 'noise_level'):
                row[key] = float(row[key]) if row[key] else float('nan')
            for key in ('true_label_vision', 'choice_vision'):
                row[key] = int(row[key]) if row[key] else -1
            for key in ('valid_choice', 'valid_DT', 'valid_RT', 'valid_C'):
                if row[key] not in ('True', 'False'):
                    raise ValueError('Original validity masks required')
                row[key] = row[key] == 'True'
            rows.append(row)
    if len(rows) != fold['train_rows'] or training_signature(rows) != fold['train_signature']:
        raise ValueError('Independent original own-TRAIN membership/contents differ')
    return rows


def review(report, output):
    start, cpu = time.monotonic(), time.process_time()
    report, output = Path(report).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve every independent review')
    producer = read(report)
    spec = producer['registration']
    if sha(spec['path']) != spec['sha256']:
        raise ValueError('Registration changed')
    reg = read(spec['path'])
    if (reg['nonworse_tolerance'] != 1e-12 or tuple(reg['choice_guards']) !=
            ('choice_jsd', 'accuracy_mae', 'max_response_bias', 'tie_fraction', 'timeout_fraction')):
        raise ValueError('Original five gate definitions changed')
    for name, digest in reg['source_sha256'].items():
        if sha(ROOT/name) != digest:
            raise ValueError('Registered source changed')
    for key in ('protocol', 'jobs', 'reference_native_bank'):
        if sha(reg[key]['path']) != reg[key]['sha256']:
            raise ValueError('Registered scope/anchor changed')
    if sha(producer['native_bank']['path']) != producer['native_bank']['sha256']:
        raise ValueError('Verified native bank changed')
    bank = read(producer['native_bank']['path'])
    if (bank['schema'] != reg['bank_schema'] or bank['status'] != 'verified' or bank['native_data_paths'] != 1620
            or bank['collector_sha256'] != reg['native_collector']['sha256']
            or bank['jobs_manifest_sha256'] != reg['jobs']['sha256']
            or len(bank['jobs']) != 3 or any(j['status'] != 'verified' for j in bank['jobs'])):
        raise ValueError('Unverified or foreign actual native bank')
    original = read(reg['reference_native_bank']['path'])
    if (original['status'] != 'verified' or original['schema'] != reg['reference_bank_schema']
            or not all(j['status'] == 'verified' for j in original['jobs'])):
        raise ValueError('Unverified protected H baseline')
    reference = next(c for c in original['candidates'] if c['candidate']['id'] == reg['reference_candidate_id'])
    protocol = read(reg['protocol']['path'])
    dataset = protocol['dataset']
    if sha(dataset['trials_path']) != dataset['trials_sha256']:
        raise ValueError('Original human observations changed')
    fold = next(f for f in protocol['tasks']['3class']['folds']['source'] if f['fold'] == 0)
    full = independent_train(dataset['trials_path'], fold)
    if (len(producer['cases']) != 4
            or {c['candidate']['id'] for c in producer['cases']} != set(reg['candidate_ids'])):
        raise ValueError('Every prospective direction must remain')
    jobs = read(reg['jobs']['path'])
    checked = []
    for case in producer['cases']:
        entry = next(c for c in bank['candidates'] if c['candidate']['id'] == case['candidate']['id'])
        job = next(j for j in jobs['jobs'] if any(c['id']==case['candidate']['id'] for c in j['native_plan']['candidates']))
        if case['candidate'] not in job['native_plan']['candidates'] or case['candidate'] != entry['candidate']:
            raise ValueError('Candidate identity changed')
        if any(case['candidate'][name] != reference['candidate'][name]
               for name in ('gain', 'contrast', 'window_ms', 'evidence_case', 'mapping_sha256')):
            raise ValueError('The fixed Wang parameters or input timing changed')
        require_time_point(case['candidate'],reference['candidate'])
        ids = reference['image_indices']
        if case['image_indices'] != ids or ids != job['native_plan']['coverage']['image_indices']:
            raise ValueError('Different native stimulus support')
        sources = set(case['pilot_source_ids'])
        if not sources.issubset(fold['train_ids']):
            raise ValueError('Foreign held image source')
        train = [r for r in full if r['source_id'] in sources]
        if (len(train) != 2700 or len(sources) != 27 or training_signature(train) != case['pilot_TRAIN_signature']
                or fold['train_signature'] != case['original_ownTRAIN_signature']
                or case['original_human_human_margins'] != fold['human_human_margins']):
            raise ValueError('Human support/signature or original acceptance margins differ')
        h = response_counts(train, True)
        records, streams = {}, {}
        for arm, certificate in (('reference', reference), ('candidate', entry)):
            expected = dict(path=certificate['endpoint_path'], sha256=certificate['endpoint_sha256'])
            if case[arm+'_endpoint'] != expected or sha(expected['path']) != expected['sha256']:
                raise ValueError('Foreign or changed endpoint file')
            rows = read_native(expected['path'])
            if len(rows) != 405 or len({(v['index'], v['repeat']) for v in rows}) != 405:
                raise ValueError('Incomplete or repeated actual R3 paths')
            streams[arm] = {(v['index'], v['repeat']):tuple(v[n] for n in ('slot', 'source_id', 'label', 'noise_level', 'native_seed')) for v in rows}
            if set(streams[arm]) != {(i, repeat) for i in ids for repeat in (0, 1, 2)}:
                raise ValueError('Exact physical repetition support changed')
            if {v['source_id'] for v in rows} != sources:
                raise ValueError('Neural and human sources are not aligned')
            records[arm] = scalar_metrics(h, response_counts(rows, False))
            if any(abs(records[arm][n]-case[arm+'_metrics'][n]) > 1e-12 for n in records[arm]):
                raise ValueError('Independent scalar choice discrepancy differs')
        if streams['reference'] != streams['candidate']:
            raise ValueError('Seed/slot/stimulus streams are not paired')
        eligible = bool(reference['readout_eligible'] and entry['readout_eligible'])
        guards = {n:records['candidate'][n]-records['reference'][n] <= 1e-12 for n in records['reference']}
        passed = eligible and all(guards.values())
        if (eligible != case['native_controls_eligible'] or guards != case['choice_guards']
                or passed != case['eligible_for_matched_TRAIN_observer_calibration']):
            raise ValueError('Original choice/control gates changed')
        checked.append(dict(candidate_id=case['candidate']['id'], choice_guards=guards, native_controls_eligible=eligible,
                            eligible_for_matched_TRAIN_observer_calibration=passed, independent_metrics=records))
    result = dict(schema='independent_fixed_link_time_scale_choice_TRAIN_verification_v29', status='verified',
                  producer_report=dict(path=str(report), sha256=sha(report)), registration=spec,
                  reviewer_sha256=sha(__file__), checked=checked,
                  candidates_passing_choiceguards=sum(c['eligible_for_matched_TRAIN_observer_calibration'] for c in checked),
                  observer_fit_or_joint_score_performed=False, held_human_outcomes_used=False,
                  whole_pipeline_or_final_R10_promotion=False, human_fit_accepted=False, goal_complete=False,
                  actual_process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-start)
    write_json(output, result)
    return result




def point_jobs(manifest):
    return [(job,c) for job in manifest['jobs'] for c in job['native_plan']['candidates']]


def require_time_point(value,reference):
    from behavioral.research.bounded_time_scale_plan import candidate
    point=value['id'].split('-')[-1]
    if value!=candidate(reference,point):
        raise ValueError('Only the preregistered native time constant may change')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = review(args.report, args.output)
    print(json.dumps(dict(status=result['status'], eligible=result['candidates_passing_choiceguards'])))
