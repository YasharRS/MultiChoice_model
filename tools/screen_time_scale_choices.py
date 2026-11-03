"""Own-TRAIN choice gates for two bounded couplings and an external H-R3 anchor.

This is not an observer fit, held evaluation, native simulation or promotion.
The active native collector is immutable and is only consumed after verification.
"""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_name] = '1'
import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from behavioral.pilot.common import read, sha
from behavioral.research.pooled_protocol import training_signature
from behavioral.research.pooled_observation import make_target
from tools.fit_pooled_observation import checked_protocol, read_native
from tools.propose_wang_bo_contexts import metrics
from tools.kaggle_parallel_vision import write_json

GUARDS = ('choice_jsd', 'accuracy_mae', 'max_response_bias', 'tie_fraction', 'timeout_fraction')
PAIR_FIELDS = ('slot', 'source_id', 'label', 'noise_level', 'native_seed')


def bind(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def bound(spec):
    if bind(spec['path']) != spec:
        raise ValueError('Registered input changed')
    return read(spec['path'])


def own_rows(path, train_ids):
    """Filter task/source before interpreting any behavioral outcome fields."""
    allowed = set(train_ids)
    result = []
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        for source in csv.DictReader(stream):
            if source['task'] != '3class' or source['source_id'] not in allowed:
                continue
            row = dict(source)
            for key in ('decision_time_s', 'reaction_time_s', 'confidence_0_100', 'noise_level'):
                row[key] = float(row[key]) if row[key] != '' else float('nan')
            for key in ('true_label_vision', 'choice_vision'):
                row[key] = int(row[key]) if row[key] != '' else -1
            for key in ('valid_choice', 'valid_DT', 'valid_RT', 'valid_C'):
                if row[key] not in ('True', 'False'):
                    raise ValueError('Original explicit endpoint masks required')
                row[key] = row[key] == 'True'
            result.append(row)
    return result


def stream_map(rows, ids):
    expected = {(i, repeat) for i in ids for repeat in (0, 1, 2)}
    streams = {}
    for row in rows:
        key = row['index'], row['repeat']
        if key in streams:
            raise ValueError('Duplicated physical native path')
        streams[key] = tuple(row[name] for name in PAIR_FIELDS)
        if not 0 <= row['slot'] < 20:
            raise ValueError('Invalid physical slot')
        if row['choice'] >= 0:
            if row['choice'] not in (0, 1, 2) or row['tie'] or row['timeout']:
                raise ValueError('Native outcomes must be disjoint')
        elif row['choice'] != -1 or bool(row['tie']) == bool(row['timeout']):
            raise ValueError('Missing native outcome must remain tie or timeout')
    if set(streams) != expected:
        raise ValueError('Exactly the same complete actual R3 support is required')
    return streams


def load_rows(entry):
    if sha(entry['endpoint_path']) != entry['endpoint_sha256']:
        raise ValueError('Independently verified native endpoint changed')
    return read_native(entry['endpoint_path'])


def context_inputs(registration):
    reg = read(registration)
    for name, digest in reg['source_sha256'].items():
        if sha(ROOT / name) != digest:
            raise ValueError('Registered comparison source changed: ' + name)
    if reg['nonworse_tolerance'] != 1e-12 or tuple(reg['choice_guards']) != GUARDS:
        raise ValueError('Original five choice gates must not change')
    protocol = checked_protocol(reg['protocol']['path'])
    if bind(reg['protocol']['path']) != reg['protocol']:
        raise ValueError('Original protocol changed')
    fold = next(f for f in protocol['tasks']['3class']['folds']['source'] if f['fold'] == 0)
    full = own_rows(protocol['dataset']['trials_path'], fold['train_ids'])
    if len(full) != fold['train_rows'] or len({r['subject_id'] for r in full}) != 20:
        raise ValueError('All original own-TRAIN rows and people are required')
    if training_signature(full) != fold['train_signature']:
        raise ValueError('Original own-TRAIN signature changed')
    jobs = bound(reg['jobs'])
    reference_bank = bound(reg['reference_native_bank'])
    if (reference_bank['status'] != 'verified' or reference_bank['schema'] != reg['reference_bank_schema']
            or not all(j['status'] == 'verified' for j in reference_bank['jobs'])):
        raise ValueError('Full independently verified H baseline is required')
    reference = next(c for c in reference_bank['candidates']
                     if c['candidate']['id'] == reg['reference_candidate_id'])
    ref = load_rows(reference)
    ids = reference['image_indices']
    physical = stream_map(ref, ids)
    if len(ref) != 405 or len(ids) != 135 or not reference['readout_eligible']:
        raise ValueError('The protected matched actual H-R3 baseline is required')
    sources = {r['source_id'] for r in ref}
    if not sources.issubset(fold['train_ids']):
        raise ValueError('A held source entered the pilot')
    train = [r for r in full if r['source_id'] in sources]
    signature = training_signature(train)
    if len(train) != 2700 or len(sources) != 27:
        raise ValueError('All 20 people and the same 27-source pilot are required')
    candidate_ids = []
    for job,candidate in point_jobs(jobs):
        coverage = job['native_plan']['coverage']
        owner = coverage['candidate_owners'][candidate['id']][0]
        if (job['tasks'] != ['3class'] or coverage['image_indices'] != ids
                or coverage['native_data_paths'] != 405*len(job['native_plan']['candidates']) or owner['context'] != 'source_0'
                or owner['original_ownTRAIN_signature'] != fold['train_signature']
                or owner['pilot_TRAIN_signature'] != signature):
            raise ValueError('Foreign context or different prospective input support')
        if any(candidate[name] != reference['candidate'][name]
               for name in ('gain', 'contrast', 'window_ms', 'evidence_case', 'mapping_sha256')):
            raise ValueError('Only the bounded connection may change in this comparison')
        require_time_point(candidate,reference['candidate'])
        candidate_ids.append(candidate['id'])
    if len(candidate_ids) != 4 or set(candidate_ids) != set(reg['candidate_ids']):
        raise ValueError('Exactly the two preregistered couplings are required')
    return reg, jobs, fold, train, reference, ref, physical


def preflight(registration, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError('Preserve every preflight')
    start, cpu = time.monotonic(), time.process_time()
    reg, jobs, fold, train, reference, ref, _ = context_inputs(registration)
    result = dict(schema='external_H_R3_coupling_choice_preflight_v29', status='verified',
                  registration=bind(registration), reference_endpoint=bind(reference['endpoint_path']),
                  original_ownTRAIN_signature=fold['train_signature'], pilot_TRAIN_signature=training_signature(train),
                  human_TRAIN_rows=len(train), actual_reference_paths=len(ref), candidate_inputs=len(reg['candidate_ids']),
                  reference_metrics=metrics(ref, 3, make_target(train, 3, norms=fold['norms']).matrix),
                  candidate_neural_outcomes_read=False, behavioral_fits=0, held_evaluation_performed=False,
                  human_fit_accepted=False, goal_complete=False, actual_process_seconds=time.process_time()-cpu,
                  wall_seconds=time.monotonic()-start)
    write_json(output, result)
    return result


def screen(registration, bank, output):
    output, bank = Path(output).resolve(), Path(bank).resolve()
    if output.exists():
        raise FileExistsError('No repeat of an unchanged scientific comparison')
    start, cpu = time.monotonic(), time.process_time()
    reg, jobs, fold, train, reference, ref, physical = context_inputs(registration)
    native = read(bank)
    if (native['status'] != 'verified' or native['schema'] != reg['bank_schema']
            or native['jobs_manifest_sha256'] != reg['jobs']['sha256']
            or native['collector_sha256'] != reg['native_collector']['sha256']
            or native['native_data_paths'] != 1620 or len(native['jobs']) != 3
            or not all(j['status'] == 'verified' for j in native['jobs'])
            or len(native['candidates']) != 4
            or {a['candidate']['id'] for a in native['candidates']} != set(reg['candidate_ids'])):
        raise ValueError('Complete independently verified native bank must precede choice scoring')
    h = make_target(train, 3, norms=fold['norms']).matrix
    baseline = metrics(ref, 3, h)
    cases = []
    for job,spec in point_jobs(jobs):
        entry = next(c for c in native['candidates'] if c['candidate']['id'] == spec['id'])
        if entry['candidate'] != spec or entry['image_indices'] != reference['image_indices']:
            raise ValueError('Native model identity or stimulus alignment changed')
        rows = load_rows(entry)
        if stream_map(rows, reference['image_indices']) != physical:
            raise ValueError('Actual seed, slot, source, label or noise pairing changed')
        measured = metrics(rows, 3, h)
        differences = {n: measured[n]-baseline[n] for n in GUARDS}
        guards = {n: differences[n] <= 1e-12 for n in GUARDS}
        eligible = bool(entry['readout_eligible'] and reference['readout_eligible'])
        passed = eligible and all(guards.values())
        cases.append(dict(task='3class', context='source_0', candidate=spec,
                          reference_endpoint=bind(reference['endpoint_path']), candidate_endpoint=bind(entry['endpoint_path']),
                          image_indices=reference['image_indices'], pilot_source_ids=sorted({r['source_id'] for r in ref}),
                          original_ownTRAIN_signature=fold['train_signature'], pilot_TRAIN_signature=training_signature(train),
                          human_TRAIN_rows=len(train), native_paths_per_arm=405, actual_repeats_per_image=3,
                          native_controls_eligible=eligible, reference_metrics=baseline, candidate_metrics=measured,
                          metrics_diagnostic_only_if_native_controls_invalid=not eligible,
                          differences=differences, choice_guards=guards,
                          original_human_human_margins=fold['human_human_margins'],
                          eligible_for_matched_TRAIN_observer_calibration=passed,
                          status='choiceguards_passed_observer_not_run' if passed else 'choiceguard_or_native_control_failed_no_observer',
                          held_human_outcomes_used=False))
    result = dict(schema='fixed_link_time_scale_external_R3_choice_screen_v29', status='independent_review_pending',
                  recorded_at=datetime.now(timezone.utc).isoformat(), registration=bind(registration), native_bank=bind(bank),
                  cases=cases, candidates_passing_choiceguards=sum(c['eligible_for_matched_TRAIN_observer_calibration'] for c in cases),
                  new_native_paths=0, new_observer_fits=0, held_evaluation_performed=False,
                  whole_pipeline_or_final_R10_promotion=False, human_fit_accepted=False, goal_complete=False,
                  actual_process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-start)
    output.mkdir(parents=True)
    write_json(output/'report.json', result)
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
    parser.add_argument('--registration', type=Path, required=True)
    parser.add_argument('--bank', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    if not args.preflight and args.bank is None:
        parser.error('--bank is required for a measured comparison')
    result = preflight(args.registration, args.output) if args.preflight else screen(args.registration, args.bank, args.output)
    print(json.dumps(dict(status=result['status'], eligible=result.get('candidates_passing_choiceguards'))))
