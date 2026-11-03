"""Paired source0 TRAIN choice gates for the registered K4 class-mix pilot."""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_key] = '1'
from pathlib import Path
import argparse
import json
import time

from tools.screen_nmda_charge_choices import GUARDS, own_rows, rows_for, bound
from tools.seal_nmda_charge_image_review import read, meta, write_new
from tools.propose_wang_bo_contexts import metrics
from behavioral.research.pooled_protocol import training_signature
from behavioral.research.pooled_observation import make_target
from behavioral.pilot.observation import make_native
from behavioral.research.case_locked_readout import require_row_policy

ROOT = Path(__file__).resolve().parents[1]


def inputs(registration, bank_path):
    reg = read(registration)
    for name, digest in reg['source_sha256'].items():
        if meta(ROOT / name)['sha256'] != digest:
            raise ValueError('Registered behavioral comparison source changed: ' + name)
    assert reg['choice_guards'] == list(GUARDS) and reg['nonworse_tolerance'] == 1e-12
    jobs = bound(reg['jobs_manifest']); design = bound(reg['design'])
    bank = read(bank_path)
    if (bank['schema'] != 'verified_class_mix_fixed_Wang_source0_R3_v29' or bank['status'] != 'verified'
            or bank['jobs_manifest'] != reg['jobs_manifest'] or bank['native_data_paths'] != 600
            or len(bank['jobs']) != 2 or any(j['status'] != 'verified' for j in bank['jobs'])):
        raise ValueError('Full independently verified600-path bank required before human scoring')
    protocol = bound(reg['protocol']); dataset = protocol['dataset']
    if meta(dataset['trials_path'])['sha256'] != dataset['trials_sha256']:
        raise ValueError('Original25200 observations changed')
    fold = next(f for f in protocol['tasks']['4class']['folds']['source'] if f['fold'] == 0)
    if fold['train_signature'] != design['human_TRAIN_signature']:
        raise ValueError('Wrong original human TRAIN owner')
    full = own_rows(dataset['trials_path'], '4class', fold)
    rows = []; streams = {}; ids = set(); candidates = []
    if len(bank['candidates']) != 2:
        raise ValueError('Both disjoint native shards required')
    for entry in bank['candidates']:
        if (entry['task'] != '4class' or not entry['human_supervised_connector']
                or entry['Wang_parameters_changed'] or not entry['connector_weights_changed']):
            raise ValueError('Misleading connector/circuit scope')
        shard_ids = entry['image_indices']
        if ids & set(shard_ids): raise ValueError('Overlapping candidate shards')
        rr, ss = rows_for(entry, shard_ids, '4class')
        if set(streams) & set(ss): raise ValueError('Native path reused across shards')
        ids.update(shard_ids); streams.update(ss); rows.extend(rr); candidates.append(entry['candidate'])
    assert len(ids) == 200 and len(rows) == len(streams) == 600 and candidates[0] == candidates[1]
    cached = bound(design['cached_K4_reference_R10_bank'])
    if cached['status'] != 'verified': raise ValueError('Independently verified actual cached reference required')
    reference = next(j for j in cached['jobs'] if j['task'] == '4class')
    reference_rows, reference_streams = rows_for(reference, sorted(ids), '4class')
    if streams != reference_streams:
        raise ValueError('Reference/candidate stimuli/seed/replica slots are not paired')
    policy = jobs['jobs'][0]['decision_readout']
    if any(j['decision_readout'] != policy for j in jobs['jobs']):
        raise ValueError('Same exact main-model readout required')
    for row in rows + reference_rows: require_row_policy(row, policy)
    sources = {r['source_id'] for r in rows}
    if len(sources) != 40 or not sources.issubset(fold['train_ids']):
        raise ValueError('Only registered source0 TRAIN sources may enter the pilot')
    train = [r for r in full if r['source_id'] in sources]
    if len(train) != 4000 or len({r['subject_id'] for r in train}) != 20:
        raise ValueError('All20people/all5noises required on every pilot source')
    eligible = all(e['readout_eligible'] for e in bank['candidates']) and reference['readout_eligible']
    return reg, bank, fold, train, dict(candidate=rows, reference=reference_rows), dict(
        candidate=candidates[0], native_controls_eligible=bool(eligible), image_indices=sorted(ids),
        pilot_source_ids=sorted(sources), pilot_TRAIN_signature=training_signature(train),
        candidate_endpoints=[meta(c['endpoint_path']) for c in bank['candidates']],
        reference_endpoint=meta(reference['endpoint_path']))


def screen(registration, bank_path, output):
    cpu, tick = time.process_time(), time.monotonic()
    output = Path(output)
    if output.exists(): raise FileExistsError('Preserve every native choice screen')
    reg, bank, fold, train, rows, scope = inputs(registration, bank_path)
    target = make_target(train, 4, norms=fold['norms'])
    measured = {name: metrics(rr, 4, target.matrix) for name, rr in rows.items()}
    guards = {g: measured['candidate'][g] <= measured['reference'][g] + 1e-12 for g in GUARDS}
    result = dict(schema='paired_K4_class_mix_ownTRAIN_choice_screen_v29', status='TRAIN_choice_screen_complete',
        registration=meta(registration), native_bank=meta(bank_path), **scope,
        candidate_metrics=measured['candidate'], reference_metrics=measured['reference'], choice_guards=guards,
        eligible_for_matched_TRAIN_observer_calibration=scope['native_controls_eligible'] and all(guards.values()),
        original_ownTRAIN_signature=fold['train_signature'], original_human_human_margins=fold['human_human_margins'],
        human_rows=4000, original_outer_TRAIN_rows=11200, people=20, noisy_images=200, native_repeats=3,
        response_matrices=dict(human=target.matrix.tolist(),
            candidate=make_native(rows['candidate'], 4).matrix.tolist(),
            reference=make_native(rows['reference'], 4).matrix.tolist()),
        observer_fits=0, held_human_outcomes_read=False, best_replaced=False,
        human_fit_accepted=False, Wang_added_value_established=False, goal_complete=False,
        actual_process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-tick)
    write_new(output, result)
    print(json.dumps(dict(status=result['status'], qualified=result['eligible_for_matched_TRAIN_observer_calibration'])))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('registration', 'bank', 'output'): p.add_argument('--'+key, type=Path, required=True)
    a = p.parse_args(); screen(a.registration, a.bank, a.output)
