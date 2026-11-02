"""Derive one causal urgency view and screen only each original outer TRAIN.

No observation fitting, new neural simulation, held-out scoring, threshold grid
or human-data modification. Five inner source blocks are inside each TRAIN,
never borrowed from other outer folds.
"""
from __future__ import annotations
import os
for _n in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_n] = '1'
import argparse, hashlib, json, sys, time
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import rel_entr
from behavioral.pilot.common import read, sha, write
from behavioral.pilot.observation import make_native
from behavioral.research.pooled_observation import make_target
from behavioral.research.pooled_protocol import read_rows, training_signature
from behavioral.research.case_locked_readout import apply_policy, require_row_policy
from behavioral.research.collapsing_readout import apply_collapsing
from decision.readout import causal_rates
from tools.derive_lower_readout_views import source_inventory, load_batch, REFERENCE_RUN, INPUT_RUN
from tools.fit_input_compression import checked_inputs


def inner_blocks(train, k):
    labels = defaultdict(set)
    for row in train:
        labels[row['source_id']].add(int(row['true_label_vision']))
    if any(len(v) != 1 for v in labels.values()):
        raise ValueError('A source cannot change its true class')
    blocks = [set() for _ in range(5)]
    for label in range(k):
        sources = [s for s, values in labels.items() if values == {label}]
        if len(sources) < 5:
            raise ValueError('Each own TRAIN needs five source blocks for every class')
        sources.sort(key=lambda s: hashlib.sha256(('urgency-inner-seed0|'+s).encode()).hexdigest())
        for index, source in enumerate(sources):
            blocks[index % 5].add(source)
    if set.union(*blocks) != set(labels) or sum(map(len, blocks)) != len(labels):
        raise ValueError('Inner sources must be disjoint and cover only this TRAIN')
    return blocks


def choice_metrics(train, rows, norms, k):
    sources = {r['source_id'] for r in train}; target = make_target(train, k, norms=norms)
    model = make_native([r for r in rows if r['source_id'] in sources], k)
    if target.groups != model.groups:
        raise ValueError('Own-TRAIN source/noise/class alignment differs')
    keep = np.isfinite(target.matrix).all(axis=1); h, m = target.matrix[keep], model.matrix[keep]
    labels = np.asarray([g[1] for g in target.groups])[keep]; mid = .5*(h+m)
    jsd = float(np.mean(np.sum(.5*rel_entr(h, mid)+.5*rel_entr(m, mid), axis=1))/np.log(2))
    accuracy = float(np.mean(abs(h[np.arange(len(h)), labels]-m[np.arange(len(m)), labels])))
    return dict(choice_jsd=jsd, accuracy_mae=accuracy, choice_score=.5*(jsd/norms['choice_jsd']+accuracy))


def project(raw, rows, policy):
    rates = causal_rates(raw['pool_counts'][[r['slot'] for r in rows]]); clock = raw['time_ms']
    old = apply_policy(rates, clock, policy, window_ms=1000.)
    new = apply_collapsing(rates, clock, gate_fraction=policy['gate_fraction']); result = []
    finite = lambda v: float(v) if np.isfinite(v) else None
    for i, source in enumerate(rows):
        require_row_policy(source, policy)
        if (source['choice'] != old['choice'][i] or source['tie'] != bool(old['tie'][i])
                or source['timeout'] != bool(old['timeout'][i])):
            raise ValueError('The source H20 choice cannot be reproduced')
        for field, value in [('L_s', finite(old['neural_latency_ms'][i]/1000.)),
                             ('gap_hz', finite(old['confidence_rate_gap_hz'][i]))]:
            if (source[field] is None) != (value is None) or value is not None and not np.isclose(source[field], value, rtol=0, atol=1e-9):
                raise ValueError('Source H20 clock/gap cannot be reproduced')
        result.append(dict(source, choice=int(new['choice'][i]), tie=bool(new['tie'][i]), timeout=bool(new['timeout'][i]),
            L_s=finite(new['neural_latency_ms'][i]/1000.), gap_hz=finite(new['confidence_rate_gap_hz'][i]),
            readout_rule='linear_collapse_gated_same_winner', readout_floor_hz=10.,
            readout_plateau_fraction=.5, readout_floor_fraction=1.))
    return result


def run(output):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve every actual causal readout screen')
    local = ROOT.parent/'work/pooled_human_fit_20261101'
    registration = ROOT/'research/COLLAPSING_READOUT_20261102_v2.json'
    reg = read(registration); cp = local/'collapsing_readout_controls_01.json'; controls = read(cp)
    if (controls['status'] != 'technical_controls_passed' or controls['code_sha256'] != sha(ROOT/'behavioral/research/collapsing_readout.py')
            or reg['technical_control_evidence']['sha256'] != sha(cp)):
        raise ValueError('Bound, eligible actual-spike controls required')
    protocol, native, _, _ = checked_inputs(reg['physical_banks']['path'])
    original, original_proof = source_inventory(REFERENCE_RUN); changed, changed_proof = source_inventory(INPUT_RUN)
    sources = dict(original, **changed); humans = read_rows(protocol['dataset']['trials_path'])
    lp = local/'input_compression_fit_01/outer_ledger.json'; ledger = read(lp)
    if ledger['status'] != 'complete':
        raise ValueError('Completed unchanged H20 observers required')
    output.mkdir(parents=True); tick = time.monotonic(); tasks = {}; bindings = []
    def progress(task, **fields):
        p = dict(task=task, phase='derive_collapsing_native_views_and_own_TRAIN_screen',
            elapsed_seconds=time.monotonic()-tick, process_id=os.getpid(), new_fits=0, new_native_paths=0, **fields)
        write(output/'progress.json', p); print('COLLAPSING_READOUT '+json.dumps(p), flush=True)
    for task in ('3class', '4class'):
        k = int(task[0]); points = {}; people = [r for r in humans if r['task'] == task]
        attempt = next(a for a in ledger['attempts'] if a['task'] == task)
        if sha(attempt['result_path']) != attempt['result_sha256']:
            raise ValueError('Cached H20 observer bank changed')
        fitted = read(attempt['result_path'])
        for physical, entry in native[task].items():
            buckets = defaultdict(list)
            for row in entry['rows']:
                p = row['physical_native_path']; buckets[p['ref'], p['batch']].append(row)
            records = []; name = 'urgency-'+physical
            for done, ((ref, batch), selected) in enumerate(sorted(buckets.items()), 1):
                job, inv = sources[ref]; meta, raw = load_batch(inv, batch, k)
                for row in selected:
                    item = meta['items'][row['slot']]
                    if row['repeat'] != 0 or meta['setting'] != row['setting'] or any(item[n] != row[n] for n in ('index', 'source_id', 'noise_level', 'label', 'repeat')):
                        raise ValueError('Actual image/stream/slot/circuit alignment changed')
                records.extend(dict(r, derived_readout_view=name) for r in project(raw, selected, job['decision_readout']))
                bindings.append(dict(task=task, physical_candidate=physical, ref=ref, version=1, batch=batch,
                    activity_sha256=meta['artifacts']['activity.npz']['sha256'], selected_slots=[r['slot'] for r in selected]))
                if done == len(buckets) or done == 1 or done % 20 == 0:
                    progress(task, candidate=name, done=done, total=len(buckets))
            if len(records) != 180*k or {r['index'] for r in records} != set(range(180*k)):
                raise ValueError('Full actual noisy-image coverage required')
            records.sort(key=lambda r: r['index']); path = output/(task+'_'+name+'.jsonl')
            with path.open('x', encoding='utf-8') as stream:
                for row in records:
                    stream.write(json.dumps(row, separators=(',', ':'), allow_nan=False)+'\n')
            points[name] = dict(rows=records, physical_candidate=physical, specification=dict(input=entry['specification'], readout=reg['parameters']),
                endpoint_path=str(path), endpoint_sha256=sha(path), readout_eligible=controls['tasks'][task]['eligible'])
        contexts = []
        for grouping in ('source', 'subject'):
            field = 'source_id' if grouping == 'source' else 'subject_id'
            for fold in protocol['tasks'][task]['folds'][grouping]:
                train = [r for r in people if r[field] in set(fold['train_ids'])]
                if training_signature(train) != fold['train_signature']:
                    raise ValueError('Original TRAIN signature changed')
                base = choice_metrics(train, native[task]['unchanged']['rows'], fold['norms'], k)
                old = next(c for c in fitted['contexts'] if c['grouping'] == grouping and c['fold'] == fold['fold'])['cases']['unchanged']
                if sha(old['path']) != old['sha256']:
                    raise ValueError('Own-TRAIN reference calibration changed')
                for key in ('choice_jsd', 'accuracy_mae'):
                    np.testing.assert_allclose(base[key], read(old['path'])['training'][key], atol=1e-12, rtol=0)
                blocks = inner_blocks(train, k); block_people = [[r for r in train if r['source_id'] in block] for block in blocks]
                base_blocks = [choice_metrics(rows, native[task]['unchanged']['rows'], fold['norms'], k) for rows in block_people]
                candidates = []
                for name, point in points.items():
                    metrics = choice_metrics(train, point['rows'], fold['norms'], k)
                    inner = [choice_metrics(rows, point['rows'], fold['norms'], k) for rows in block_people]
                    gains = [1-m['choice_score']/r['choice_score'] if r['choice_score'] > 0 else 0. for m, r in zip(inner, base_blocks)]
                    stable = sum(v >= .05 for v in gains)
                    eligible = point['readout_eligible'] and stable >= 3 and all(metrics[n] <= base[n]+.001 for n in ('choice_jsd', 'accuracy_mae'))
                    candidates.append(dict(candidate=name, metrics=metrics, inner_source_block_gains=gains,
                        blocks_showing_gain=stable, eligible=bool(eligible)))
                eligible = [p for p in candidates if p['eligible']]
                minimum = min((p['metrics']['choice_score'] for p in eligible), default=None)
                tied = [p for p in eligible if p['metrics']['choice_score'] <= minimum+1e-12]
                best = min(tied, key=lambda p: (
                    0 if points[p['candidate']]['physical_candidate'] == 'unchanged' else 1,
                    2-points[p['candidate']]['specification']['input'].get('gain_fraction', 1.)-points[p['candidate']]['specification']['input'].get('contrast_fraction', 1.), p['candidate'])) if eligible else None
                contexts.append(dict(grouping=grouping, fold=int(fold['fold']), train_signature=fold['train_signature'],
                    reference=base, inner_source_blocks=[sorted(b) for b in blocks], candidates=candidates,
                    selected=best['candidate'] if best else None, held_outcomes_used=False, observation_fitting_performed=False))
                progress(task, phase_detail='own_TRAIN_choice_stability', grouping=grouping, fold=fold['fold'], selected=best['candidate'] if best else None)
        tasks[task] = dict(points={n: {key: value for key, value in p.items() if key != 'rows'} for n, p in points.items()},
            contexts=contexts, eligible_contexts=sum(c['selected'] is not None for c in contexts),
            human_rows=len(people), actual_native_paths_per_physical_point=180*k, new_native_paths=0)
    result = dict(schema='single_causal_collapsing_bound_TRAIN_screen_v1', status='own_TRAIN_stability_screen_locked',
        registration=dict(path=str(registration), sha256=sha(registration)), controls=dict(path=str(cp), sha256=sha(cp)),
        original_bank=original_proof, input_bank=changed_proof, tasks=tasks, source_batch_bindings=bindings,
        producer_sha256=sha(__file__), readout_sha256=sha(ROOT/'behavioral/research/collapsing_readout.py'),
        new_native_paths=0, new_fits=0, held_outcomes_evaluated=False, raw_human_values_changed=False,
        source_norms_and_folds_unchanged=True, wall_seconds=time.monotonic()-tick, goal_complete=False)
    write(output/'manifest.json', result); return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); value = run(a.output)
    print(json.dumps(dict(status=value['status'], eligible_contexts={t: v['eligible_contexts'] for t, v in value['tasks'].items()}, new_fits=0)))
