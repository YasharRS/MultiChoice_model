"""Derive a technically qualified lower bound from existing full Wang spikes.

No human outcomes, fitting, new neural simulation or changed neuron/input
parameters. Background/preferred controls choose the lowest qualified bound
from10/15Hz. All image views retain50ms causal rates/dwell and the old gate.
The source20Hz outcome is reproduced before any alternative is exported.
"""
from __future__ import annotations
import os
for _n in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_n] = '1'
import argparse, copy, json, sys, time
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from behavioral.pilot.common import read, sha, write
from behavioral.research.case_locked_readout import apply_policy, row_metadata, require_row_policy
from behavioral.research.case_parallel_gpu import validate_counts
from behavioral.research.control_eligibility import preferred_response
from decision.readout import causal_rates
from tools.collect_kaggle_wang_results import Inventory
from tools.fit_input_compression import checked_inputs

REFERENCE_RUN = '20261031t201300z-current-r10-20261101t213001z'
INPUT_RUN = '20261031t201300z-input-cmp-20261102t014756z'
LOWER_BOUNDS = (10., 15.)
READOUT_SOURCES = ('decision/readout.py', 'behavioral/research/case_locked_readout.py',
    'behavioral/research/gated_sustained_readout.py', 'behavioral/research/dominance_readout.py',
    'behavioral/research/sustained_readout.py')


def project(raw, rows, old_policy, new_policy):
    """Use actual slots, never class labels, to compute causal alternatives."""
    k = raw['pool_counts'].shape[1]; validate_counts(raw, k)
    slots = [r['slot'] for r in rows]
    if len(slots) != len(set(slots)) or any(not 0 <= s < 20 for s in slots):
        raise ValueError('Each actual physical slot must occur once per view batch')
    rates = causal_rates(raw['pool_counts'][slots]); clock = raw['time_ms']
    old = apply_policy(rates, clock, old_policy, window_ms=1000.)
    new = apply_policy(rates, clock, new_policy, window_ms=1000.)
    def number(a):
        return float(a) if np.isfinite(a) else None
    result = []
    for i, row in enumerate(rows):
        require_row_policy(row, old_policy)
        if (int(old['choice'][i]) != row['choice'] or bool(old['tie'][i]) != row['tie']
                or bool(old['timeout'][i]) != row['timeout']):
            raise ValueError('The preserved source decision cannot be reproduced')
        for field, value in (('L_s', number(old['neural_latency_ms'][i] / 1000.)),
                             ('gap_hz', number(old['confidence_rate_gap_hz'][i]))):
            if (value is None) != (row[field] is None) or value is not None and not np.isclose(value, row[field], atol=1e-9, rtol=1e-10):
                raise ValueError('Source neural clock/gap differs from actual counts')
        result.append(dict(row, choice=int(new['choice'][i]), tie=bool(new['tie'][i]), timeout=bool(new['timeout'][i]),
            L_s=number(new['neural_latency_ms'][i] / 1000.), gap_hz=number(new['confidence_rate_gap_hz'][i]),
            threshold_hz=new_policy['threshold_hz'], readout_gate_fraction=new_policy['gate_fraction'], **row_metadata(new_policy)))
        require_row_policy(result[-1], new_policy)
    return result


def source_inventory(run):
    work = ROOT.parent/'work/kaggle_parallel_vision'/run
    path = ROOT/'dist/kaggle_parallel_vision'/run/'jobs_manifest.json'; manifest = read(path)
    state_path = work/'terminal_deployment_01.json'; state = read(state_path)
    proof_path = work/'verified_01/comparison.json'; proof = read(proof_path)
    if (proof['status'] != 'verified' or proof['jobs_manifest_sha256'] != sha(path)
            or proof['deployment_sha256'] != sha(state_path) or state['run_id'] != run):
        raise ValueError('Verified exact-version source bank is required')
    values = {}
    for job in manifest['jobs']:
        saved = state['jobs'][job['job']]
        if saved['status'] != 'COMPLETE' or saved['version_number'] != 1 or saved['ref'] != job['kernel_slug']:
            raise ValueError('Actual frozen source version differs')
        values[job['kernel_slug']] = (job, Inventory(work/'artifact_inventory'/(job['job']+'.json'), job, saved, work))
    return values, dict(path=str(proof_path), sha256=sha(proof_path))


def load_batch(inv, batch, k):
    prefix = f'human_outputs/batches/batch_{batch:04d}/'; metadata = inv.json(prefix+'batch.json')
    inv.bound(prefix+'activity.npz', metadata['artifacts']['activity.npz'])
    with np.load(inv.get(prefix+'activity.npz'), allow_pickle=False) as z:
        raw = {n: z[n].copy() for n in ('pool_counts', 'time_ms')}
    validate_counts(raw, k)
    return metadata, raw


def qualify(job, inv):
    k = job['n_choices']; proof = {}; controls = {}
    for batch in (0, 1):
        meta, raw = load_batch(inv, batch, k); rates = causal_rates(raw['pool_counts'])
        controls[str(batch)] = meta['artifacts']['activity.npz']['sha256']
        for threshold in LOWER_BOUNDS:
            policy = dict(job['decision_readout'], threshold_hz=threshold)
            result = apply_policy(rates, raw['time_ms'], policy, window_ms=1000.)
            row = proof.setdefault(str(threshold), dict(policy=policy))
            if batch == 0:
                row['background_crossings'] = int(np.count_nonzero(~result['timeout']))
            else:
                row['preferred'] = preferred_response(meta['items'], result['choice'], k)
    for row in proof.values():
        row['eligible'] = row['background_crossings'] <= 1 and row['preferred']['eligible']
    eligible = [h for h in LOWER_BOUNDS if proof[str(h)]['eligible']]
    return dict(chosen_threshold_hz=min(eligible) if eligible else None, controls=proof,
        actual_control_source=dict(ref=job['kernel_slug'], version=1, activity_sha256=controls),
        human_outcomes_used=False, technical_controls_not_neural_repeats=True,
        criterion='Lowest10/15Hz with<=1/20backgroundcrossings and the unchanged minimal preferred-response criterion.')


def derive(output):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve every actual offline readout derivation')
    input_bank = ROOT.parent/'work/kaggle_parallel_vision'/INPUT_RUN/'verified_01/comparison.json'
    protocol, native, _, _ = checked_inputs(input_bank)
    original, reference_proof = source_inventory(REFERENCE_RUN)
    changed, input_proof = source_inventory(INPUT_RUN); all_sources = dict(original, **changed)
    controls = {}
    for task in ('3class', '4class'):
        job, inv = next((j, inv) for j, inv in original.values() if j['tasks'] == [task] and j['native_plan']['coverage']['shard_index'] == 0)
        controls[task] = qualify(job, inv)
    output.mkdir(parents=True); started = time.monotonic(); tasks = {}; bindings = []
    result = dict(schema='full_spiking_lower_threshold_views_v1', status='deriving', reference=reference_proof, input=input_proof,
        chosen_bounds_from_controls=controls, readout_code_sha256={n: sha(ROOT/n) for n in READOUT_SOURCES},
        producer_sha256=sha(__file__), new_neural_paths=0, original_physical_paths_reused=True,
        human_outcomes_used=False, human_parameters_fitted=False, input_or_neuronal_parameters_changed=False,
        neural_repeat_count_increased=False, goal_complete=False)
    for task in ('3class', '4class'):
        threshold = controls[task]['chosen_threshold_hz']; points = {}
        if threshold is None:
            tasks[task] = dict(status='no_eligible_lower_threshold', points=points); continue
        for physical, entry in native[task].items():
            rows = entry['rows']; buckets = defaultdict(list)
            for row in rows:
                if row['repeat'] != 0:
                    raise ValueError('Only the actual paired R1 paths may enter these views')
                p = row['physical_native_path']; buckets[p['ref'], p['batch']].append(row)
            records = []; view = 'lower-h'+format(threshold, 'g')+'-'+physical
            for done, ((ref, batch), selected) in enumerate(sorted(buckets.items()), 1):
                job, inv = all_sources[ref]; meta, raw = load_batch(inv, batch, int(task[0]))
                old_policy = job['decision_readout']; new_policy = dict(old_policy, threshold_hz=threshold)
                for row in selected:
                    item = meta['items'][row['slot']]
                    if (item is None or meta['setting'] != row['setting']
                            or any(item[n] != row[n] for n in ('index', 'source_id', 'noise_level', 'label', 'repeat'))):
                        raise ValueError('Image/label/noise/physical-slot source alignment differs')
                projected = project(raw, selected, old_policy, new_policy)
                for row in projected:
                    records.append(dict(row, derived_readout_view=view))
                bindings.append(dict(task=task, physical_candidate=physical, ref=ref, version=1, batch=batch,
                    activity_sha256=meta['artifacts']['activity.npz']['sha256'], selected_slots=[r['slot'] for r in selected]))
                if done == 1 or done % 20 == 0 or done == len(buckets):
                    progress = dict(task=task, stage='derive_lower_readout_from_actual_spikes', phase='causal_readout_projection',
                        candidate=view, done=done, total=len(buckets), elapsed_seconds=time.monotonic()-started,
                        new_neural_paths=0, new_fits=0, process_id=os.getpid())
                    write(output/'progress.json', progress); print('LOWER_READOUT '+json.dumps(progress), flush=True)
            if len(records) != 180*int(task[0]) or {r['index'] for r in records} != set(range(len(records))):
                raise ValueError('Full noisy image coverage must remain aligned')
            records.sort(key=lambda r: r['index']); path = output/(task+'_'+view+'.jsonl')
            with path.open('x', encoding='utf-8') as stream:
                for row in records:
                    stream.write(json.dumps(row, separators=(',', ':'), allow_nan=False)+'\n')
            points[view] = dict(physical_candidate=physical, endpoint_path=str(path), endpoint_sha256=sha(path),
                policy=new_policy, specification=dict(input=entry['specification'], readout=new_policy),
                readout_eligible=True, actual_native_paths=len(records), new_native_paths=0)
        tasks[task] = dict(status='derived_with_preserved_causal_readout', points=points, chosen_threshold_hz=threshold)
        result.update(tasks=tasks, source_batch_bindings=bindings, wall_seconds=time.monotonic()-started)
        write(output/'manifest.json', result)
    result.update(status='derived_source_policy_reproduced', tasks=tasks, source_batch_bindings=bindings,
                  wall_seconds=time.monotonic()-started)
    write(output/'manifest.json', result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); r = derive(a.output)
    print(json.dumps(dict(status=r['status'], tasks={t: d['status'] for t, d in r['tasks'].items()}, new_neural_paths=0)))
