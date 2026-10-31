"""Locate evidence versus early-decision errors in preserved full-Wang R10 paths.

Fixed-time argmax probes are descriptive activity measurements, not new decision
policies. Their TEST labels never fit a connector or select a readout here.
"""
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
from pathlib import Path
import argparse
import json
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from behavioral.pilot.common import read, write, sha, artifact
from decision.readout import causal_rates
from tools.kernel_sampling_data import checked_subset

LATENCIES = (100., 250., 500., 1000., 1500.)


def unique_argmax(values):
    values = np.asarray(values)
    return np.where((values == values.max(axis=-1, keepdims=True)).sum(axis=-1) == 1,
                    values.argmax(axis=-1), -1)


def summary(rows, field, k):
    y = np.array([r['label'] for r in rows]); p = np.array([r[field] for r in rows])
    matrix = np.zeros((k, k+1), dtype=int)
    for true, choice in zip(y, p):
        matrix[true, choice if choice >= 0 else k] += 1
    recall = [float(np.mean(p[y == c] == c)) for c in range(k)]
    return dict(n=len(rows), balanced_accuracy=float(np.mean(recall)), recall=recall,
                confusion=matrix.tolist(), unresolved=int((p < 0).sum()))


def run(bank, output):
    bank, output = Path(bank).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve each trajectory diagnosis')
    value = read(bank); task = value['jobs'][0]['task']; k = int(task[0])
    proof, entry, endpoints = checked_subset(bank, task)
    observed = {}; rows = []
    for row in endpoints:
        path = row['physical_native_path']
        observed[(path['ref'], path['batch'], path['slot'])] = row['choice']
    for raw in proof['inputs']:
        shard = read(raw['proof']); run_id = shard['run_id']
        jobs = ROOT/'dist/kaggle_parallel_vision'/run_id/'jobs_manifest.json'
        job = next(j for j in read(jobs)['jobs'] if j['kernel_slug'] == raw['ref'])
        inv = read(ROOT.parent/'work/kaggle_parallel_vision'/run_id/'artifact_inventory'/(job['job']+'.json'))
        for batch in job['native_plan']['batches']:
            if all(item is None or 'control' in item for item in batch['items']):
                continue
            prefix = 'human_outputs/batches/batch_'+f"{batch['index']:04d}"+'/'
            with np.load(artifact(inv, prefix+'activity.npz'), allow_pickle=False) as a:
                rates = causal_rates(a['pool_counts']); time = a['time_ms']
                evidence = a['input_evidence'].copy()
            with np.load(artifact(inv, prefix+'selected_readout.npz'), allow_pickle=False) as a:
                chosen = a['choice'].copy()
            window = batch['setting']['window_ms']
            boundaries = np.rint(np.linspace(50., 50.+window, 31)/.1)*.1
            neural, sensory = {}, {}
            for latency in LATENCIES:
                index = np.searchsorted(time, 50.+latency, side='right')-1
                neural[str(latency)] = unique_argmax(rates[:, :, index])
                duration = np.clip(50.+latency-boundaries[:-1], 0, np.diff(boundaries))
                sensory[str(latency)] = unique_argmax(np.sum(evidence*duration[None, :, None], axis=1))
            for slot, item in enumerate(batch['items']):
                if item is None:
                    continue
                key = (raw['ref'], batch['index'], slot)
                if key not in observed or observed[key] != int(chosen[slot]):
                    raise ValueError('Raw activity path does not match independently verified endpoint')
                record = dict(item, ref=raw['ref'], batch=batch['index'], slot=slot,
                              locked_choice=int(chosen[slot]))
                for latency in LATENCIES:
                    record['rates_'+str(latency)] = int(neural[str(latency)][slot])
                    record['evidence_'+str(latency)] = int(sensory[str(latency)][slot])
                rows.append(record)
            print(json.dumps(dict(task=task, native_paths_checked=len(rows))), flush=True)
    if len(rows) != len(endpoints) or len(rows) != 2000:
        raise ValueError('This registered four-choice diagnosis requires all2000 R10 data paths')
    result = dict(schema='fixed_time_kernel_native_diagnosis_v1', status='complete', task=task,
        input_bank=str(bank), input_sha256=sha(bank), code_sha256=sha(__file__),
        native_paths=len(rows), fixed_probes_after_stimulus_on_ms=LATENCIES,
        locked_decision=summary(rows, 'locked_choice', k), by_time={}, new_fits=0,
        TEST_used_to_select_parameters=False, human_fit_accepted=False, goal_complete=False,
        interpretation='Fixed-time unique argmax of50ms causal population rates and integrated positive input; not a new thresholded decision rule or human validation')
    for latency in LATENCIES:
        key = str(latency); field = 'rates_'+key
        result['by_time'][key] = dict(population_activity=summary(rows, field, k),
            sensory_evidence=summary(rows, 'evidence_'+key, k),
            early_wrong_then_correct=sum(r['locked_choice'] >= 0 and r['locked_choice'] != r['label'] and r[field] == r['label'] for r in rows),
            early_correct_then_wrong=sum(r['locked_choice'] == r['label'] and r[field] != r['label'] for r in rows))
    output.mkdir(parents=True); write(output/'paths.json', rows); write(output/'comparison.json', result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('bank', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args(); r = run(a.bank, a.output)
    print(json.dumps({key:r[key] for key in ('status', 'task', 'locked_decision', 'by_time')}))
