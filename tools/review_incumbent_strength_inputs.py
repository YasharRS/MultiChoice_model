"""Independent archived-bin integration of Goal34 confidence features; no fit."""
from pathlib import Path
import argparse, hashlib, json, sys, time
from collections import Counter
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from tools.score_goal33_native_point import read, bind, bound
from tools.kaggle_parallel_vision import write_json


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def key(row):
    data = dict(source_id=str(row['source_id']), noise_level=float(row['noise_level']),
                label=int(row['label']), repeat=int(row['repeat']))
    data.update({n: row[n] for n in ('slot', 'index', 'physical_native_path') if n in row})
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def review(preparation, output):
    if Path(output).exists(): raise FileExistsError('Preserve independent input reviews')
    cpu, tick = time.process_time(), time.monotonic()
    prepared = read(preparation)
    if (prepared['status'] != 'prepared_no_fits' or prepared['human_rows'] != 8400
            or prepared['participants'] != 20 or prepared['held_human_outcomes_read']):
        raise ValueError('Original complete source0 TRAIN-only preparation required')
    for name, sha in prepared['source_sha256'].items():
        if bind(ROOT / name)['sha256'] != sha: raise ValueError('Prepared source changed')
    folds = bound(prepared['source_folds']); arms = {}
    edges = np.rint(np.linspace(50., 1050., 31) / .1).astype(int)
    ticks = np.arange(edges[0], edges[-1])
    bins = np.searchsorted(edges[1:], ticks, side='right')
    for arm, spec in prepared['arms'].items():
        rows = bound(spec['native_rows']); proof = bound(spec['proof'])
        if bind(spec['values']['path']) != spec['values']: raise ValueError('Feature cache changed')
        with np.load(spec['values']['path'], allow_pickle=False) as archive:
            values = archive['values'].copy()
        if values.shape != (420,) or len(rows) != 420 or len(proof['proofs']) != 420:
            raise ValueError('All original native paths required')
        if proof['keys'] != [key(row) for row in rows] or len(set(proof['keys'])) != 420:
            raise ValueError('Physical image/noise/slot identities changed')
        labels = {}
        last = None; data = None; verified = set(); unique = omitted = 0; max_error = 0.
        for i, row in enumerate(rows):
            labels[row['source_id']] = int(row['label'])
            path = row['physical_native_path']; identifier = path['ref'] + ':' + str(path['batch'])
            artifacts = proof['artifacts'][identifier]
            if identifier != last:
                for name, binding in artifacts.items():
                    if isinstance(binding, dict) and 'sha256' in binding:
                        if bind(binding['path']) != binding: raise ValueError('Archived input provenance changed')
                meta = bound(artifacts['batch'])
                with np.load(artifacts['activity']['path'], allow_pickle=False) as archive:
                    evidence, gain, clock = archive['input_evidence'].copy(), float(archive['gain_hz']), archive['time_ms'].copy()
                with np.load(artifacts['selected_readout']['path'], allow_pickle=False) as archive:
                    selected = {name: archive[name].copy() for name in archive.files}
                data = meta, evidence, gain, clock, selected; last = identifier; verified.add(identifier)
            meta, evidence, gain, clock, selected = data
            slot = int(path['slot']); item = meta['items'][slot]
            if (path['version'] != 1 or path['seed'] != 2026110201 or path['batch'] != meta['index']
                    or slot not in meta['valid_slots'] or slot != row['slot']
                    or any(item[n] != row[n] for n in ('source_id', 'noise_level', 'label', 'repeat', 'index'))):
                raise ValueError('Actual archived item differs from native endpoint')
            if any(selected[n][slot].item() != row[n] for n in ('choice', 'tie', 'timeout')):
                raise ValueError('Choice/omission changed')
            if row['choice'] < 0:
                if not np.isnan(values[i]): raise ValueError('Artificial confidence feature for omission')
                omitted += 1; continue
            unique += 1
            crossing = float(selected['crossing_time_ms'][slot])
            np.testing.assert_allclose(crossing, 50. + 1000. * row['L_s'], atol=1e-8, rtol=0)
            np.testing.assert_allclose(selected['confidence_rate_gap_hz'][slot], row['gap_hz'], atol=1e-8, rtol=0)
            stop = min(int(round(crossing / .1)), edges[-1])
            exposure = np.maximum(0, np.minimum(edges[1:], stop) - edges[:-1])
            value = 0. if stop <= edges[0] else float(np.log1p(np.sum(evidence[slot].sum(axis=1) * exposure) * gain / exposure.sum()))
            error = abs(value - values[i]); max_error = max(max_error, error)
            if not np.isfinite(values[i]) or error > 1e-12:
                raise ValueError('Independent strictly-past bin integral differs')
            schedule = np.zeros((30000, 3), dtype=np.float64)
            schedule[ticks] = evidence[slot, bins] * gain
            declared = proof['proofs'][i]
            if (digest(schedule) != declared['actual_sensory_schedule_float64_sha256']
                    or digest(clock) != declared['actual_time_ms_float64_sha256']):
                raise ValueError('Independent full schedule/clock bytes differ')
        distributions = {label: [sum(labels[s] == label and folds[s] == f for s in labels) for f in range(5)] for label in range(3)}
        if set(labels) != set(folds) or any(sorted(v) != [5, 5, 6, 6, 6] for v in distributions.values()):
            raise ValueError('All28sources/class and grouped folds required')
        if spec['support']['human_rows_removed'] or spec['support']['images_removed']:
            raise ValueError('Human/image removal is not allowed')
        arms[arm] = dict(unique_decisions=unique, omissions=omitted, total_native_paths=len(rows),
                         independently_checked_archived_batches=len(verified), maximum_numeric_error=max_error,
                         inner_source_distributions=distributions, human_rows_removed=0)
    result = dict(schema='independent_goal34_past_strength_input_review_v1', status='verified_no_fits',
                  preparation=bind(preparation), arms=arms, source=bind(__file__),
                  new_fits=0, held_human_outcomes_read=False, new_neural_paths=0,
                  numeric_method='Independent per-bin exposure integration and searchsorted full tick schedule; no producer schedule/strength helper reused.',
                  actual_process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-tick,
                  human_fit_accepted=False, goal_complete=False)
    write_json(output, result); return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--preparation', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); r = review(a.preparation, a.output)
    print(json.dumps(dict(status=r['status'], arms=r['arms'])))
