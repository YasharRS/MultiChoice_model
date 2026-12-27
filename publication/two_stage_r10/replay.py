"""Verify the current R10 results or reproduce them from the two release ZIPs."""
import io
import hashlib
import zipfile
import argparse
import csv
import json
from pathlib import Path

import numpy as np

if __package__:
    from .reader import read_counts
    from .loader import HERE, R10, checked, digest, load_npz, read_json
else:
    from reader import read_counts
    from loader import HERE, R10, checked, digest, load_npz, read_json


LEVELS = [68, 74, 80, 86, 92]
ATOL = 2e-12
SOURCE = read_json(checked(R10 / 'source_sha256.json',
    '8c1eb2cf7c5528853083366ba6ba87098e1bc467436c084fd2dba7f6d9b716cc'))
CONFIG = read_json(HERE / 'settings.json')


def require(value, message):
    if not value:
        raise ValueError(message)


def source(name):
    return checked(R10 / name, SOURCE['publication/r10/' + name])


def inputs(task):
    ref = load_npz(source('reference/aggregate_reference.npz'))
    ref = {key.split('__', 1)[1]: value for key, value in ref.items()
           if key.startswith(task + '__')}
    old = read_json(source(task + '/protocol.json'))
    spec = read_json(source('reference/evaluation_parameters.json'))[task]
    fixed = read_json(HERE / 'selected.json')[task]
    mapping = dict(kind='sigmoid', intercept=fixed['intercept'], slope=fixed['slope'])
    reader = {key: value for key, value in fixed.items() if key not in mapping}
    k = len(ref['classes'])
    offset = spec['fixed_DT_offset_s']
    require(reader['gate_ms'] == (114.7 if k == 3 else 50.), 'Gate changed')
    require(reader['deadline_ms'] == (566.7 if k == 3 else 2999.9), 'Deadline changed')
    protocol = dict(
        schema=CONFIG['schema'], task=task, scope=CONFIG['scope'], selection='two_stage_current',
        reader=reader, decision_deadline_ms=reader['deadline_ms'], original_stimulus_on_ms=50.,
        dt_ms=.1, confidence_mapping=mapping, confidence_window_ms=50.,
        confidence_C1_images_per_repeat=int(ref['confidence_C1_mask'].sum()),
        fixed_DT_offset_s=offset, mu0=old['mu0'], native_decision_pool_size=k*120,
        native_parameters=old.get('parameters', old.get('native_parameters')),
        data_images=len(ref['labels']), repeats_per_image=10, native_data_trials=1800*k,
        repeat_selection=False, classes=ref['classes'].tolist(), noise_levels=LEVELS,
        margins={key: spec['margins'][key] for key in ('accuracy_pp', 'DT_ms', 'C_points')},
        historical_protocol=f'../../r10/{task}/protocol.json',
        historical_expected=f'../../r10/{task}/expected.npz',
        reference='../../r10/reference/aggregate_reference.npz',
        reference_sha256=SOURCE['publication/r10/reference/aggregate_reference.npz'],
        settings='../settings.json')
    if k == 3:
        protocol.update(DT_offset_s=offset, parameters=protocol['native_parameters'])
    else:
        protocol.update(readout=dict(reader, family='causal_same_winner'))
    return ref, protocol


def batches(root, p):
    task = p['task']
    k = len(p['classes'])
    asset = CONFIG['assets'][task]
    with zipfile.ZipFile(checked(root / asset['file'], asset['sha256'])) as archive:
        key = task + '/raw/'
        payload = archive.read(key+'dataset_manifest.json')
        require(hashlib.sha256(payload).hexdigest() == asset['manifest_sha256'], 'Batch manifest')
        m = json.loads(payload)
        require(m['repeat_ids'] == list(range(10)) and m['pool_size'] == k*120 and
                m['task'] == task and len(m['batches']) == (k+2)*10, 'Unexpected geometry')
        for j, b in enumerate(sorted(m['batches'], key=lambda row: row['name'])):
            r, batch = divmod(j, k+2)
            name = f'r{r:02}_b{batch:02}.npz'
            seed = asset['seed_base'] + r*100003 + batch*101
            require((b['repeat'], b['batch'], b['name'], b['seed']) == (r, batch, name, seed), name)
            data = archive.read(key+name)
            require(hashlib.sha256(data).hexdigest() == b['sha256'], name)
            with np.load(io.BytesIO(data), allow_pickle=False) as z:
                require(str(z['input_schedule_sha256']) == b['input_sha256'], name)
                require(int(z['repeat']) == r and int(z['seed']) == seed ==
                        int(z['compiled_executable_reported_seed']) and
                        int(z['pool_size']) == k*120 and float(z['mu0']) == p['mu0'] and
                        json.loads(z['parameters_json'].item()) == p['native_parameters'], name)
                np.testing.assert_allclose(z['time_ms'], .1*np.arange(30000), rtol=0, atol=ATOL)
                counts = z['pool_counts']
                require(counts.shape == (128, k, 30000), name)
                phase, ids = z['phase'], z['image_indices_0']
            slot = np.arange(128)
            pos = batch*128 + slot - 40
            expected_phase = np.select([pos < -20, pos < 0, pos < p['data_images']],
                                       ['background', 'preferred', 'data'], default='padding')
            np.testing.assert_array_equal(phase, expected_phase)
            np.testing.assert_array_equal(ids[phase == 'data'], pos[phase == 'data'])
            keep = phase != 'padding'
            yield counts[keep], dict(phase=phase[keep], image_indices_0=ids[keep].astype(np.int64),
                repeat=np.full(keep.sum(), r, np.int64), seed=np.full(keep.sum(), seed, np.int64),
                slot=slot[keep])


def decode(root, p):
    rows = []
    for counts, meta in batches(root, p):
        for start in range(0, len(counts), 24):
            subset = slice(start, start+24)
            outputs = read_counts(counts[subset], p['reader'], p['confidence_mapping'])
            rows.append(dict({k: v[subset] for k, v in meta.items()}, **outputs))
    return {key: np.concatenate([row[key] for row in rows]) for key in rows[0]}


def score(d, ref, p):
    k = len(p['classes'])
    x = {key: v[d['phase'] == 'data'] for key, v in d.items()}
    im, rep = x['image_indices_0'], x['repeat']
    labels, noise = ref['labels'][im], ref['noise'][im]
    c1 = ref['confidence_C1_mask'][im]
    c = x['confidence_fixed50']
    x['confidence_valid_C1'] = c1 & np.isfinite(c)
    dt = x['neural_latency_ms']/1000 + p['fixed_DT_offset_s']
    choice = x['choice']
    cell = labels * 5 + np.searchsorted(LEVELS, noise)
    np.testing.assert_array_equal(np.bincount(rep*k*5 + cell), np.full(k*50, 36))

    def by_cell(mask):
        acc, timing, confidence, den, response = [], [], [], [], []
        for j in range(k*5):
            take = mask & (cell == j)
            valid = take & x['confidence_valid_C1']
            acc.append(100 * (choice[take] == j//5).mean())
            timing.append(dt[take & (choice >= 0)].mean())
            confidence.append(c[valid].mean())
            den.append(valid.sum())
            response.append([(choice[take] == opt).mean() for opt in (*range(k), -1)])
        return dict(cell_accuracy_percent=np.array(acc), cell_DT_s=np.array(timing),
                    cell_choice=np.array(response), cell_confidence=np.array(confidence),
                    cell_confidence_defined_count=np.array(den, np.int64))

    pooled = by_cell(rep >= 0)
    repeats = [by_cell(rep == r) for r in range(10)]
    metrics = ['cell_accuracy_percent', 'cell_DT_s', 'cell_confidence']
    endpoints = np.array([[row[key] for key in metrics] for row in repeats])
    require(np.isfinite(endpoints).all(), 'Incomplete cells')
    paths = {key: x[key] for key in ('choice', 'neural_latency_ms', 'crossing_time_ms',
        'timeout', 'tie', 'pre_stimulus_crossing', 'confidence_rate_gap_hz', 'dwell_window_start_ms')}
    if k == 3:
        a = dict(pooled, **{'repeat_' + key: endpoints[:, i] for i, key in enumerate(metrics)},
                 repeat_ids=np.arange(10, dtype=np.int64), **paths, image_indices_0=im, repeat=rep,
                 seed=x['seed'], confidence_fixed50=c,
                 confidence_output_gap50_hz=x['confidence_output_gap50_hz'],
                 confidence_valid_C1=x['confidence_valid_C1'])
    else:
        a = dict(paths, confidence_fixed50=c, confidence_valid_C1=x['confidence_valid_C1'],
                 **pooled, image_indices_0=im, repeat_ids=rep, actual_seeds=x['seed'],
                 labels=labels, noise=noise, source_id=ref['source_id'][im], classes=ref['classes'],
                 C1_mask=c1, per_repeat_cell_endpoints=endpoints,
                 neural_repeat_SEM=endpoints.std(axis=0, ddof=1) / np.sqrt(10))
    human = np.array([ref['human_accuracy'].ravel()*100, ref['human_DT_s'].ravel()*1000,
                      ref['human_confidence'].ravel()])
    model = np.array([a[metrics[0]], a[metrics[1]]*1000, a[metrics[2]]])
    errors = np.abs(model - human).mean(axis=1)
    norm = errors / np.array([p['margins'][key] for key in ('accuracy_pp', 'DT_ms', 'C_points')])
    checks = guards(d, ref, x, k)
    summary = dict(repetitions=10, paths=len(im), decisions=int((choice >= 0).sum()),
                   C1_defined=int(x['confidence_valid_C1'].sum()), correct=int((choice == labels).sum()),
                   strict_pass_repeats=sum(r['strict_pass'] for r in checks),
                   mae_accuracy_pp=float(errors[0]), mae_DT_ms=float(errors[1]),
                   mae_C_points=float(errors[2]), L_AD=float(norm[:2].mean()), J_AD=float(norm[:2].max()),
                   primary_pass=bool((norm[:2] <= 1).all()), all_margins=bool((norm <= 1).all()))
    cells = []
    for j in range(k*5):
        cells.append(dict(category=p['classes'][j//5], degradation=LEVELS[j%5],
            trials=int((cell == j).sum()), decisions=int(((cell == j) & (choice >= 0)).sum()),
            C1_defined=int(pooled['cell_confidence_defined_count'][j]),
            accuracy_pp=model[0,j], DT_ms=model[1,j], C_points=model[2,j],
            human_accuracy_pp=human[0,j], human_DT_ms=human[1,j], human_C_points=human[2,j]))
    return a, summary, checks, cells


def guards(d, ref, x, k):
    rows = []
    targets = np.arange(20) % k
    for r in range(10):
        keep = x['repeat'] == r
        labels = ref['labels'][x['image_indices_0'][keep]]
        c1 = int(ref['confidence_C1_mask'].sum())
        defined = int(x['confidence_valid_C1'][keep].sum())
        choice = x['choice'][keep]
        n = len(choice)
        decided = int((choice >= 0).sum())
        pre = int(x['pre_stimulus_crossing'][keep].sum())
        bg = (d['repeat'] == r) & (d['phase'] == 'background')
        pref = (d['repeat'] == r) & (d['phase'] == 'preferred')
        false_alarm = int((d['choice'][bg] >= 0).sum())
        pc = d['choice'][pref]
        hits = int((pc >= 0).sum())
        pre_ctrl = int(d['pre_stimulus_crossing'][bg | pref].sum())
        preferred = np.bincount(targets[pc == targets], minlength=k)
        correct = np.bincount(labels[choice == labels], minlength=k)
        data_ok = (decided >= .95*n and defined >= .95*c1 and pre == 0 and
                   correct.sum()*k > n and correct.min() > 0)
        ctrl_ok = false_alarm <= 1 and hits >= 10 and preferred.sum()*k > 20 and preferred.min() > 0
        rows.append(dict(repeat=r, trials=n, decisions=decided, decision_pct=100*decided/n,
            C1_denominator=c1, C1_defined=defined, C1_pct=100*defined/c1, C1_pass=defined >= .95*c1,
            complete_cells=True, correct=int(correct.sum()), min_correct_per_category=int(correct.min()),
            pre_data=pre, background_choices=false_alarm, preferred_choices=hits,
            preferred_correct=int(preferred.sum()), min_preferred_correct_per_category=int(preferred.min()),
            pre_controls=pre_ctrl, data_pass=bool(data_ok), controls_pass=bool(ctrl_ok),
            strict_pass=bool(data_ok and ctrl_ok and not pre_ctrl)))
    return rows


def compare(actual, expected):
    require(list(actual) == list(expected), 'R10 field names/order differ')
    errors = {}
    for name, a in actual.items():
        b = expected[name]
        require(a.dtype == b.dtype and a.shape == b.shape, name + ' dtype/shape')
        if a.dtype.kind == 'f':
            np.testing.assert_allclose(a, b, atol=ATOL, rtol=0, equal_nan=True, err_msg=name)
            errors[name] = float(np.nanmax(abs(a-b)))
        else:
            np.testing.assert_array_equal(a, b, err_msg=name)
            errors[name] = 0
    return errors


def controls(d, k):
    fieldnames = ('repeat', 'seed', 'slot', 'phase', 'choice', 'tick', 'neural_latency_ms',
                  'crossing_time_ms', 'pre_stimulus_crossing', 'timeout', 'tie', 'dwell_window_start_ms',
                  'confidence_rate_gap_hz', 'signed50_hz', 'confidence_fixed50')
    rows = []
    for i in np.flatnonzero(d['phase'] != 'data'):
        row = {key: d[key][i].item() for key in fieldnames}
        row['target'] = (row['slot'] - 20) % k if row['phase'] == 'preferred' else ''
        rows.append(row)
    return rows


def csv_out(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def verify(task, assets=None):
    index = read_json(HERE / 'current.json')
    for filename, expected in index['sha256'].items():
        checked(HERE / filename, expected)
    ref, p = inputs(task)
    require(p == read_json(HERE / task / 'protocol.json'), 'Protocol differs')
    saved = load_npz(HERE / task / 'expected.npz')
    with (HERE / 'results/summary.csv').open(encoding='utf-8-sig') as f:
        row, = [r for r in csv.DictReader(f) if r['task'] == task]
    require(row['pass'] == 'True' and int(row['technical_passes']) == 10, 'Failed acceptance')
    for model, human, factor, metric in [('cell_accuracy_percent', 'human_accuracy', 100, 'A_pp'),
                                          ('cell_DT_s', 'human_DT_s', 1, 'DT_ms'),
                                          ('cell_confidence', 'human_confidence', 1, 'C_points')]:
        err = np.mean(np.abs(saved[model] - factor * ref[human].ravel()))
        if metric == 'DT_ms':
            err *= 1000
        np.testing.assert_allclose(err, float(row[metric]), rtol=0, atol=ATOL)
    if assets is not None:
        decoded = decode(assets, p)
        actual, summary, checks, _ = score(decoded, ref, p)
        require(summary['primary_pass'] and summary['strict_pass_repeats'] == 10, 'Failed replay')
        compare(actual, saved)
        for table, records in [('guards', checks), ('controls', controls(decoded, int(task[0])))]:
            with (HERE / task / (table + '.csv')).open(encoding='utf8', newline='') as f:
                for observed, expected in zip(records, csv.DictReader(f), strict=True):
                    for field, value in observed.items():
                        if isinstance(value, float):
                            np.testing.assert_allclose(value, float(expected[field]), rtol=0, atol=ATOL)
                        else:
                            require(str(value) == expected[field], field)
    print(task, len(saved['choice']), 'trials verified', '(native replay)' if assets else '(bundled)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, help='Directory with the original, unexpanded native ZIP files')
    parser.add_argument('--task', choices=('3class', '4class'))
    args = parser.parse_args()
    for task in ([args.task] if args.task else ('3class', '4class')):
        verify(task, args.assets)
