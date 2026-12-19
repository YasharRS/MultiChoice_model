"""Offline readout fitting and fixed-reader validation for the Kaggle campaign.

This module never simulates a network. It reads hash-verified native counts and
uses the unchanged class-by-noise human targets, C1 mask, DT clock and sigmoid.
"""
from __future__ import annotations
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import csv
import json
import math
import numpy as np
from local_readout import ordered_counts, decode_grid
from readout import prepare, decode
from evaluation_helpers import metrics, control_metrics, safe
from joint_helpers import frozen_confidence, confidence_cells, joint_cost

LEVELS = (68, 74, 80, 86, 92)
CONFIG_KEYS = ('family', 'window_ms', 'threshold_hz', 'gap_hz', 'dwell_ms')
FIXED_DT = {'3class': .59814051609296, '4class': .40484409904298024}
FIXED_SIGMOID = {
    '3class': (-.48971054142171266, 1.0000024588542076),
    '4class': (-1.794380846213048, 1.000003750981468),
}


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _hash(path):
    h = sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(safe(value), ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def _load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _csv(path, rows):
    if not rows:
        return
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(safe(rows))


def _identity(dataset_dir, reference_dir, mode, options):
    return dict(dataset_manifest_sha256=_hash(Path(dataset_dir) / 'dataset_manifest.json'),
        reference={n: _hash(Path(reference_dir) / n) for n in (
            'aggregate_reference.npz', 'evaluation_parameters.json',
            'frozen_confidence_maps.json', 'readout_protocol.json')},
        analysis_sha256=_hash(__file__), mode=mode, options=safe(options))


def _cached(output, identity):
    output = Path(output)
    if not (output / 'summary.json').exists():
        return None
    old = _read(output / 'report.json')
    if old.get('identity') != identity:
        raise ValueError('Cached analysis belongs to different inputs, code or settings; use a fresh output directory.')
    arrays = output / old['arrays_file']
    if not arrays.exists() or _hash(arrays) != old['arrays_sha256']:
        raise ValueError('Cached analysis arrays are missing or changed.')
    result = _read(output / 'summary.json')
    result['report_file'] = str((output / 'report.json').resolve())
    return result


def _reference(reference_dir, task):
    reference_dir = Path(reference_dir)
    all_arrays = _load(reference_dir / 'aggregate_reference.npz')
    prefix = task + '__'
    ref = {key[len(prefix):]: value for key, value in all_arrays.items() if key.startswith(prefix)}
    spec = _read(reference_dir / 'evaluation_parameters.json')[task]
    mapping = _read(reference_dir / 'frozen_confidence_maps.json')[task]
    k = int(task[0]); n = 180 * k
    if len(ref['classes']) != k or len(ref['labels']) != n or len(ref['source_id']) != n:
        raise ValueError('Unexpected full canonical image reference.')
    if ref['confidence_C1_mask'].shape != (n,) or ref['confidence_C1_mask'].dtype != bool:
        raise ValueError('C1 must be the frozen full-image boolean mask.')
    if int(ref['confidence_C1_mask'].sum()) != (418 if k == 3 else 558):
        raise ValueError('Frozen C1 image support changed.')
    if float(spec['fixed_DT_offset_s']) != FIXED_DT[task]:
        raise ValueError('Empirical DT offset is locked.')
    if mapping.get('kind') != 'sigmoid' or tuple(float(mapping[key]) for key in ('intercept', 'slope')) != FIXED_SIGMOID[task]:
        raise ValueError('Confidence sigmoid is locked; recalibration is disabled.')
    for name in ('human_accuracy', 'human_DT_s', 'human_RT_s', 'human_confidence', 'human_confidence_SEM'):
        if np.asarray(ref[name]).size != k * 5:
            raise ValueError('Expected every class x noise target cell: ' + name)
        ref[name] = np.asarray(ref[name]).reshape(-1)
    if ref['human_accuracy_band'].shape != (2, k * 5) or ref['human_DT_band'].shape != (2, k * 5):
        raise ValueError('Expected saved class-wise human confidence bands.')
    if not set(np.unique(ref['noise'])) <= set(LEVELS):
        raise ValueError('Reference noise units must be integer percentages.')
    return ref, spec, mapping


def _bank(dataset_dir, reference_dir):
    dataset_dir = Path(dataset_dir).resolve()
    manifest = _read(dataset_dir / 'dataset_manifest.json')
    if manifest['status'] != 'complete_verified':
        raise ValueError('Native dataset is not verified complete.')
    task = manifest['task']; k = int(task[0]); pool = int(manifest['pool_size'])
    ref, spec, mapping = _reference(reference_dir, task)
    cfg = manifest['config']
    if (int(cfg['total_neurons']) != 1000 * k or pool != 120 * k
            or float(cfg['dt_ms']) != .1 or float(cfg['duration_ms']) != 3000
            or float(cfg['stim_on_ms']) != 50 or float(cfg['stim_off_ms']) != 566.7):
        raise ValueError('Full native model size/clock/gate changed.')
    if manifest['source_commit'] != '2e50fdf21b609fc3668b2eb6e2a3c6c4a34c5171':
        raise ValueError('Wrong unit-neuron source commit.')
    chunks = []; ids = []; phases = []; repeats = []; seeds = []; raw_pins = []
    seen = {int(r): [] for r in manifest['repeat_ids']}
    expected_images = sorted(map(int, manifest['image_indices']))
    if len(expected_images) != len(set(expected_images)) or not expected_images:
        raise ValueError('Repeated or empty registered image set.')
    if expected_images[0] < 0 or expected_images[-1] >= len(ref['labels']):
        raise ValueError('Image set outside canonical source.')
    batch_seeds = []
    for receipt in manifest['batches']:
        path = (dataset_dir / receipt['raw_file']).resolve()
        if not path.is_relative_to(dataset_dir) or _hash(path) != receipt['raw_sha256']:
            raise ValueError('Native raw path/hash mismatch.')
        a = _load(path)
        if a['pool_counts'].shape != (128, k, 30000) or not np.issubdtype(a['pool_counts'].dtype, np.integer):
            raise ValueError('Native population counts have the wrong shape/type.')
        if np.any(a['pool_counts'] < 0):
            raise ValueError('Negative native spike counts.')
        if int(a['seed']) != int(receipt['seed']) or int(a['seed']) != int(receipt['compiled_executable_reported_seed']):
            raise ValueError('Native executable RNG receipt mismatch.')
        if int(a['pool_size']) != pool or float(a['mu0']) != float(manifest['mu0']):
            raise ValueError('Physical pool/input gain mismatch.')
        if json.loads(a['parameters_json'].item()) != manifest['parameters']:
            raise ValueError('Saved circuit parameters mismatch.')
        if a['causal_input_adapter'].item() != 'causal_unit_neuron_psychometric_v1':
            raise ValueError('Expected frozen unit-neuron causal input.')
        edges = a['input_rate_tick_edges']
        if len(edges) != 31 or edges[0] != 667 or edges[-1] != 5667:
            raise ValueError('Thirty-bin causal input timing changed.')
        np.testing.assert_allclose(a['time_ms'], np.arange(30000) * .1, atol=1e-9, rtol=0)
        if a['input_schedule_sha256'].item() != receipt['input_sha256']:
            raise ValueError('Input schedule receipt mismatch.')
        repeat = int(a['repeat'])
        if repeat not in seen or repeat != int(receipt['repeat']):
            raise ValueError('Unregistered native repeat.')
        keep = np.isin(a['phase'], ['data', 'background', 'preferred'])
        if np.any((a['phase'] == 'data') & (a['image_indices_0'] < 0)):
            raise ValueError('Data slot without an image identity.')
        chunks.append(a['pool_counts'][keep]); ids.extend(a['image_indices_0'][keep]); phases.extend(a['phase'][keep])
        repeats.extend([repeat] * int(keep.sum())); seeds.extend([int(a['seed'])] * int(keep.sum()))
        seen[repeat].extend(a['image_indices_0'][a['phase'] == 'data'].tolist())
        batch_seeds.append(int(a['seed'])); raw_pins.append(dict(raw_file=receipt['raw_file'], sha256=receipt['raw_sha256']))
    if len(set(batch_seeds)) != len(batch_seeds):
        raise ValueError('Native repeat/batch RNG seeds must be distinct within a dataset.')
    for covered in seen.values():
        if sorted(covered) != expected_images:
            raise ValueError('Each registered image must occur once in each actual repeat.')
    ids = np.asarray(ids, int); phases = np.asarray(phases); repeats = np.asarray(repeats, int)
    for repeat in seen:
        for phase in ('background', 'preferred'):
            if int(((repeats == repeat) & (phases == phase)).sum()) != 20:
                raise ValueError('Expected20 actual background/preferred controls per repeat.')
    return dict(counts=np.concatenate(chunks), ids=ids, phases=phases, repeats=repeats,
        seeds=np.asarray(seeds, np.int64), manifest=manifest, ref=ref, spec=spec, mapping=mapping,
        pool=pool, task=task, raw_pins=raw_pins)


def _rank(row):
    number = lambda key: math.inf if row.get(key) is None else float(row[key])
    if not row['eligible']:
        return (2, number('J_joint'), number('normalized_sum'), number('worst_normalized_cell'), row['index'])
    if number('J_joint') <= 1:
        return (0, number('worst_normalized_cell'), number('J_joint'), number('normalized_sum'), row['index'])
    return (1, number('J_joint'), number('normalized_sum'), number('worst_normalized_cell'), row['index'])


def _decode(counts, pool, config):
    if config['family'] == 'legacy_absolute':
        if config['window_ms'] != 50 or config['gap_hz'] != 0 or config['dwell_ms'] != 0:
            raise ValueError('Legacy readout has a fixed50ms window and no gap/dwell.')
        threshold = int(np.floor(config['threshold_hz'] * pool * .05 + 1e-9))
        if threshold < 1:
            raise ValueError('Unsupported legacy count threshold.')
        return decode(prepare(counts), [threshold], pool)
    if config['family'] != 'causal_same_winner':
        raise ValueError('Unknown physical readout family.')
    _, decoded = decode_grid(ordered_counts(counts, config['window_ms']), pool_size=pool,
        window_ms=config['window_ms'], thresholds_hz=[config['threshold_hz']],
        gaps_hz=[config['gap_hz']], dwells_ms=[config['dwell_ms']])
    return decoded


def _fourclass_performance(choices, labels):
    """One actual repeat, all data trials. Missing decisions count as errors."""
    correct = choices == labels[None, :]
    accuracy = correct.mean(axis=1) * 100
    recalls = np.stack([correct[:, labels == c].sum(axis=1) / max(1, (labels == c).sum())
                        for c in range(4)], axis=1)
    return accuracy, recalls, (accuracy > 25) & (recalls > 0).all(axis=1)


class _Search:
    def __init__(self, bank):
        self.bank = bank; self.data = bank['phases'] == 'data'; self.ids = bank['ids'][self.data]
        ref = bank['ref']; self.labels = ref['labels'][self.ids]; self.noise = ref['noise'][self.ids]
        self.Cmask = ref['confidence_C1_mask'][self.ids]
        self.cells = [(self.labels == c) & (self.noise == level) for c in range(len(ref['classes'])) for level in LEVELS]
        if not self.Cmask.any() or any(not (keep & self.Cmask).any() for keep in self.cells):
            raise ValueError('Pilot requires frozen C1 support in every class x noise cell.')
        self.fifty = ordered_counts(bank['counts'][self.data], 50.)
        margins = bank['spec']['margins']
        self.margins = np.array([margins['accuracy_pp'], margins['DT_ms'], margins['C_points']])
        self.rows = []; self.best = None; self.payload = None

    def add(self, configs, decoded, capture=False):
        b = self.bank; ref = b['ref']; data = {k: v[:, self.data] for k, v in decoded.items()}
        score = metrics(data, self.ids, ref, b['spec'])
        C = frozen_confidence(self.fifty, data, b['pool'], b['mapping'])
        cm, cn, cmae, coverage, validC = confidence_cells(C, self.Cmask, self.cells, ref['human_confidence'])
        cost, normalized = joint_cost(score['accuracy_MAE_pp'], score['DT_MAE_ms'], cmae, self.margins)
        ce = np.abs(score['cell_accuracy_percent'] - ref['human_accuracy'][None, :] * 100)
        de = np.abs(score['cell_DT_s'] - ref['human_DT_s'][None, :]) * 1000
        cfe = np.abs(cm - ref['human_confidence'][None, :])
        worst = np.max(np.column_stack([ce / self.margins[0], de / self.margins[1], cfe / self.margins[2]]), axis=1)
        repeat_controls = []; controls_ok = np.ones(len(configs), bool)
        for repeat in b['manifest']['repeat_ids']:
            masks = {p: (b['phases'] == p) & (b['repeats'] == repeat) for p in ('background', 'preferred')}
            control = control_metrics({k: v[:, masks['background']] for k, v in decoded.items()},
                {k: v[:, masks['preferred']] for k, v in decoded.items()}, len(ref['classes']))
            within = b['repeats'][self.data] == repeat
            repeat_response = (data['choice'][:, within] >= 0).mean(axis=1)
            repeat_C1 = validC[:, within].sum(axis=1) / self.Cmask[within].sum()
            if b['task'] == '4class':
                controls_ok &= _fourclass_performance(data['choice'][:, within], self.labels[within])[2]
            # Apply the same 95% guards to every actual repeat during selection,
            # as _save already does when assessing the final chosen reader.
            controls_ok &= control['eligible'] & (repeat_response >= .95) & (repeat_C1 >= .95)
            repeat_controls.append((repeat, control))
        eligible = controls_ok & np.isfinite(cost) & (score['response_fraction'] >= .95) & (score['pre_stimulus_crossings'] == 0) & (coverage >= .95)
        def payload(i):
            return {**{k: v[i].copy() for k, v in data.items()},
                **{k: score[k][i].copy() for k in ('cell_accuracy_percent', 'cell_DT_s', 'cell_choice')},
                'confidence_fixed50': C[i].copy(), 'confidence_valid_C1': validC[i].copy(),
                'cell_confidence': cm[i].copy(), 'cell_confidence_defined_count': cn[i].copy()}
        rows = []; snapshots = []
        for i, config in enumerate(configs):
            row = safe(dict(index=len(self.rows), **config, eligible=bool(eligible[i]), J_joint=cost[i],
                normalized_choice_DT_confidence=normalized[i], normalized_sum=normalized[i].sum(), worst_normalized_cell=worst[i],
                accuracy_MAE_pp=score['accuracy_MAE_pp'][i], DT_MAE_ms=score['DT_MAE_ms'][i], confidence_MAE_points=cmae[i],
                response_fraction=score['response_fraction'][i], confidence_C1_coverage=coverage[i],
                C1_defined_paths=int(validC[i].sum()), C1_paths=int(self.Cmask.sum()),
                pre_stimulus_crossings=int(score['pre_stimulus_crossings'][i]), tie_fraction=score['tie_fraction'][i], timeout_fraction=score['timeout_fraction'][i],
                max_choice_cell_error_pp=ce[i].max(), max_DT_cell_error_ms=de[i].max(), max_confidence_cell_error_points=cfe[i].max(),
                per_repeat_controls=[dict(repeat=int(r), eligible=bool(ctrl['eligible'][i]),
                    background_decisions=int(ctrl['background_decisions'][i]), preferred_accuracy_percent=float(ctrl['preferred_accuracy_percent'][i]),
                    preferred_unique_fraction=float(ctrl['preferred_unique_fraction'][i])) for r, ctrl in repeat_controls]))
            self.rows.append(row); rows.append(row)
            if self.best is None or _rank(row) < _rank(self.best):
                self.best = row; self.payload = payload(i)
            if capture:
                snapshots.append(payload(i))
        return rows, snapshots


def _save(bank, search, selected, payload, output, identity, search_rows=None):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    b = bank; ref = b['ref']; data = b['phases'] == 'data'; ids = b['ids'][data]; repeats = b['repeats'][data]
    arrays = dict(payload, image_indices_0=ids, repeat_ids=repeats, actual_seeds=b['seeds'][data],
        labels=ref['labels'][ids], noise=ref['noise'][ids], source_id=ref['source_id'][ids],
        classes=ref['classes'], C1_mask=ref['confidence_C1_mask'][ids])
    per_repeat = []; repeat_cells = []
    for repeat in b['manifest']['repeat_ids']:
        keep = repeats == repeat
        decoded = {k: np.asarray(payload[k])[None, keep] for k in ('choice', 'neural_latency_ms', 'timeout', 'tie', 'pre_stimulus_crossing')}
        score = metrics(decoded, ids[keep], ref, b['spec'])
        labels = ref['labels'][ids[keep]]; noise = ref['noise'][ids[keep]]
        masks = [(labels == c) & (noise == level) for c in range(len(ref['classes'])) for level in LEVELS]
        cc, cn, cmae, cov, _ = confidence_cells(payload['confidence_fixed50'][None, keep], ref['confidence_C1_mask'][ids[keep]], masks, ref['human_confidence'])
        joint, norm = joint_cost(score['accuracy_MAE_pp'], score['DT_MAE_ms'], cmae, search.margins)
        guards = next(x for x in selected['per_repeat_controls'] if x['repeat'] == repeat)
        eligible = bool(guards['eligible'] and np.isfinite(joint[0]) and score['response_fraction'][0] >= .95 and cov[0] >= .95 and score['pre_stimulus_crossings'][0] == 0)
        performance = {}
        if b['task'] == '4class':
            accuracy, recalls, passed = _fourclass_performance(decoded['choice'], labels)
            eligible = eligible and bool(passed[0])
            performance = dict(accuracy_percent=accuracy[0], class_recalls=recalls[0])
        per_repeat.append(safe(dict(repeat=int(repeat), eligible=eligible, **performance, accuracy_MAE_pp=score['accuracy_MAE_pp'][0],
            DT_MAE_ms=score['DT_MAE_ms'][0], confidence_MAE_points=cmae[0], J_joint=joint[0],
            normalized_choice_DT_confidence=norm[0], response_fraction=score['response_fraction'][0], confidence_C1_coverage=cov[0])))
        repeat_cells.append(np.stack([score['cell_accuracy_percent'][0], score['cell_DT_s'][0], cc[0]]))
    repeat_cells = np.stack(repeat_cells)
    if len(repeat_cells) > 1:
        sem = np.std(repeat_cells, axis=0, ddof=1) / np.sqrt(len(repeat_cells))
    else:
        sem = np.full(repeat_cells.shape[1:], np.nan)
    arrays.update(per_repeat_cell_endpoints=repeat_cells, neural_repeat_SEM=sem)
    arrays_path = output / 'evaluation_arrays.npz'; np.savez_compressed(arrays_path, **arrays)
    cell_rows = []
    for c, name in enumerate(ref['classes']):
        for li, level in enumerate(LEVELS):
            j = c * 5 + li; mask = (arrays['labels'] == c) & (arrays['noise'] == level)
            cell_rows.append(safe(dict(class_name=str(name), noise_percent=level,
                human_correct_percent=ref['human_accuracy'][j] * 100, model_correct_percent=payload['cell_accuracy_percent'][j],
                human_DT_s=ref['human_DT_s'][j], model_DT_s=payload['cell_DT_s'][j],
                human_confidence=ref['human_confidence'][j], model_confidence=payload['cell_confidence'][j],
                native_trials=int(mask.sum()), unique_decisions=int((mask & (payload['choice'] >= 0)).sum()),
                C1_paths=int((mask & arrays['C1_mask']).sum()), confidence_defined_paths=int(payload['cell_confidence_defined_count'][j]),
                choice_absolute_error_pp=abs(payload['cell_accuracy_percent'][j] - ref['human_accuracy'][j] * 100),
                DT_absolute_error_ms=abs(payload['cell_DT_s'][j] - ref['human_DT_s'][j]) * 1000,
                confidence_absolute_error_points=abs(payload['cell_confidence'][j] - ref['human_confidence'][j]),
                model_choice_neural_repeat_SEM_pp=sem[0, j], model_DT_neural_repeat_SEM_s=sem[1, j],
                model_confidence_neural_repeat_SEM_points=sem[2, j])))
    _csv(output / 'class_noise_comparison.csv', cell_rows); _csv(output / 'per_repeat_metrics.csv', per_repeat)
    if search_rows is not None:
        _csv(output / 'readout_search.csv', [{**r, 'selection_rank': str(_rank(r))} for r in search_rows])
    report = dict(status='complete', identity=identity, task=b['task'], selected=selected,
        readout={key: selected[key] for key in CONFIG_KEYS}, images=len(b['manifest']['image_indices']),
        native_trials=len(ids), actual_repeats=len(b['manifest']['repeat_ids']), actual_repeat_ids=b['manifest']['repeat_ids'],
        native_parameters=b['manifest']['parameters'], mu0=b['manifest']['mu0'],
        arrays_file=arrays_path.name, arrays_sha256=_hash(arrays_path), raw_sources=b['raw_pins'],
        per_repeat_metrics=per_repeat, all_repeat_controls_pass=all(x['eligible'] for x in selected['per_repeat_controls']),
        neural_repeat_uncertainty_estimated=len(repeat_cells) > 1,
        uncertainty='Model neural-repeat SEM is SD of actual repeat cell means / sqrt(R), undefined for R1. Human choice/DT bands and confidence SEM stay frozen.',
        selection='Valid mean-feasible rules minimize worst normalized cell; otherwise minimize J_joint. All parameters task-global.',
        frozen_confidence_window_ms=50, fixed_DT_offset_s=b['spec']['fixed_DT_offset_s'],
        no_new_native_simulation_in_analysis=True, confidence_mapping_refitted=False, final_fit_accepted=False)
    _write(output / 'report.json', report)
    eligible = bool(selected['eligible'] and all(r['eligible'] for r in per_repeat))
    summary = dict(status='complete', task=b['task'], eligible=eligible,
        **{key: selected[key] for key in ('J_joint', 'worst_normalized_cell', 'accuracy_MAE_pp', 'DT_MAE_ms', 'confidence_MAE_points', 'response_fraction', 'confidence_C1_coverage')},
        readout=report['readout'], point_targets_met=bool(eligible and selected['J_joint'] is not None and selected['J_joint'] <= 1),
        images=report['images'], native_trials=report['native_trials'], actual_repeats=report['actual_repeats'],
        dataset_manifest_sha256=identity['dataset_manifest_sha256'], report_file=str((output / 'report.json').resolve()),
        final_fit_accepted=False)
    _write(output / 'summary.json', summary)
    return summary


def evaluate_fixed(dataset_dir, reference_dir, output_dir, readout):
    readout = {key: readout[key] for key in CONFIG_KEYS}
    identity = _identity(dataset_dir, reference_dir, 'fixed_readout', readout)
    cached = _cached(output_dir, identity)
    if cached is not None:
        return cached
    bank = _bank(dataset_dir, reference_dir); search = _Search(bank)
    rows, payloads = search.add([readout], _decode(bank['counts'], bank['pool'], readout), capture=True)
    return _save(bank, search, rows[0], payloads[0], output_dir, identity)


def fit_readout(dataset_dir, reference_dir, output_dir, settings):
    protocol = _read(Path(reference_dir) / 'readout_protocol.json')
    identity = _identity(dataset_dir, reference_dir, 'fit_readout', protocol)
    cached = _cached(output_dir, identity)
    if cached is not None:
        return cached
    bank = _bank(dataset_dir, reference_dir); search = _Search(bank); seen = set()
    def add_fixed(config):
        config = {key: config[key] for key in CONFIG_KEYS}; key = tuple(config.values())
        if key in seen:
            return
        seen.add(key); search.add([config], _decode(bank['counts'], bank['pool'], config))
    for key in ('initial_readout', 'previous_choice_DT_readout', 'current_joint_readout'):
        add_fixed(bank['spec'][key])
    grid = protocol['coarse_grid']
    for window in grid['window_ms']:
        configs, decoded = decode_grid(ordered_counts(bank['counts'], window), pool_size=bank['pool'], window_ms=window,
            thresholds_hz=grid['threshold_hz'], gaps_hz=grid['gap_hz'], dwells_ms=grid['dwell_ms'])
        search.add(configs, decoded)
        print(json.dumps(dict(event='readout_window_complete', task=bank['task'], window_ms=window,
            evaluated=len(search.rows), best=search.best)), flush=True)
    bounds = protocol.get('bounds', dict(window=[1, 200], threshold=[.1, 120], gap=[0, 20], dwell=[0, 150]))
    for refinement in protocol.get('refinements', []):
        anchor = dict(search.best)
        neighbors = lambda name, key: sorted({float(np.clip(anchor[name] + offset, *bounds[key])) for offset in refinement[key]})
        hs = neighbors('threshold_hz', 'threshold'); gs = neighbors('gap_hz', 'gap'); ds = neighbors('dwell_ms', 'dwell')
        for window in neighbors('window_ms', 'window'):
            configs, decoded = decode_grid(ordered_counts(bank['counts'], window), pool_size=bank['pool'], window_ms=window,
                thresholds_hz=hs, gaps_hz=gs, dwells_ms=ds)
            search.add(configs, decoded)
    return _save(bank, search, search.best, search.payload, output_dir, identity, search.rows)


def _plot_arrays(task, summary):
    """Read only the pinned analysis arrays belonging to this measured summary."""
    report_path = Path(summary['report_file'])
    if not report_path.is_file():
        raise ValueError('Analysis report path missing from completed campaign.')
    report = _read(report_path)
    if (report.get('task') != task or report.get('images') != summary.get('images')
            or report.get('actual_repeats') != summary.get('actual_repeats')):
        raise ValueError('Plot summary and measured analysis report disagree.')
    if (report.get('frozen_confidence_window_ms') != 50
            or report.get('fixed_DT_offset_s') != FIXED_DT[task]
            or report.get('confidence_mapping_refitted') is not False):
        raise ValueError('Plot analysis changed the frozen confidence or DT protocol.')
    path = (report_path.parent / report['arrays_file']).resolve()
    if not path.is_relative_to(report_path.parent.resolve()) or _hash(path) != report['arrays_sha256']:
        raise ValueError('Plot analysis arrays are missing, unsafe or changed.')
    return _load(path)


def _threeclass_plot_label(info, summary):
    if info.get('all540_fixed'):
        return info.get('validation_label') or 'All540: frozen pilot readout'
    return f"Pilot{int(summary.get('images', 75))}: screening only"


def _stage_progression(run_root, info):
    """Export recorded evaluations without treating lower budgets as full results."""
    rows = info.get('stage_progression', [])
    if not rows:
        return None
    expected = {'stage', 'candidate_id', 'images', 'actual_repeats', 'optimizer_loss',
                'J_joint', 'worst_normalized_cell', 'accuracy_MAE_pp', 'DT_MAE_ms',
                'confidence_MAE_points', 'eligible', 'selected_for_next_stage'}
    for row in rows:
        if not expected <= row.keys() or int(row['images']) not in (75, 180, 540) or int(row['actual_repeats']) < 1:
            raise ValueError('Incomplete or unregistered measured stage-progression row.')
    path = Path(run_root) / 'stage_progression.csv'
    _csv(path, [{key: row[key] for key in sorted(expected)} for row in rows])
    return str(path)


def render_summary(run_root, reference_dir):
    """Render measured outputs only; a pilot is explicitly identified as a pilot."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.lines import Line2D
    run_root = Path(run_root); reference_dir = Path(reference_dir)
    output = run_root / 'figures'; output.mkdir(exist_ok=True)
    for name in ('arial.ttf', 'arialbd.ttf'):
        font_manager.fontManager.addfont(str(reference_dir / 'fonts' / name))
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 8, 'axes.labelsize': 9, 'xtick.labelsize': 8,
        'ytick.labelsize': 8, 'axes.linewidth': .6, 'pdf.fonttype': 42, 'svg.fonttype': 'none', 'axes.unicode_minus': False})
    selected = []; stage_progression = None
    if (run_root / 'bo3' / 'summary.json').exists():
        info = _read(run_root / 'bo3' / 'summary.json')
        summary = info.get('all540_fixed') or info.get('pilot_summary')
        if summary:
            baseline = info.get('baseline_full_summary')
            if baseline and (summary.get('images') != 540 or baseline.get('images') != 540):
                raise ValueError('Before/after overlays require the full540-image corpus on both sides.')
            selected.append(('3class', summary, _threeclass_plot_label(info, summary), baseline))
        stage_progression = _stage_progression(run_root, info)
    if (run_root / 'r3_4class' / 'summary.json').exists():
        info = _read(run_root / 'r3_4class' / 'summary.json')
        if info.get('evaluation'):
            repeats = int(info['evaluation']['actual_repeats'])
            label = info.get('validation_label') or f'All720: fixed readout, actualR{repeats}'
            if info.get('engineering_fixture'):
                label = f'Engineering replay of existing R{repeats}; no new native run'
            baseline = info.get('baseline_full_summary')
            if baseline and (info['evaluation'].get('images') != 720 or baseline.get('images') != 720):
                raise ValueError('Four-class before/after overlays require all720 images on both sides.')
            selected.append(('4class', info['evaluation'], label, baseline))
    if not selected:
        raise ValueError('No completed measured campaign output to plot.')
    outputs = []; summaries = []; comparisons = []; pdf_path = output / 'choice_DT_confidence.pdf'
    with PdfPages(pdf_path) as book:
        for task, summary, label, baseline_summary in selected:
            a = _plot_arrays(task, summary)
            baseline = _plot_arrays(task, baseline_summary) if baseline_summary else None
            ref, _, _ = _reference(reference_dir, task); k = len(ref['classes'])
            fig, axes = plt.subplots(3, k, figsize=(173.8 / 25.4, 155 / 25.4), squeeze=False)
            fig.subplots_adjust(left=.112, right=.986, bottom=.13, top=.87, wspace=.27, hspace=.32)
            handles = [Line2D([], [], color='#263f4c', marker='o', linewidth=1, label='Human')]
            if baseline is not None:
                handles.append(Line2D([], [], color='#708ba0', marker='s', linestyle='--', linewidth=1,
                    label=f"Before Wang (R{baseline_summary['actual_repeats']})"))
            handles.append(Line2D([], [], color='#00827f', marker='^', linewidth=1,
                label=f"After Wang (R{summary['actual_repeats']})" if baseline is not None else 'Measured Wang'))
            fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.55, .99), ncol=len(handles), frameon=False, fontsize=8)
            fig.supxlabel('Noise (%)', y=.065, fontsize=9)
            fig.text(.112, .027, label, fontsize=7)
            fig.text(.112, .009, 'Human choice/DT:95% CI; confidence:SEM. Wang:actual-repeat SEM (undefined for R1).', fontsize=7)
            dt_sem = np.nan_to_num(a['neural_repeat_SEM'][1], nan=0.)
            baseline_dt = [] if baseline is None else baseline['cell_DT_s'] + np.nan_to_num(baseline['neural_repeat_SEM'][1], nan=0.)
            dt_upper = max(1., float(np.ceil((np.nanmax(np.r_[a['cell_DT_s'] + dt_sem, baseline_dt, ref['human_DT_band'].ravel()]) + .025) / .2) * .2))
            c_sem = np.nan_to_num(a['neural_repeat_SEM'][2], nan=0.)
            baseline_C_lower = [] if baseline is None else baseline['cell_confidence'] - np.nan_to_num(baseline['neural_repeat_SEM'][2], nan=0.)
            baseline_C_upper = [] if baseline is None else baseline['cell_confidence'] + np.nan_to_num(baseline['neural_repeat_SEM'][2], nan=0.)
            confidence_lower = min(0., float(np.floor(np.nanmin(np.r_[a['cell_confidence'] - c_sem,
                baseline_C_lower, ref['human_confidence'] - ref['human_confidence_SEM']]) / 25) * 25))
            confidence_upper = max(104., float(np.ceil(np.nanmax(np.r_[a['cell_confidence'] + c_sem,
                baseline_C_upper, ref['human_confidence'] + ref['human_confidence_SEM']]) / 25) * 25))
            for row, (hk, mk) in enumerate([('human_accuracy', 'cell_accuracy_percent'), ('human_DT_s', 'cell_DT_s'), ('human_confidence', 'cell_confidence')]):
                for c, name in enumerate(ref['classes']):
                    j = slice(c * 5, c * 5 + 5); ax = axes[row, c]
                    human = ref[hk][j] * (100 if row == 0 else 1); model = a[mk][j]
                    if row < 2:
                        band = ref['human_accuracy_band' if row == 0 else 'human_DT_band'][:, j]
                        ax.fill_between(LEVELS, band[0], band[1], color='#263f4c', alpha=.11, linewidth=0)
                        ax.plot(LEVELS, human, color='#263f4c', marker='o', markersize=3, linewidth=1)
                    else:
                        ax.errorbar(LEVELS, human, yerr=ref['human_confidence_SEM'][j], color='#263f4c', marker='o',
                            markersize=3, linewidth=1, elinewidth=.6, capsize=1.7, capthick=.6)
                    if baseline is not None:
                        before_yerr = baseline['neural_repeat_SEM'][row, j]
                        ax.errorbar(LEVELS, baseline[mk][j], yerr=before_yerr if np.isfinite(before_yerr).any() else None,
                            color='#708ba0', marker='s', linestyle='--', markersize=2.5,
                            linewidth=1, elinewidth=.6, capsize=1.7, capthick=.6)
                    yerr = a['neural_repeat_SEM'][row, j]
                    ax.errorbar(LEVELS, model, yerr=yerr if np.isfinite(yerr).any() else None, color='#00827f', marker='^',
                        markersize=3.1, linewidth=1, elinewidth=.6, capsize=1.7, capthick=.6)
                    ax.set_xlim(65, 95); ax.set_xticks(LEVELS); ax.tick_params(axis='x', labelbottom=row == 2)
                    if row == 0:
                        ax.set_ylim(0, 104); ax.set_yticks([0, 25, 50, 75, 100])
                    elif row == 2:
                        ax.set_ylim(confidence_lower, confidence_upper)
                        ax.set_yticks(np.arange(confidence_lower, confidence_upper + .001, 25))
                    else:
                        ax.set_ylim(0, dt_upper); ax.set_yticks(np.arange(0, dt_upper + .001, .2))
                    if row == 0:
                        ax.set_title(str(name).capitalize(), fontsize=9, pad=8)
                    if c == 0:
                        ax.set_ylabel(['Correct choices (%)', 'Aligned DT (s)', 'Confidence (0-100)'][row], labelpad=6)
                    else:
                        ax.tick_params(axis='y', labelleft=False)
                    ax.tick_params(axis='both', length=3, width=.6, pad=3)
                    ax.spines[['top', 'right']].set_visible(False); ax.spines[['bottom', 'left']].set_color('#9eb1bd')
                    ax.grid(axis='y', color='#e1e9ee', linewidth=.45); ax.set_axisbelow(True)
                    ax.text(-.03, 1.05, chr(65 + row * k + c), transform=ax.transAxes, fontsize=10.5, fontweight='bold', va='bottom')
            fig.canvas.draw(); renderer = fig.canvas.get_renderer(); bounds = fig.get_window_extent()
            for text in fig.findobj(matplotlib.text.Text):
                if text.get_visible() and text.get_text():
                    box = text.get_window_extent(renderer)
                    if box.x0 < bounds.x0 - 1 or box.x1 > bounds.x1 + 1 or box.y0 < bounds.y0 - 1 or box.y1 > bounds.y1 + 1:
                        raise ValueError('Plot text clips final physical page: ' + text.get_text())
            png = output / (task + '_choice_DT_confidence.png'); svg = output / (task + '_choice_DT_confidence.svg')
            fig.savefig(png, dpi=500); fig.savefig(svg); book.savefig(fig); plt.close(fig)
            outputs.append(dict(task=task, png=str(png), svg=str(svg), width_mm=173.8, height_mm=155))
            summaries.append(dict(task=task, stage=label, **{key: summary[key] for key in ('accuracy_MAE_pp', 'DT_MAE_ms', 'confidence_MAE_points', 'J_joint', 'eligible', 'point_targets_met', 'actual_repeats')}))
            if baseline_summary:
                for key in ('accuracy_MAE_pp', 'DT_MAE_ms', 'confidence_MAE_points'):
                    before = baseline_summary[key]; after = summary[key]
                    comparisons.append(dict(task=task, endpoint=key, before=before, after=after,
                        improvement=before-after if before is not None and after is not None else None,
                        before_actual_repeats=baseline_summary['actual_repeats'], after_actual_repeats=summary['actual_repeats'],
                        images=summary['images'], confidence_mapping_refitted=False, DT_offset_refitted=False))
    _csv(run_root / 'campaign_summary.csv', summaries)
    _csv(run_root / 'before_after_summary.csv', comparisons)
    report = dict(status='complete', figures=outputs, pdf=str(pdf_path), summary=summaries, physical_size_mm=[173.8, 155],
        font='Arial', font_embedded_PDF=True, editable_SVG=True, PNG_dpi=500, final_fit_accepted=False,
        stage_progression_csv=stage_progression, before_after=comparisons)
    _write(output / 'figure_manifest.json', report)
    return report
