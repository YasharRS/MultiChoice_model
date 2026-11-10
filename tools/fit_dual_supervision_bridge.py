"""Inspect frozen inputs or run a registered, resumable dual-loss TRAIN screen.

Examples
  python -m tools.fit_dual_supervision_bridge inspect --manifest MANIFEST --feature-review REVIEW --output INSPECTION
  python -m tools.fit_dual_supervision_bridge fit --registration REGISTRATION --output NEW_DIRECTORY
No command submits notebooks, reads outer held targets, or fits behavioral reporters.
"""
from __future__ import annotations

import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from behavioral.pilot.common import read, sha
from behavioral.research import dual_supervision_bridge as dual
from behavioral.research.human_spike_bridge import evidence, diagnostic_probabilities, choice_summary, qualify
from behavioral.research.human_spike_likelihood import crossentropy
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import state_lock, write_json

SOURCES = ('tools/fit_dual_supervision_bridge.py', 'behavioral/research/dual_supervision_bridge.py',
           'behavioral/research/human_spike_likelihood.py', 'behavioral/research/human_spike_bridge.py',
           'bridge/cumulative_kernel.py')


def binding(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def checked(spec):
    if binding(spec['path']) != spec:
        raise ValueError('Bound input differs: ' + str(spec['path']))
    return Path(spec['path'])


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def inspect_manifest(manifest_path, feature_review, task, contexts):
    """Authenticate previously reviewed features and TRAIN partitions, without fitting."""
    prepared = read(manifest_path)
    reviewed = read(feature_review)
    if (prepared.get('schema') != 'human_spike_bridge_preparation_v1' or prepared.get('status') != 'prepared'
            or reviewed.get('status') != 'verified' or reviewed.get('prepared') != binding(manifest_path)
            or reviewed.get('contexts_verified') != 20 or task not in ('3class', '4class')):
        raise ValueError('Exact independently reviewed original feature preparation required')
    plan = read(checked(prepared['tasks'][task]['worker_plan']))
    f = plan['features']
    expected_classes = ['cow', 'dog', 'horse'] if task == '3class' else ['car', 'cow', 'cup', 'pear']
    if plan['task'] != task or f['classes'] != expected_classes:
        raise ValueError('Task or class order differs')
    for key in ('phi', 'clean_phi', 'prior', 'visual_probabilities', 'fixed_basis_manifest', 'fixed_visual_mapping', 'spike_cache_proof'):
        checked(f[key])
    checked(prepared['protocol'])
    proof = read(f['spike_cache_proof']['path'])
    if (proof.get('schema') != 'verified_frozen_SNN_cases_v1' or proof.get('status') != 'verified'
            or proof.get('task') != task or proof.get('classes') != expected_classes):
        raise ValueError('Verified frozen visual TRAIN proof differs')
    metadata = proof['splits']['train_augmented']
    samples_binding = dict(path=metadata['samples_path'], sha256=metadata['samples_sha256'])
    visual_rows = read(checked(samples_binding))
    if len(visual_rows) != metadata['n'] or [r['row_index'] for r in visual_rows] != list(range(len(visual_rows))):
        raise ValueError('Visual TRAIN sample order differs')
    clean_ids = [i for i, r in enumerate(visual_rows) if r['noise_level'] == 0.]
    clean_rows = [visual_rows[i] for i in clean_ids]
    if any(r['split'] != 'train_augmented' for r in clean_rows):
        raise ValueError('Only clean visual TRAIN labels may supervise the new term')
    labels = np.array([r['label'] for r in clean_rows], dtype=np.int64)
    dual.visual_counts(labels, len(expected_classes))
    phi = np.load(f['phi']['path'], mmap_mode='r', allow_pickle=False)
    clean = np.load(f['clean_phi']['path'], mmap_mode='r', allow_pickle=False)
    prior = np.load(f['prior']['path'], allow_pickle=False)
    if (phi.shape != (len(f['samples']), 30, 256) or clean.shape != (len(clean_rows), 30, 256)
            or prior.shape != (256, len(expected_classes))
            or any(a.dtype != np.float64 for a in (phi, clean, prior))
            or not np.isfinite(f['baseline_scale95']) or f['baseline_scale95'] <= 0
            or not np.isfinite(f['native_gain']) or f['native_gain'] <= 0):
        raise ValueError('Frozen feature geometry, precision or scale differs')
    names = [c['name'] for c in plan['contexts']]
    requested = names if contexts == ['all'] else contexts
    if not requested or len(set(requested)) != len(requested) or not set(requested) <= set(names):
        raise ValueError('Select distinct original ownTRAIN contexts or all')
    selected = [c for c in plan['contexts'] if c['name'] in requested]
    for c in selected:
        if not Path(c['targets']['path']).name.endswith('_TRAIN.npz'):
            raise ValueError('A numerical plan may only read ownTRAIN target files')
        checked(c['targets'])
    return dict(schema='dual_supervision_frozen_input_inspection_v1', status='verified_inputs_no_fit',
                prepared_manifest=binding(manifest_path), feature_TRAIN_review=binding(feature_review),
                worker_plan=prepared['tasks'][task]['worker_plan'], protocol=prepared['protocol'],
                task=task, contexts=selected, features=f, clean_visual_samples=samples_binding,
                clean_visual_indices_sha256=fingerprint(clean_ids), clean_visual_labels_sha256=fingerprint(labels.tolist()),
                clean_visual_images=len(clean_ids), source_sha256={name: sha(ROOT/name) for name in SOURCES},
                supervision='Explicit clean visual class CE plus ownTRAIN fractional human choice CE',
                rate_scale='Frozen original baseline_scale95 for every candidate; no new q95 fitting',
                held_outcomes_read=False, raw_humans_uploaded=False, new_fits=0, native_jobs=0)


def load_registration(path):
    reg = read(path)
    if (reg.get('schema') != 'dual_supervision_bridge_TRAIN_screen_v1'
            or reg.get('lambdas') != list(dual.LAMBDAS) or reg.get('alpha') != dual.ALPHA
            or reg.get('held_outcomes_used') is not False or reg.get('raw_humans_uploaded') is not False
            or reg.get('native_jobs') != 0 or reg.get('optimizer_options') != dual.SOLVER_OPTIONS
            or reg.get('acceptance_gradient_inf') != dual.GRADIENT_LIMIT
            or reg.get('tie_break') != 'more_visual_supervision'
            or not 0 < reg.get('fit_seconds', 0) <= reg.get('worker_watchdog_seconds', 0)):
        raise ValueError('A complete prospective dual-loss screen registration is required')
    inspection = read(checked(reg['input_inspection']))
    checked(reg['prior_costs'])
    current = inspect_manifest(checked(reg['prepared_manifest']), checked(inspection['feature_TRAIN_review']),
                               reg['task'], reg['contexts'])
    if current != inspection or reg.get('source_sha256') != current['source_sha256']:
        raise ValueError('Inspected data, contexts or bound implementation changed')
    return reg, inspection


def mean_scores(rows):
    return {key: float(np.mean([r[key] for r in rows])) for key in ('choice_jsd', 'accuracy_mae', 'argmax_balanced_accuracy')} | {
        'recall': np.mean([r['recall'] for r in rows], axis=0).tolist()}


def run(registration, output, *, resume=False):
    reg, inspection = load_registration(registration)
    output = Path(output).resolve()
    with state_lock(output.with_suffix('.lock')):
        expected = dict(registration=binding(registration), inspection=reg['input_inspection'])
        if output.exists():
            if not resume:
                raise FileExistsError('Preserve the existing fit; use --resume only for a verified checkpoint')
            state = read(output/'run.json')
            if any(state.get(key) != value for key, value in expected.items()):
                raise ValueError('Resume registration or input binding differs')
            for attempt in state['attempts'].values():
                checked(attempt['record'])
                if attempt.get('model'):
                    checked(attempt['model'])
            for context in state['contexts']:
                for final in context['finals'].values():
                    if final.get('evidence'):
                        checked(final['evidence'])
            if {p.stem for p in output.glob('attempts/*_intent.json')} != {key+'_intent' for key in state['attempts']}:
                raise ValueError('An interrupted numerical attempt needs independent reconciliation; it will not be rerun')
            if state['status'] == 'CPU_screen_complete':
                return state
        else:
            if resume:
                raise FileNotFoundError('No verified checkpoint exists to resume')
            if shutil.disk_usage(output.anchor).free < 552 * 2**20:
                raise OSError('Require a 40 MiB output forecast plus 512 MiB save reserve')
            output.mkdir(parents=True)
            (output/'attempts').mkdir()
            state = dict(schema='dual_supervision_TRAIN_screen_execution_v1', **expected, prior_costs=reg['prior_costs'], attempts={}, contexts=[],
                         status='running', pid=os.getpid(), held_outcomes_read=False, raw_humans_uploaded=False,
                         SNN_retrained=False, Wang_simulated=False, time_or_confidence_fitted=False,
                         ready_for_native_preparation=False, human_fit_accepted=False, goal_complete=False)
            write_json(output/'run.json', state)
        f = inspection['features']
        phi = np.load(f['phi']['path'], mmap_mode='r', allow_pickle=False)
        clean = np.load(f['clean_phi']['path'], mmap_mode='r', allow_pickle=False)
        prior = np.load(f['prior']['path'], allow_pickle=False)
        visual_rows = read(inspection['clean_visual_samples']['path'])
        labels = np.array([r['label'] for r in visual_rows if r['noise_level'] == 0.], dtype=np.int64)
        classes = len(f['classes'])
        sample_labels = np.array([s['label'] for s in f['samples']])
        noises = np.array([s['noise_level'] for s in f['samples']])
        lengths = np.asarray(f['lengths_s'])
        baseline = diagnostic_probabilities(evidence(phi, prior), lengths)
        tick = time.monotonic()
        deadline = tick + reg['worker_watchdog_seconds']

        def attempt(context, stage, fold, mixing, counts, valid=None):
            key = context + '_' + stage + str(fold) + '_l' + str(mixing).replace('.', 'p')
            if key in state['attempts']:
                old = state['attempts'][key]
                record = read(old['record']['path'])
                w = np.load(old['model']['path'], allow_pickle=False)['weights'].copy() if old.get('model') else None
                return record, w
            remaining = deadline-time.monotonic()-5
            if remaining <= 0:
                raise TimeoutError('Worker watchdog reached; preserve completed attempts')
            intent = output/'attempts'/(key+'_intent.json')
            if intent.exists():
                raise ValueError('Prior attempt intent exists; do not duplicate an uncertain fit')
            write_json(intent, dict(context=context, stage=stage, inner_fold=fold, mixing=mixing, pid=os.getpid()))
            progress = dict(status='running', task=reg['task'], context=context, stage=stage,
                            inner_fold=fold, mixing=mixing, elapsed_seconds=time.monotonic()-tick,
                            attempts_complete=len(state['attempts']), measured_at=datetime.now(timezone.utc).isoformat())
            write_json(output/'progress.json', progress)
            print('DUAL_BRIDGE '+json.dumps(progress), flush=True)
            record, w = dual.fit(phi, counts, clean, labels, prior, mixing=mixing, alpha=reg['alpha'],
                                 lengths=lengths, seconds=min(reg['fit_seconds'], remaining))
            record.update(context=context, stage=stage, inner_fold=fold)
            if record['status'] == 'converged' and valid is not None:
                record['validation_human_CE'] = crossentropy(w, phi, valid, lengths)
                record['diagnostic'] = choice_summary(valid, diagnostic_probabilities(evidence(phi, w), lengths), sample_labels, noises)
            model = None
            if w is not None:
                model_path = output/'attempts'/(key+'_model.npz')
                np.savez_compressed(model_path, weights=w)
                model = binding(model_path)
            path = output/'attempts'/(key+'_record.json')
            write_json(path, record)
            state['attempts'][key] = dict(record=binding(path), model=model)
            state['charged_process_seconds'] = sum(read(a['record']['path'])['process_seconds'] for a in state['attempts'].values())
            state['charged_attempt_wall_seconds'] = sum(read(a['record']['path'])['wall_seconds'] for a in state['attempts'].values())
            write_json(output/'run.json', state)
            return record, w

        with reserve(ROOT.parent/'work/cpu_fit_slots', timeout=30):
            try:
                done = {c['name'] for c in state['contexts']}
                for context in inspection['contexts']:
                    name = context['name']
                    if name in done:
                        continue
                    with np.load(context['targets']['path'], allow_pickle=False) as targets:
                        full, tr, va = targets['full'], targets['inner_train'], targets['inner_valid']
                    if (full.shape != (len(phi), classes) or tr.shape != (3, len(phi), classes) or va.shape != tr.shape
                            or any(not np.isfinite(a).all() or np.any(a < 0) for a in (full, tr, va))):
                        raise ValueError('Original ownTRAIN target geometry or mass differs')
                    attempts = []
                    for fold in range(3):
                        for mixing in dual.LAMBDAS:
                            record, _ = attempt(name, 'inner', fold, mixing, tr[fold], va[fold])
                            attempts.append(record)
                    selected, errors = dual.choose_mixing(attempts)
                    summary = dict(name=name, grouping=context['grouping'], fold=context['fold'], train_signature=context['train_signature'],
                                   selected_mixing=selected, inner_human_CE={str(k): v for k, v in errors.items()},
                                   status='invalid_all_controls' if selected is None else 'inner_selected', finals={})
                    if selected is not None:
                        base = mean_scores([choice_summary(va[i], baseline, sample_labels, noises) for i in range(3)])
                        new = mean_scores([r['diagnostic'] for r in attempts if r['mixing'] == selected])
                        summary.update(inner_diagnostic=new, visual_inner_diagnostic=base)
                        if 0. in errors:
                            control = mean_scores([r['diagnostic'] for r in attempts if r['mixing'] == 0.])
                            summary['lambda0_inner_diagnostic'] = control
                            summary['selected_improves_lambda0_choices'] = bool(
                                new['choice_jsd'] < control['choice_jsd']-1e-12
                                and new['accuracy_mae'] < control['accuracy_mae']-1e-12)
                        for mixing in sorted({0., selected}):
                            record, w = attempt(name, 'final', -1, mixing, full)
                            final = dict(status=record['status'], ownTRAIN_gate_qualified=False)
                            if record['status'] == 'converged':
                                e = evidence(phi, w)
                                clean_e = evidence(clean, w)
                                maximum = float(max(e.max(), clean_e.max())*40*f['native_gain']/f['baseline_scale95']*.0001)
                                path = output/(name+'_l'+str(mixing).replace('.', 'p')+'_evidence.npz')
                                if path.exists():
                                    with np.load(path, allow_pickle=False) as old:
                                        np.testing.assert_array_equal(old['evidence'], e)
                                        np.testing.assert_array_equal(old['weights'], w)
                                else:
                                    np.savez_compressed(path, evidence=e, weights=w)
                                final.update(evidence=binding(path), frozen_visual_TRAIN_q95=f['baseline_scale95'],
                                             maximum_Poisson_step_probability=maximum,
                                             ownTRAIN_gate_qualified=qualify(new, base, positive_scale=f['baseline_scale95'],
                                                 maximum_step_probability=maximum, k=classes) if mixing == selected else False)
                            summary['finals'][str(mixing)] = final
                        summary['eligible_for_independent_native_review'] = bool(selected > 0
                            and summary.get('selected_improves_lambda0_choices', False)
                            and all(v['status'] == 'converged' for v in summary['finals'].values())
                            and summary['finals'][str(selected)]['ownTRAIN_gate_qualified'])
                    state['contexts'].append(summary)
                    write_json(output/'run.json', state)
                state['status'] = 'CPU_screen_complete'
            except Exception as exc:
                state.update(status='stopped_requires_review', error=type(exc).__name__+': '+str(exc))
                raise
            finally:
                state['last_worker_wall_seconds'] = time.monotonic()-tick
                state['updated_at'] = datetime.now(timezone.utc).isoformat()
                state['ready_for_native_preparation'] = False
                write_json(output/'run.json', state)
                write_json(output/'progress.json', dict(status=state['status'], task=reg['task'], measured_at=state['updated_at']))
        return state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    inspect = commands.add_parser('inspect', help='Verify frozen metadata, arrays and TRAIN proof without fitting')
    inspect.add_argument('--manifest', type=Path, required=True)
    inspect.add_argument('--feature-review', type=Path, required=True)
    inspect.add_argument('--task', choices=('3class', '4class'), default='4class')
    inspect.add_argument('--context', action='append', dest='contexts')
    inspect.add_argument('--output', type=Path, required=True)
    fit = commands.add_parser('fit', help='Execute one prospectively registered CPU screen')
    fit.add_argument('--registration', type=Path, required=True)
    fit.add_argument('--output', type=Path, required=True)
    fit.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    if args.command == 'inspect':
        if args.output.exists():
            raise FileExistsError('Preserve the existing input inspection')
        result = inspect_manifest(args.manifest, args.feature_review, args.task, args.contexts or ['source_0'])
        write_json(args.output, result)
    else:
        result = run(args.registration, args.output, resume=args.resume)
    print(json.dumps(dict(status=result['status'], held_outcomes_read=False, new_native_jobs=0, human_fit_accepted=False)))
    return 0 if result['status'] in ('verified_inputs_no_fit', 'CPU_screen_complete') else 2


if __name__ == '__main__':
    raise SystemExit(main())
