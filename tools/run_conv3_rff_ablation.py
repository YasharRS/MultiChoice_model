"""TRAIN-only representation pilot, preserving the protected SNN/Wang models.

One original outer source context, three existing inner source folds. K3 keeps
the human fractional-choice loss; K4 keeps the visual-only head. This is a
conditional, fixed-hyperparameter CPU diagnostic, not a full native model fit.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy import sparse
from scipy.linalg import solve
from bridge.cumulative_kernel import CumulativeKernelEvidenceModel, PREFIXES
from bridge.frozen_case_data import load_case
from bridge.representation_ablation import design, ridge, fit_fractional, fractional_loss_gradient, nested_frequencies
from behavioral.research.human_spike_bridge import diagnostic_probabilities, choice_summary
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import write_json

BASE = ROOT.parent/'work/pooled_human_fit_20261101'
FROZEN = ROOT.parent/'work/kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z'
REG = ROOT/'research/CONV3_RFF_ABLATION_20261106_repair02.json'
DIMENSIONS = (256, 0, 128, 512)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def binding(path):
    p = Path(path).resolve(); digest = hashlib.sha256()
    with p.open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            digest.update(block)
    return dict(path=str(p), sha256=digest.hexdigest())


def checked(spec):
    if binding(spec['path']) != spec:
        raise ValueError('Registered input changed: '+spec['path'])
    return Path(spec['path'])


def visual_chunks(proof, clean_only=False):
    """Hash-check one published chunk at a time; never assemble visual TRAIN."""
    manifest = read(proof)
    if manifest['status'] != 'verified' or manifest['schema'] != 'verified_frozen_SNN_cases_v1':
        raise ValueError('Verified frozen sensory bank required')
    spec = manifest['splits']['train_augmented']
    checked(dict(path=spec['samples_path'], sha256=spec['samples_sha256']))
    expected = read(spec['samples_path']); seen = set()
    for chunk in manifest['chunks']:
        checked(dict(path=chunk['rows_path'], sha256=chunk['rows_sha256']))
        rows = read(chunk['rows_path'])
        ids = [i for i, r in enumerate(rows) if r['split'] == 'train_augmented'
               and (not clean_only or r['noise_level'] == 0)]
        if not ids: continue
        checked(dict(path=chunk['array_path'], sha256=chunk['sha256']))
        selected = [rows[i] for i in ids]
        for r in selected:
            position = r['row_index']
            if position in seen or any(r[key] != expected[position][key]
                                      for key in ('source_id','label','noise_level','split')):
                raise ValueError('Visual TRAIN chunk overlap or source/noise/label mismatch')
            seen.add(position)
        with np.load(chunk['array_path'], allow_pickle=False) as a:
            values = a['trained__regional_sum'][ids].copy()
        if values.shape != (len(ids),30,400,3,3): raise ValueError('Regional geometry differs')
        yield sparse.csr_matrix(values.reshape(-1,3600),dtype=float), selected
    required = {i for i,r in enumerate(expected) if not clean_only or r['noise_level'] == 0}
    if seen != required: raise ValueError('Incomplete visual TRAIN streaming coverage')


def visual_heads(cache, model, progress):
    """Identical mean-Ridge equations accumulated in bounded-memory chunks."""
    dimensions = (256,128,512,0); k = len(model.classes)
    width=len(model.inverse_rms)
    grams = {d:np.zeros((d or width,d or width)) for d in dimensions}
    rights = {d:np.zeros((d or width,k)) for d in dimensions}
    count = 0
    for number,(times,rows) in enumerate(visual_chunks(cache)):
        target = np.repeat(np.where(np.array([r['label'] for r in rows])[:,None] == np.arange(k),
                                   1.,-1/(k-1)),len(PREFIXES),axis=0)
        for d in dimensions:
            x = design(times,np.arange(len(rows)),model.inverse_rms,d,model.gamma,PREFIXES)
            if sparse.issparse(x): x=x.toarray()
            grams[d] += x.T @ x; rights[d] += x.T @ target
        count += len(target)
        if number % 10 == 0: progress(detail='streaming_visual_TRAIN',chunks_done=number+1,rows_done=count//6)
    result={}
    for d in dimensions:
        g=grams.pop(d)/count; right=rights.pop(d)/count
        g.flat[::len(g)+1] += .0001
        w = model.weights.copy() if d == 256 else solve(g,right,assume_a='pos')
        residual=float(np.linalg.norm(g @ w-right)/max(np.linalg.norm(right),1e-15))
        if residual > 1e-8 or not np.isfinite(w).all(): raise ValueError('Streamed visual Ridge failed replay')
        result[d]=(w,dict(status='reused_verified' if d == 256 else 'converged',relative_residual=residual,
                          visual_training_rows=count//6,streamed=True))
    return result


def scale_and_domain(cache, model, dimensions, weights, gain):
    values = []
    for times, rows in visual_chunks(cache,clean_only=True):
        x = design(times, np.arange(len(rows)), model.inverse_rms, dimensions, model.gamma)
        values.append(np.maximum(np.asarray(x @ weights), 0))
    e = np.concatenate(values)
    positive = e[e > 0]
    q95 = float(np.quantile(positive, .95)) if len(positive) else None
    return q95, bool(q95 is not None and np.isfinite(q95) and q95 > 0)


def summarize(rows):
    return {key: float(np.mean([r[key] for r in rows]))
            for key in ('choice_jsd', 'accuracy_mae', 'argmax_balanced_accuracy', 'max_response_bias')}


def add_bias(summary):
    h, m = np.asarray(summary['human_matrix']), np.asarray(summary['model_matrix'])
    summary['max_response_bias'] = float(np.max(np.abs(h.mean(axis=0)-m.mean(axis=0))))
    return summary


def worker(task, output):
    reg = read(REG); output = Path(output); output.mkdir()
    report = dict(schema='conv3_rff_ablation_CPU_v1', task=task, status='running', candidates=[],
                  held_outcomes_read=False, Wang_simulated=False, SNN_retrained=False,
                  time_or_confidence_fitted=False, protected_best_changed=False, human_fit_accepted=False)
    started = time.perf_counter(); cpu_started = time.process_time()
    def progress(**detail):
        value = dict(task=task, status='running', phase='Conv3_RFF_ablation', pid=os.getpid(),
                     elapsed_seconds=time.perf_counter()-started, **detail)
        write_json(output/'progress.json', value)
        print('RFF_ABLATION '+json.dumps(value), flush=True)
    try:
        spec = reg['tasks'][task]
        plan = read(checked(spec['plan'])); model_path = checked(plan['features']['fixed_visual_mapping'])
        model = CumulativeKernelEvidenceModel.load(model_path)
        cache = checked(plan['features']['spike_cache_proof'])
        context = next(c for c in plan['contexts'] if c['name'] == 'source_0')
        with np.load(checked(context['targets']), allow_pickle=False) as arrays:
            inner_train, inner_valid = arrays['inner_train'], arrays['inner_valid']
        if any(np.any((a.sum(axis=1) > 0) & (b.sum(axis=1) > 0)) for a, b in zip(inner_train, inner_valid)):
            raise ValueError('Source-fold target partitions overlap')
        progress(detail='loading_hash_verified_first_events')
        heads = visual_heads(cache, model, progress)
        np.savez_compressed(output/'visual_heads.npz',**{str(d):w for d,(w,_) in heads.items()})
        noisy = load_case(cache, 'trained', 'test_noisy', 'regional_sum')
        samples = [{key: r[key] for key in ('source_id', 'label', 'noise_level')} for r in noisy['rows']]
        if samples != plan['features']['samples']:
            raise ValueError('Frozen sample/label/noise order differs')
        k = len(model.classes); lengths = np.array(plan['features']['lengths_s'])
        labels = np.array([r['label'] for r in samples]); levels = np.array([r['noise_level'] for r in samples])
        old_phi = np.load(checked(plan['features']['phi']), mmap_mode='r')
        old_inner = old_records = None
        if k == 3:
            old = BASE/'human_spike_likelihood_fit_01/3class'
            old_records = read(old/'source_0_attempts.json')['trials']
            with np.load(old/'source_0_inner_checkpoint.npz', allow_pickle=False) as a:
                old_inner = a['inner_weights'].copy()
        for dimensions in DIMENSIONS:
            name = 'linear_3600' if not dimensions else f'rff_{dimensions}'
            folder = output/name; folder.mkdir()
            candidate_start = time.perf_counter()
            candidate = dict(name=name, dimensions=dimensions or 3600, RFF=bool(dimensions), status='running', inner=[])
            report['candidates'].append(candidate)
            progress(candidate=name, detail='visual_TRAIN_head')
            prior, candidate['visual_fit'] = heads[dimensions]
            x = design(noisy['matrices']['times'], np.arange(len(samples)), model.inverse_rms, dimensions, model.gamma)
            if dimensions == 256:
                np.testing.assert_array_equal(x, np.asarray(old_phi).reshape(x.shape))
            stored = dict(visual_prior=prior, inverse_rms=model.inverse_rms,
                          gamma=np.array(model.gamma), lengths_s=lengths)
            if dimensions: stored['omega'] = nested_frequencies(3600, dimensions)
            scores = []
            for number in range(3):
                progress(candidate=name, inner_fold=number, detail='human_TRAIN_head' if k == 3 else 'visual_only_control')
                if k == 3 and dimensions == 256:
                    weights = old_inner[number, 1]
                    original = next(r for r in old_records if r['inner_fold'] == number and r['alpha'] == .001)
                    if original['status'] != 'converged': raise ValueError('Fixed-alpha baseline inner fit is not valid')
                    ids = np.flatnonzero(inner_train[number].sum(axis=1) > 0)
                    rowids = (ids[:, None]*30+np.arange(30)).ravel()
                    counts = inner_train[number, ids].copy(); counts /= counts.sum()
                    loss, grad = fractional_loss_gradient(weights, x[rowids], counts, prior, .001, lengths)
                    if abs(loss-original['loss']) > 1e-10 or np.max(np.abs(grad)) > 1e-4:
                        raise ValueError('Original human TRAIN loss/gradient replay failed')
                    fit = dict(status='converged', reused=True, loss=loss, gradient_inf=float(np.max(np.abs(grad))))
                elif k == 3:
                    weights, fit = fit_fractional(x, inner_train[number], prior, .001, lengths,
                                                 seconds=reg['per_attempt_watchdog_seconds'])
                else:
                    weights, fit = prior, dict(status='converged', human_supervision=False)
                record = dict(fold=number, fit=fit)
                if weights is not None: stored[f'inner_weights_{number}'] = weights
                if fit['status'] == 'converged':
                    e = np.maximum(np.asarray(x @ weights).reshape(len(samples), 30, k), 0)
                    p = diagnostic_probabilities(e, lengths)
                    summary = add_bias(choice_summary(inner_valid[number], p, labels, levels))
                    q95, valid_scale = scale_and_domain(cache, model, dimensions, weights, plan['features']['native_gain'])
                    maximum = float(e.max()*40*plan['features']['native_gain']*.0001/q95) if valid_scale else None
                    record.update(score=summary, clean_visual_TRAIN_q95=q95,
                                  maximum_Poisson_step_probability=maximum,
                                  physical_domain_valid=bool(valid_scale and maximum <= 1))
                    scores.append(summary); stored[f'evidence_{number}'] = e
                candidate['inner'].append(record)
                np.savez_compressed(folder/'models.npz', **stored)
                write_json(output/'result.json', report)
            valid = len(scores) == 3 and all(r.get('physical_domain_valid', False) for r in candidate['inner'])
            candidate['status'] = 'valid_CPU_diagnostic' if valid else 'invalid_or_incomplete'
            if len(scores) == 3: candidate['mean_inner'] = summarize(scores)
            candidate['wall_seconds'] = time.perf_counter()-candidate_start
            candidate['models'] = binding(folder/'models.npz')
            write_json(output/'result.json', report)
            del x, stored; gc.collect()
        baseline = report['candidates'][0]
        for c in report['candidates']:
            c['eligible_for_further_validation'] = False
            if c['name'] == baseline['name'] or c['status'] != 'valid_CPU_diagnostic': continue
            a, b = c['mean_inner'], baseline['mean_inner']
            c['eligible_for_further_validation'] = bool(
                a['choice_jsd'] < b['choice_jsd']-1e-12 and a['accuracy_mae'] < b['accuracy_mae']-1e-12
                and a['max_response_bias'] <= b['max_response_bias']+1e-12
                and all(min(r['score']['recall']) > 0 and r['score']['argmax_balanced_accuracy'] > 1/k for r in c['inner']))
        report['status'] = 'CPU_pilot_complete'
        report['scope'] = 'Original source_0 ownTRAIN inner folds only; fixed hyperparameters; CPU evidence diagnostic, not native choices or DT/RT/confidence.'
    except Exception as exc:
        report.update(status='failed_or_incomplete', error=type(exc).__name__+': '+str(exc))
        import traceback; traceback.print_exc()
    report.update(wall_seconds=time.perf_counter()-started, process_seconds=time.process_time()-cpu_started)
    write_json(output/'result.json', report)
    write_json(output/'progress.json', dict(status=report['status'], task=task, elapsed_seconds=report['wall_seconds']))
    return 0 if report['status'] == 'CPU_pilot_complete' else 1


def run(output):
    output = Path(output).resolve()
    if output.exists(): raise FileExistsError('Each ablation attempt is immutable')
    if shutil.disk_usage(ROOT.anchor).free < 512*2**20+40*2**20:
        raise OSError('Need 40MiB output forecast plus 512MiB save reserve')
    if REG.exists(): raise FileExistsError('Preserve preregistration')
    output.mkdir()
    reg = dict(schema='conv3_RFF_ablation_TRAIN_pilot_v1', registered_at=datetime.now(timezone.utc).isoformat(),
        repair_of=binding(ROOT/'research/CONV3_RFF_ABLATION_20261106.json'),
        technical_repair='Stream verified visual TRAIN chunks into the identical Ridge normal equations; do not assemble full visual CSR/design. Original failure and baseline/source snapshots retained.',
        user_authorized='Change RFF dimension or remove it; investigate protected best-fit bottlenecks.',
        tasks={t:dict(plan=binding(BASE/'human_spike_bridge_inputs_01'/t/'worker_plan.json')) for t in ('3class','4class')},
        dimensions=list(DIMENSIONS), linear_dimension=3600, fixed_visual_lambda=.0001, fixed_human_alpha=.001,
        grouping='Only original source_0 ownTRAIN; all three existing inner source folds, no held outer outcomes.',
        supervision='K3: incumbent fractional-choice CE with visual prior; K4: visual-only Ridge. Same scope within each task.',
        basis='128-dimensional features use first64 original frequencies;256 exactly original;512 append128 seed7919 frequencies. Same RMS/gamma, proper 1/sqrt(m) normalization.',
        fixed='SNN/preprocessing/firstevents/regionalpool/30bins/cumulativecausality/RMS/gamma/clock; no native Wang or observer change.',
        safeguards='Strict Ridge residual<=1e-8; CE solver success, finite,no worse start,gradient_inf<=1e-4. No score from invalid fits.',
        promotion='All3 inner cells valid; lower mean CPU JSD and accuracy MAE, no worse response bias, allclass positive recall and abovechance argmax. Still needs multi-context and native validation.',
        limitation='Conditional fixed-hyperparameter pilot; negative result is not a proof that the representation cannot work. CPU probabilities never enter Wang.',
        per_attempt_watchdog_seconds=120, worker_watchdog_seconds=1800, max_single_thread_processes=2,
        held_outcomes_used=False, native_jobs=0, original_goal_resumed=False,
        source={str(p.relative_to(ROOT)):binding(p) for p in (Path(__file__).resolve(),ROOT/'bridge/representation_ablation.py')})
    write_json(REG, reg); write_json(output/'registration.json', reg)
    write_json(output/'controller.json', dict(status='running', pid=os.getpid(),
        started_at=datetime.now(timezone.utc).isoformat(), registration=binding(REG),
        tasks=['3class','4class'], raw_human_uploaded=False, native_jobs=0))
    def one(task):
        with reserve(ROOT.parent/'work/cpu_fit_slots'):
            with (output/(task+'.log')).open('w', encoding='utf-8') as log:
                cmd=[sys.executable,'-X','utf8','-u',str(Path(__file__).resolve()),'--task',task,'--output',str(output/task)]
                try: code=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=1800).returncode
                except subprocess.TimeoutExpired: code=-1
        return dict(task=task,exit_code=code,result=str(output/task/'result.json'))
    with ThreadPoolExecutor(max_workers=2) as pool: states=list(pool.map(one,('3class','4class')))
    write_json(output/'controller.json',dict(status='terminal',tasks=states,registration=binding(REG)))
    return int(any(s['exit_code'] for s in states))


if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--output',required=True); p.add_argument('--task',choices=('3class','4class'))
    args=p.parse_args()
    raise SystemExit(worker(args.task,args.output) if args.task else run(args.output))
