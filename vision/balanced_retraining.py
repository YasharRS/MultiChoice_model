"""Matched STDP/R-STDP trials from TRAIN-validated, nonsilent activation settings.

Visual validation nominates checkpoints only. Promotion requires a subsequent
full-Wang comparison on human internal validation, including choice/DT/RT/C.
Historical trainers and checkpoints are left unchanged.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import random
import time

import numpy as np
import torch

from .checkpoints import load_evaluation_checkpoint, state_sha256, file_sha256
from .config import get_task, resolve_roots, EVAL_NOISE_LEVELS
from .model import VisionModel, first_crossing_events
from .research_training import (Inputs, training_sources, split_sources, balanced_subset,
    diagnostic, save_json, rank)
from .reward import RewardLearning, assign_channels
from .training import BalancedInterleavedSampler
from .training_settings import configure_training_thresholds


def training_contract(job):
    task = job['tasks'][0]
    expected = dict(conv1_t=5., conv2_t=5., conv3_t=10. if task == '3class' else 2.)
    if (len(job['tasks']) != 1 or task not in ('3class', '4class')
            or job['family'] not in ('stdp', 'rstdp')
            or job.get('preprocessing') != 'gray_background'
            or job.get('training_initial_model_settings') != expected
            or job.get('learning_rate') != .0004 or job.get('seed') != 0
            or not 300 < job['wall_seconds'] <= 3600):
        raise ValueError('Registered matched nonsilent training contract differs')
    return expected


def layer_hash(model, layer):
    return hashlib.sha256(getattr(model, f'conv{layer}').weight.detach().cpu().numpy().tobytes()).hexdigest()


def unique_cpu_state(model):
    memo, state = {}, {}
    for key, value in model.state_dict().items():
        identity = (value.data_ptr(), tuple(value.shape), tuple(value.stride()), value.dtype)
        if identity not in memo:
            memo[identity] = value.detach().cpu()
        state[key] = memo[identity]
    return state


@torch.no_grad()
def zero_control(model):
    device = model.conv3.weight.device
    initial = state_sha256(model)
    activity = model.extract_conv3(torch.zeros(30, 2, 262, 262, device=device, dtype=torch.uint8))
    if tuple(activity.events.shape) != (30, 400, 15, 15) or activity.events.any() or state_sha256(model) != initial:
        raise ValueError('Zero control altered geometry, fabricated events or changed weights')
    return dict(geometry=[30, 400, 15, 15], events=0, unchanged_weights=True)


def diagnostic_key(measure):
    noisy = [r for r in measure['records'] if r['noise'] > 0]
    recall = np.mean([r['recall'] for r in noisy], axis=0)
    return float(np.mean([r['balanced_accuracy'] for r in noisy])), float(recall.min())


def run(job, output, started=None):
    settings = training_contract(job)
    if not torch.cuda.is_available():
        raise RuntimeError('Actual CUDA required; no CPU training fallback')
    started = time.monotonic() if started is None else started
    deadline = started + job['wall_seconds'] - 300
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    seed = job['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    data, weights = resolve_roots()
    spec = get_task(job['tasks'][0])
    k = len(spec.classes)
    sources = training_sources(data, spec)
    fit, validation = split_sources(sources, k, seed=0)
    # All validation sources are used, rather than ten sources per class.
    probe = balanced_subset(fit, k, 50, 0)
    loader = Inputs('gray_background', 42)
    model = VisionModel()
    origin = load_evaluation_checkpoint(model, spec, weights, 'cuda')
    if origin['checkpoint_sha256'] != job['expected_checkpoint_sha256'][spec.task_id]:
        raise ValueError('Frozen starting checkpoint differs from submitted hash')
    configure_training_thresholds(model, settings)
    initial_zero = zero_control(model)
    frozen = {str(i): layer_hash(model, i) for i in (1, 2)}
    cursor = dict(epoch=0, next_position=0)
    policy = None
    report = dict(schema='matched_active_training_v1', status='running', job=job,
        checkpoint_origin=origin, activation_settings=settings, thresholds_frozen=True,
        frozen_layers=frozen, training_count=len(fit), validation_count=len(validation),
        source_split_sha256=rank('|'.join(sorted(r['source_id'] for r in fit)), 0),
        validation_sources=[r['source_id'] for r in validation], probe_sources=[r['source_id'] for r in probe],
        training_sources=[r['source_id'] for r in fit], epochs=[], snn_training=True,
        human_data_used=False, test_selection=False, human_fit_accepted=False,
        checkpoint_nomination='Visual TRAIN validation only; human choice,DT,RT,confidence validation still required',
        geometry=[30, 400, 15, 15], seed=seed, learning_rate=.0004,
        fixed_noise_validation_seed=42, balanced_class_presentations=True)
    report['zero_control'] = initial_zero

    def progress(**details):
        import json
        value = dict(task=spec.task_id, family=job['family'], measured_at=datetime.now(timezone.utc).isoformat(),
            elapsed_seconds=time.monotonic()-started, remaining_seconds=max(0, deadline-time.monotonic()), **details)
        save_json(output/'progress.json', value)
        print('VISION_TRAIN '+json.dumps(value, separators=(',', ':')), flush=True)

    def snapshot(name, extra, resume=False):
        state = unique_cpu_state(model)
        path = output/(name+'.net')
        tmp = path.with_suffix('.net.tmp')
        torch.save(state, tmp)
        tmp.replace(path)
        value = dict(task=spec.task_id, classes=list(spec.classes), family=job['family'],
            preprocessing=job['preprocessing'], geometry=[30, 400, 15, 15], seed=seed,
            weight_sha256=file_sha256(path), parameter_sha256=state_sha256(model),
            model_settings=settings, frozen_layers=frozen, cursor=dict(cursor), **extra)
        save_json(output/(name+'.json'), value)
        if resume:
            # A mid-epoch restart also needs policy factors, deterministic order,
            # mask epoch and RNG state. Preserve them, never call .net an exact resume.
            payload = dict(schema='matched_training_resume_v1', job=job, state_dict=state,
                model_settings=settings, cursor=dict(cursor), report=report,
                policy=None if policy is None else policy.metadata(),
                python_rng=random.getstate(), numpy_rng=np.random.get_state(),
                torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all())
            tmp = output/'resume.pt.tmp'
            torch.save(payload, tmp)
            tmp.replace(output/'resume.pt')

    best = None
    stale = 0
    try:
        from .research_training import features
        x, y = features(model, loader, probe, 0., deadline, progress)
        clean_silence = float(np.mean(x.sum(axis=1) == 0))
        if clean_silence > .5:
            raise RuntimeError('More than half of clean TRAIN probes are silent; abort learning and audit lower layers')
        means = np.stack([x[y == c].mean(axis=0) for c in range(k)])
        mapping = assign_channels(means, seed)
        policy = RewardLearning(model, mapping, family=job['family'], ap=.0004, an=-.0003)
        baseline = diagnostic(model, loader, probe, validation, deadline, progress)
        report.update(initial_diagnostic=baseline, initial_clean_silence=clean_silence,
            initial_parameter_sha256=state_sha256(model))
        best = diagnostic_key(baseline)
        snapshot('best', dict(epoch=-1, diagnostic=baseline, policy=policy.metadata(), trained=False))
        for epoch in range(job.get('max_epochs', 12)):
            if time.monotonic() >= deadline-30:
                raise TimeoutError('No complete training epoch can start before save reserve')
            sampler = BalancedInterleavedSampler([r['label'] for r in fit], seed)
            sampler.set_epoch(epoch)
            order = list(sampler)
            schedule = (0., 0., 0., .68, .74, .8) if epoch == 0 else (0., 0., .68, .74, .8, .86) if epoch == 1 else (0., *EVAL_NOISE_LEVELS)
            counts, levels = Counter(), []
            for i in order:
                label = fit[i]['label']
                levels.append(schedule[(counts[label]+epoch) % len(schedule)])
                counts[label] += 1
            before = Counter(policy.totals)
            before_winners = policy.winners.copy()
            last = 0.
            tick = time.monotonic()

            def prepared(position):
                return loader(fit[order[position]], levels[position], epoch)

            with ThreadPoolExecutor(max_workers=2) as pool:
                pending = {i: pool.submit(prepared, i) for i in range(min(3, len(order)))}
                for position in range(len(order)):
                    if time.monotonic() >= deadline-20:
                        raise TimeoutError('Training deadline; last and exact state retained')
                    spikes, label, audit = pending.pop(position).result()
                    nxt = position+3
                    if nxt < len(order):
                        pending[nxt] = pool.submit(prepared, nxt)
                    policy.step(spikes.to('cuda'), label)
                    cursor.update(epoch=epoch, next_position=position+1)
                    if time.monotonic()-last >= 10:
                        progress(phase='matched_training', epoch=epoch, done=position+1, total=len(order),
                            policy_counts=dict(policy.totals))
                        last = time.monotonic()
                    if (position+1) % 200 == 0:
                        snapshot('last', dict(policy=policy.metadata(), partial_epoch=True), resume=True)
            stats = dict(policy.totals-before)
            policy.adapt(stats)
            for i in (1, 2):
                if layer_hash(model, i) != frozen[str(i)]:
                    raise ValueError('Frozen lower-layer weights changed')
            if any(float(getattr(model, key)) != value for key, value in settings.items()):
                raise ValueError('Firing thresholds changed during matched comparison')
            measure = diagnostic(model, loader, probe, validation, deadline, progress)
            cursor.update(epoch=epoch+1, next_position=0)
            entry = dict(epoch=epoch+1, policy_counts=stats, diagnostic=measure,
                winner_counts=(policy.winners-before_winners).tolist(), wall_seconds=time.monotonic()-tick)
            report['epochs'].append(entry)
            save_json(output/'report.json', report)
            snapshot('last', dict(policy=policy.metadata(), diagnostic=measure, partial_epoch=False), resume=True)
            if epoch+1 in (1, 2, 4, 8):
                snapshot(f'epoch_{epoch+1:02d}', dict(policy=policy.metadata(), diagnostic=measure, matched_horizon=True))
            key = diagnostic_key(measure)
            if key > best:
                best, stale = key, 0
                snapshot('best', dict(epoch=epoch+1, diagnostic=measure, policy=policy.metadata(), trained=True))
            else:
                stale += 1
            if stale >= 5:
                report['early_stop'] = 'Five full validation epochs without improvement'
                break
        report['status'] = 'complete'
    except TimeoutError as exc:
        report.update(status='partial_budget', reason=str(exc))
    except Exception as exc:
        report.update(status='failed', error=type(exc).__name__+': '+str(exc))
        raise
    finally:
        if policy is not None:
            snapshot('last', dict(policy=policy.metadata(), partial_epoch=cursor['next_position'] != 0), resume=True)
            report['policy'] = policy.metadata()
        save_json(output/'consumed_sources.json', loader.hashes)
        report.update(wall_seconds=time.monotonic()-started, best_visual_validation_key=best,
            all_lower_layer_hashes_unchanged=all(layer_hash(model, i) == frozen[str(i)] for i in (1, 2)))
        save_json(output/'report.json', report)
    return report


@torch.no_grad()
def layer_audit(job, output, started=None):
    """Both tasks, pooled event information per layer; source-disjoint TRAIN only."""
    if not torch.cuda.is_available():
        raise RuntimeError('Actual CUDA required for layer audit')
    started = time.monotonic() if started is None else started
    deadline = started+job['wall_seconds']-300
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    data, weights = resolve_roots()
    results = dict(schema='train_layer_information_audit_v1', status='running', tasks={},
        human_fit_accepted=False, test_used=False, snn_training=False)
    from sklearn.linear_model import RidgeClassifier
    for task in ('3class', '4class'):
        spec = get_task(task)
        model = VisionModel()
        origin = load_evaluation_checkpoint(model, spec, weights, 'cuda')
        if origin['checkpoint_sha256'] != job['expected_checkpoint_sha256'][task]:
            raise ValueError('Audit starting checkpoint differs from submitted hash')
        settings = dict(conv1_t=5., conv2_t=5., conv3_t=10. if task == '3class' else 2.)
        configure_training_thresholds(model, settings)
        initial_zero = zero_control(model)
        initial = state_sha256(model)
        fit, valid = split_sources(training_sources(data, spec), len(spec.classes), 0)
        fit = balanced_subset(fit, len(spec.classes), 50, 0)
        valid = balanced_subset(valid, len(spec.classes), 25, 0)
        inputs = Inputs('gray_background', 42)
        records = []
        for role, rows in (('fit', fit), ('validation', valid)):
            values = {i: [] for i in (1, 2, 3)}
            metadata = []
            for level in (0., *EVAL_NOISE_LEVELS):
                for position, row in enumerate(rows):
                    if time.monotonic() >= deadline-20:
                        raise TimeoutError('Layer audit budget; partial data retained')
                    spikes, label, _ = inputs(row, level)
                    trace = model.intermediate(spikes.to('cuda'))
                    for layer in (1, 2, 3):
                        events = first_crossing_events(trace[layer][1])
                        values[layer].append(events.sum(dim=(0, 2, 3)).cpu().numpy())
                    metadata.append(dict(source_id=row['source_id'], label=label, noise_level=level))
                    if position % 20 == 0:
                        import json
                        print('VISION_TRAIN '+json.dumps(dict(phase='layer_information_audit', task=task, role=role,
                            noise=level, done=position, total=len(rows), measured_at=datetime.now(timezone.utc).isoformat(),
                            remaining_seconds=max(0, deadline-time.monotonic()))), flush=True)
                # Every completed noise level is independently recoverable.
                np.savez_compressed(output/(task+'_'+role+'.npz'), **{f'layer{i}': np.array(v) for i, v in values.items()})
                save_json(output/(task+'_'+role+'.json'), metadata)
            np.savez_compressed(output/(task+'_'+role+'.npz'), **{f'layer{i}': np.array(v) for i, v in values.items()})
            save_json(output/(task+'_'+role+'.json'), metadata)
            records.append((values, metadata))
        task_result = dict(checkpoint=origin, activation_settings=settings, zero_control=initial_zero, layers={})
        for layer in (1, 2, 3):
            x = np.array(records[0][0][layer], dtype=float)
            y = np.array([r['label'] for r in records[0][1]])
            noise = np.array([r['noise_level'] for r in records[0][1]])
            probe = RidgeClassifier(alpha=10., fit_intercept=False, solver='lsqr', tol=1e-5).fit(x[noise == 0], y[noise == 0])
            z = np.array(records[1][0][layer], dtype=float)
            truth = np.array([r['label'] for r in records[1][1]])
            znoise = np.array([r['noise_level'] for r in records[1][1]])
            decision = probe.decision_function(z)
            unique = ((decision == decision.max(axis=1, keepdims=True)).sum(axis=1) == 1) & (z.sum(axis=1) > 0)
            choices = np.where(unique, decision.argmax(axis=1), -1)
            task_result['layers'][str(layer)] = [dict(noise=level,
                recall=[float(np.mean(choices[(truth == c) & (znoise == level)] == c)) for c in range(len(spec.classes))],
                zero_activity=int(np.sum(z[znoise == level].sum(axis=1) == 0))) for level in (0., *EVAL_NOISE_LEVELS)]
        if state_sha256(model) != initial:
            raise ValueError('Layer audit changed frozen parameters')
        results['tasks'][task] = task_result
        save_json(output/'report.json', results)
    results.update(status='complete', wall_seconds=time.monotonic()-started,
        interpretation='A weak pooled linear layer probe is not proof that all information is absent; not a human-fit score')
    save_json(output/'report.json', results)
    return results
