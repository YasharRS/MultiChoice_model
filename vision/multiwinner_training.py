"""Controlled k3=8 per-winner teaching with the same fixed mass-aware thresholds.

The complete TRAIN-only protocol matches the frozen original runner; physical
activation changes are explicit and separately serialized, never inferred from
learned weights on reload. Visual nomination is not human-fit acceptance.
"""
from __future__ import annotations
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import random
import time
import numpy as np
import torch
from .balanced_retraining import training_contract, layer_hash, unique_cpu_state, zero_control, diagnostic_key
from .checkpoints import load_evaluation_checkpoint, state_sha256, file_sha256
from .config import get_task, resolve_roots, EVAL_NOISE_LEVELS
from .model import VisionModel
from .research_training import Inputs, training_sources, split_sources, balanced_subset, diagnostic, save_json, rank
from .reward import RewardLearning, assign_channels
from .training import BalancedInterleavedSampler
from .training_settings import configure_training_thresholds
from .plasticity_competition import winner_summary
from .homeostatic_controls import IncomingMassVisionModel
from .multiwinner_learning import MultiWinnerLearning

PARENT_SOURCE_SHA256='3479016ce501bb66b22175eabfa57865da5c4051087bee78bea69e990cd41eb5'


def multiwinner_contract(job):
    settings=training_contract(job)
    if (job['family']!='rstdp' or job['tasks'] not in (['3class'],['4class']) or job.get('plasticity_variant')!='multiwinner_class_modulated' or job.get('kwta')!=8 or job.get('inhibition_radius')!=1 or type(job.get('use_stabilizer')) is not bool
            or job.get('threshold_sum_fraction')!=.5
            or job.get('parent_training_source_sha256')!=PARENT_SOURCE_SHA256):
        raise ValueError('Registered multiwinner teaching contract differs')
    return settings


def run(job, output, started=None):
    settings = multiwinner_contract(job)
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
    model = IncomingMassVisionModel() if job['plasticity_variant']=='multiwinner_class_modulated' else VisionModel()
    origin = load_evaluation_checkpoint(model, spec, weights, 'cuda')
    if origin['checkpoint_sha256'] != job['expected_checkpoint_sha256'][spec.task_id]:
        raise ValueError('Frozen starting checkpoint differs from submitted hash')
    configure_training_thresholds(model, settings)
    channel_thresholds = model.configure_channel_thresholds(fraction=.5) if isinstance(model, IncomingMassVisionModel) else None
    initial_zero = zero_control(model)
    frozen = {str(i): layer_hash(model, i) for i in (1, 2)}
    cursor = dict(epoch=0, next_position=0)
    policy = None
    report = dict(schema='multiwinner_class_modulated_training_v1', status='running', job=job,
        checkpoint_origin=origin, activation_settings=settings, thresholds_frozen=True,
        frozen_layers=frozen, training_count=len(fit), validation_count=len(validation),
        source_split_sha256=rank('|'.join(sorted(r['source_id'] for r in fit)), 0),
        validation_sources=[r['source_id'] for r in validation], probe_sources=[r['source_id'] for r in probe],
        training_sources=[r['source_id'] for r in fit], epochs=[], snn_training=True,
        human_data_used=False, test_selection=False, human_fit_accepted=False,
        checkpoint_nomination='Visual TRAIN validation only; human choice,DT,RT,confidence validation still required',
        geometry=[30, 400, 15, 15], seed=seed, learning_rate=.0004,
        fixed_noise_validation_seed=42, balanced_class_presentations=True,
        plasticity_variant=job['plasticity_variant'],channel_thresholds=channel_thresholds,
        model_class=type(model).__name__,parent_training_source_sha256=job['parent_training_source_sha256'])
    report['zero_control'] = initial_zero

    def progress(**details):
        import json
        value = dict(task=spec.task_id, family=job['family'], plasticity_variant=job['plasticity_variant'], measured_at=datetime.now(timezone.utc).isoformat(),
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
            model_settings=settings, channel_thresholds=channel_thresholds, model_class=type(model).__name__,
            plasticity_variant=job['plasticity_variant'], frozen_layers=frozen, cursor=dict(cursor), **extra)
        save_json(output/(name+'.json'), value)
        if resume:
            # A mid-epoch restart also needs policy factors, deterministic order,
            # mask epoch and RNG state. Preserve them, never call .net an exact resume.
            payload = dict(schema='matched_training_resume_v1', job=job, state_dict=state,
                model_settings=settings, channel_thresholds=channel_thresholds, model_class=type(model).__name__, cursor=dict(cursor), report=report,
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
        report['before_intervention_parameter_sha256'] = state_sha256(model)
        policy = MultiWinnerLearning(model,mapping,ap=.0004,an=-.0003,use_stabilizer=job['use_stabilizer'])
        report['initial_intervention'] = policy.metadata()
        report['post_intervention_zero_control'] = zero_control(model)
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
                        progress(phase='multiwinner_training', epoch=epoch, done=position+1, total=len(order),
                            policy_counts=dict(policy.totals), competition=winner_summary(policy.winners, policy.mapping))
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
            if channel_thresholds is not None and model.channel_threshold_metadata()!=channel_thresholds:
                raise ValueError('Physical channel thresholds changed during learning')
            measure = diagnostic(model, loader, probe, validation, deadline, progress)
            cursor.update(epoch=epoch+1, next_position=0)
            entry = dict(epoch=epoch+1, policy_counts=stats, diagnostic=measure,
                winner_counts=(policy.winners-before_winners).tolist(),
                competition=winner_summary(policy.winners-before_winners, policy.mapping), wall_seconds=time.monotonic()-tick)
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

