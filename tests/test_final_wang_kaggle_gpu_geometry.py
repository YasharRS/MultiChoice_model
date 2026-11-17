"""Protect opt-in enlarged Wang GPU execution identities and raw count storage."""

import json

import numpy as np
import pytest

from tools import final_wang_kaggle_gpu as native


def geometry(task):
    spec = dict(schema=native.GEOMETRY_SCHEMA, task=task, total_neurons=native.SIZED_NEURONS[task],
                center=native.incumbent(task).to_dict())
    return dict(spec, geometry_sha256=native.digest(spec))


@pytest.mark.parametrize('task,pool', [('3class', 360), ('4class', 480)])
def test_sized_identity_is_separate_and_counts_can_exceed_byte_range(task, pool):
    spec = geometry(task)
    params = spec['center']
    assert native.native_geometry({}, task) is None
    assert native.native_geometry({'geometry':spec}, task) == spec
    with pytest.raises(ValueError, match='registered full-size'):
        native.native_geometry({'geometry':dict(spec, geometry_sha256='f' * 64)}, task)
    assert native.trial_identity(params, None) == native.digest(params)
    assert native.trial_identity(params, spec) != native.trial_identity(params, None)
    assert native.batch_identity('data', [], params, 7, [0], None) == native.digest(
        dict(mode='data', values=[], parameters=params, seed=7, slots=[0]))
    cfg = native.native_config(task, 7, spec)
    assert cfg.pool_size == pool and cfg.batch_size == 20
    raw = dict(pool_counts=np.zeros((20, cfg.n_choices, 30000), dtype=np.uint16),
               time_ms=np.arange(30000)*cfg.dt_ms)
    raw['pool_counts'][0, 0, 1] = pool
    native.validate_sized_counts(raw, cfg)
    raw['pool_counts'][0, 0, 1] = pool + 1
    with pytest.raises(ValueError, match='fixed native clock'):
        native.validate_sized_counts(raw, cfg)


def test_sized_nominal_failure_cache_has_to_bind_both_raw_control_receipts(tmp_path):
    spec = geometry('4class')
    runner = native.NativeRunner.__new__(native.NativeRunner)
    runner.geometry = spec
    runner.tags = native.geometry_tags(spec)
    items = [[{'control':'background'}] * 20, [{'control':'preferred'}] * 20]
    gates = [{'background_crossings':2}, {'preferred':{'eligible':True}}]
    runner.job = {'native_plan':{'batches':[{'items':x} for x in items]}}
    for i, gate in enumerate(gates):
        path = tmp_path/f'control-{i}'
        attempt = path/'attempt-test'
        attempt.mkdir(parents=True)
        raw = attempt/'activity.npz'
        raw.write_bytes(b'known synthetic raw bytes')
        receipt = attempt/'runtime_arguments.json'
        receipt.write_text('{}')
        key = native.batch_identity('control', items[i], spec['center'], 7, list(range(20)), spec)
        proof = dict(native.geometry_tags(spec), key=key, gate=gate, native_start=1., native_end=2.,
                     activity='attempt-test/activity.npz', activity_sha256=native.sha(raw),
                     argument_receipt_sha256=native.sha(receipt))
        (path/'verified.json').write_text(json.dumps(proof))
    result = dict(runner.tags, seed=7, eligible=False, controls=gates, rows=[])
    runner._cached_sized_repeat(tmp_path, result, {'seed':7}, spec['center'])
    with pytest.raises(ValueError, match='another sized geometry or seed'):
        runner._cached_sized_repeat(tmp_path, dict(result, seed=9), {'seed':7}, spec['center'])
    (tmp_path/'control-1'/'attempt-test'/'runtime_arguments.json').write_text('tampered')
    with pytest.raises(ValueError, match='another sized geometry or native stream'):
        runner._cached_sized_repeat(tmp_path, result, {'seed':7}, spec['center'])



def test_sized_dual_replay_checks_retained_rasters_and_masked_sensory_activity(monkeypatch):
    ticks = 1500
    monkeypatch.setattr(native, 'SIZED_TICKS', ticks)
    cfg = native.native_config('4class', 7, geometry('4class'))
    policy = dict(rule='gated_sustained_same_winner', threshold_hz=20., margin_hz=0.,
                  dwell_ms=50., gate_fraction=0.)
    slots = list(range(0,20,2))

    def activity(*, masked=False):
        counts = np.zeros((20, 4, ticks), dtype=np.uint16)
        clock = np.arange(ticks)*cfg.dt_ms
        rates = native.causal_rates(counts, dt_ms=cfg.dt_ms, pool_size=cfg.pool_size, window_ms=50)
        selected = native.apply_policy(rates, clock, policy, window_ms=1000.)
        evidence = np.ones((20,30,4))
        if masked:
            evidence[1::2] = 0.
        raster = {f'{prefix}_{key}': np.array([value]) for prefix in ('raster','raster_i')
                  for key,value in (('indices',0),('times_ms',50.),('trial_ids',0),('pool_ids',0))}
        return dict(pool_counts=counts, time_ms=clock, gain_hz=np.array(8.), input_evidence=evidence, **selected, **raster)

    traces = [activity(), activity(), activity(masked=True), activity(masked=True)]
    passed = native.sized_replay_check(traces, cfg, policy, slots)
    assert len(passed) == 4 and all(compare['native']['passed'] for compare in passed.values())
    traces[3]['raster_indices'][0] = 1
    with pytest.raises(ValueError, match='dual-CUDA or isolated'):
        native.sized_replay_check(traces, cfg, policy, slots)
    traces[3]['raster_indices'][0] = 0
    traces[2]['input_evidence'][1] = 1.
    traces[3]['input_evidence'][1] = 1.
    with pytest.raises(ValueError, match='dual-CUDA or isolated'):
        native.sized_replay_check(traces, cfg, policy, slots)
