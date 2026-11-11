"""Structural checks for the protected, stimulus-only K4 native pilot."""

from copy import deepcopy

import numpy as np
import pytest

from behavioral.pilot.common import fingerprint
from behavioral.research import constrained_brier_native_gpu as worker
from decision.extended import ExtendedCircuit
from decision.inputs import RateSchedule
from decision.synaptic_precision import mean_matched_schedule


def scenario():
    ref = dict(id='case-baseline', circuit=ExtendedCircuit().to_dict(), gain=8.,
               contrast=1., window_ms=1000., evidence_case=worker.REFERENCE_CASE,
               mapping_sha256=worker.REFERENCE_MAPPING)
    mapping = '0' * 64
    cand = dict(ref, id='k4-constrained-' + mapping[:12], evidence_case=worker.CASE, mapping_sha256=mapping)
    anchor = [{'index': slot} for slot in range(20)]
    controls = [
        [{'control': 'background'}] * 20,
        [{'control': 'preferred'}] * 20,
        anchor,
        [item if slot % 2 == 0 else None for slot, item in enumerate(anchor)],
    ]
    batches = [dict(index=i, phase=phase, setting=ref, items=items)
               for i, (phase, items) in enumerate(zip(worker.TECHNICAL, controls, strict=True))]
    groups = [[None] * 20 for _ in range(36)]
    for i in range(200):
        source, noise_index = divmod(i, 5)
        group, slot = i % 36, i // 36
        groups[group][slot] = dict(index=i, split='test_noisy', source_id=f's{source}',
                                  label=source % 4, noise_level=sorted(worker.NOISES)[noise_index],
                                  expected_slot=slot, repeat=0, role=worker.DATA)
    for i, items in enumerate(groups, start=4):
        batches.append(dict(index=i, phase=worker.DATA, setting=cand, items=items,
                            protected_ref=worker.REFERENCE_REF, protected_version=1, protected_batch=i))
    plan = dict(task=worker.TASK, stage=worker.DATA, native_execution=worker.BACKEND, neural_seed=worker.SEED,
                human_outcomes_included=False, batch_size=20, seed=1729, candidates=[cand], batches=batches,
                coverage=dict(native_data_paths=200, image_indices=list(range(200)),
                              native_repeats_per_image=1, final_R10_confirmation=False))
    plan['plan_sha256'] = fingerprint(plan)
    return plan


def refresh(plan):
    plan.pop('plan_sha256')
    plan['plan_sha256'] = fingerprint(plan)


def test_dispatch_rejects_unpaired_slots_even_with_updated_plan_hash():
    plan = scenario()
    dispatch = worker.dispatch(plan)
    assert dispatch['replay_batch_index'] == 2
    assert dispatch['masked_replay_batch_index'] == 3
    assert len(dispatch['batches_by_gpu']['0']) == len(dispatch['batches_by_gpu']['1']) == 20
    plan['batches'][4]['items'][0]['expected_slot'] = 1
    refresh(plan)
    with pytest.raises(ValueError, match='physical image, slot or repeat'):
        worker.dispatch(plan)


def test_native_control_failure_preserves_technical_batches_only():
    plan = scenario()
    dispatched = worker.dispatch(plan)['batches_by_gpu']
    rows = [dict(gpu=gpu, assigned_batches=dispatched[str(gpu)], batches=[], status='complete',
                 scientific_nominal_ineligible=True) for gpu in (0, 1)]
    for batch in plan['batches'][:4]:
        i = batch['index']
        rows[i % 2]['batches'].append(dict(index=i, phase=batch['phase'], candidate=batch['setting']['id'],
                                         n=sum(item is not None for item in batch['items'])))
    assert [b['index'] for b in worker.merge_worker_results(plan, rows, complete=True)] == list(range(4))
    rows[0]['scientific_nominal_ineligible'] = rows[1]['scientific_nominal_ineligible'] = False
    with pytest.raises(ValueError, match='complete eligible canonical plan'):
        worker.merge_worker_results(plan, rows, complete=True)


def test_zero_padding_and_fixed_native_rate_scale():
    class Capsule:
        def gain_hz(self, name, multiplier):
            assert name == worker.CASE and multiplier == 8.
            return 283.

        def evidence(self, name, item):
            signal = np.zeros((30, 4), dtype=np.float64)
            signal[2, item['label']] = 1.
            return signal

    cfg = worker.WangConfig(4, seed=worker.SEED, stim_off_ms=1050.)
    batch = scenario()['batches'][4]
    evidence, gain, slots, old, schedule = worker.batch_input(Capsule(), batch, cfg)
    assert gain == 283. and not np.any(evidence[slots][:, :2])
    assert old.to_dict() == ExtendedCircuit().to_dict()
    assert not np.any(schedule[:500]) and not np.any(schedule[10500:])
    assert not np.any(schedule[:, sorted(set(range(20)) - set(slots))])
    physical = mean_matched_schedule(RateSchedule(schedule), cfg, worker.physical_parameters())
    np.testing.assert_array_equal(physical.rates_hz, schedule)


def test_masked_anchor_ignores_omitted_counts_and_checks_retained_counts(monkeypatch):
    slots = list(range(0, 20, 2))
    old = dict(pool_counts=np.zeros((20, 4, 4), dtype=np.uint16), time_ms=np.arange(4) * .1,
               gain_hz=np.asarray(40.), input_evidence=np.ones((20, 30, 4)))
    for prefix in ('raster', 'raster_i'):
        for key in ('indices', 'times_ms', 'trial_ids', 'pool_ids'):
            old[prefix + '_' + key] = np.array([0.])
    readout = {'choice': np.zeros(20, dtype=np.int64)}
    monkeypatch.setattr(worker, 'bound', lambda root, spec: spec)
    monkeypatch.setattr(worker, 'load_archive', lambda name: {'raw': old, 'readout': readout}[name])
    monkeypatch.setattr(worker, 'causal_rates', lambda *args, **kwargs: None)
    monkeypatch.setattr(worker, 'apply_policy', lambda *args, **kwargs: readout)
    job = dict(protected_anchor=dict(raw='raw', readout='readout', retained_slots=slots))
    current = deepcopy(old)
    current['pool_counts'][1, 0, 0] = 1
    current['input_evidence'][1::2] = 0.
    assert worker.verify_anchor(current, readout, job, None, slots)['status'] == 'verified'
    current['pool_counts'][2, 0, 0] = 1
    with pytest.raises(ValueError, match='did not replay exactly'):
        worker.verify_anchor(current, readout, job, None, slots)
