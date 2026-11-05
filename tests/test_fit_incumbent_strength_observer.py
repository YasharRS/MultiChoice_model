"""Synthetic runner contracts only; fake inventories are not native proofs."""
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import pytest
from tools import fit_incumbent_strength_observer as runner


def put(path, data):
    Path(path).write_text(json.dumps(data)); return runner.bind(path)


def example(tmp_path, monkeypatch):
    ref = 'synthetic-owner/synthetic-job'; slot = 2; batch = 9; seed = 2026110201
    setting = dict(gain=16., contrast=.25, window_ms=1000., mapping_sha256='synthetic-head',
                   circuit=dict(sensory_event_scale=1., ampa_decay_ms=2.))
    item = dict(source_id='synthetic-image', noise_level=.8, label=1, repeat=0, index=7)
    row = dict(item, batch=batch, slot=slot, native_seed=seed, setting=setting,
        choice=1, tie=False, timeout=False, L_s=.03, gap_hz=7.5,
        physical_native_path=dict(ref=ref, version=1, batch=batch, slot=slot, seed=seed))
    e = np.zeros((20, 30, 3)); e[slot] = np.arange(90).reshape(30, 3) / 100.
    activity = tmp_path/'activity.npz'
    np.savez(activity, input_evidence=e, gain_hz=np.array(2.), time_ms=np.arange(30000)*.1)
    selected = tmp_path/'selected_readout.npz'
    choice = np.full(20, -1); choice[slot] = 1
    timeout = np.ones(20, bool); timeout[slot] = False
    crossing = np.full(20, np.nan); crossing[slot] = 80.
    latency = np.full(20, np.nan); latency[slot] = 30.
    gap = np.full(20, np.nan); gap[slot] = 7.5
    np.savez(selected, choice=choice, tie=np.zeros(20, bool), timeout=timeout,
        crossing_time_ms=crossing, neural_latency_ms=latency, confidence_rate_gap_hz=gap)
    receipt = tmp_path/'arguments.json'; put(receipt, dict(synthetic_only=True))
    items = [None]*20; items[slot] = item
    meta = dict(index=batch, native_seed=seed, valid_slots=[slot], setting=setting,
        circuit_parameters=setting['circuit'], model_sha256=setting['mapping_sha256'], items=items,
        runtime_argument_receipt=dict(relative_path='arguments.json',sha256=runner.bind(receipt)['sha256']),
        artifacts={n:dict(bytes=p.stat().st_size,sha256=runner.bind(p)['sha256'])
                   for n,p in [('activity.npz',activity),('selected_readout.npz',selected)]})
    metadata = tmp_path/'batch.json'; put(metadata, meta)
    inventory = tmp_path/'inventory.json'; put(inventory, dict(synthetic_only=True))
    files = {f'human_outputs/batches/batch_{batch:04d}/activity.npz': activity,
             f'human_outputs/batches/batch_{batch:04d}/selected_readout.npz': selected,
             f'human_outputs/batches/batch_{batch:04d}/batch.json': metadata,
             'human_outputs/arguments.json': receipt}
    class FakeInventory:
        def __init__(self, *args): pass
        def get(self, name): return files[name]
        def json(self, name): return runner.read(files[name])
        def bound(self, name, spec):
            path = files[name]
            assert runner.bind(path)['sha256'] == spec['sha256'] and path.stat().st_size == spec['bytes']
            return path
    monkeypatch.setattr(runner, 'WindowsArtifactInventory', FakeInventory)
    calls = []
    def verify(inv, path, parameters, schedule):
        assert path == 'human_outputs/arguments.json' and len(parameters) == 20
        calls.append(schedule.copy())
    monkeypatch.setattr(runner, 'verify_receipt', verify)
    manifest = put(tmp_path/'manifest.json', dict(jobs=[dict(job='synthetic', kernel_slug=ref)]))
    terminal = put(tmp_path/'terminal.json', dict(jobs={'synthetic':dict(status='COMPLETE',version_number=1,ref=ref)}))
    bank = dict(jobs_manifest=manifest,terminal_state=terminal,
                jobs=[dict(job='synthetic',status='verified',inventory=runner.bind(inventory))])
    return row, e, bank, calls, metadata


def test_archived_provider_reuses_physical_gain_and_evidence_without_second_contrast(tmp_path, monkeypatch):
    row, e, bank, calls, _ = example(tmp_path, monkeypatch)
    provider = runner.ArchivedSchedules(bank)
    actual = provider(row)
    expected = runner.construct_schedule(e, 2., dt_ms=.1, duration_ms=3000., onset_ms=50., offset_ms=1050.)
    np.testing.assert_array_equal(calls[0], expected)
    np.testing.assert_array_equal(actual['sensory_hz'], expected[:, row['slot'], :])
    assert actual['identity'] == runner.observer.native_key(row)
    assert actual['crossing_time_ms'] == 80.
    provider(row)
    assert len(calls) == len(provider.artifacts) == 1


def test_archived_metadata_prevents_echoed_wrong_image_or_seed_or_decision(tmp_path, monkeypatch):
    row, _, bank, _, _ = example(tmp_path, monkeypatch)
    provider = runner.ArchivedSchedules(bank)
    for update in (dict(source_id='wrong-image'), dict(native_seed=1), dict(choice=-1), dict(L_s=.02)):
        bad = deepcopy(row); bad.update(update)
        with pytest.raises((ValueError, AssertionError)): provider(bad)


def test_native_scoring_phase_cannot_launch_observer_worker(tmp_path):
    path = tmp_path/'controller.json'
    put(path, dict(status='running',phase='scoring_actual_ownTRAIN_J',children={}))
    with pytest.raises(RuntimeError): runner.require_native_terminal(path)
    put(path, dict(status='Ax_native_results_ready_for_tell',phase='awaiting_host_Ax_update',
                   children={'score-candidate':dict(status='running')}))
    with pytest.raises(RuntimeError): runner.require_native_terminal(path)
    put(path, dict(status='Ax_native_results_ready_for_tell',phase='awaiting_host_Ax_update',
                   children={'score-candidate':dict(status='terminal')}))
    runner.require_native_terminal(path)


def folds(m1=.1, m2=.098):
    return [dict(fold=f,held_sources=18 if f<3 else 15,
        validation={name:dict(status='valid',fraction=value) for name,value in [('M1',m1),('M2',m2)]}) for f in range(5)]


def test_complete_weighted_inner_selection_requires_preregistered_gain_and_prefers_M1():
    assert runner.select(folds())['winner'] == 'M2'
    assert runner.select(folds(m2=.0995))['winner'] == 'M1'
    assert runner.select(folds(m2=.1))['winner'] == 'M1'
    partial = folds(); partial[2]['validation']['M2'] = dict(status='invalid_model_no_score',fraction=None)
    assert runner.select(partial)['winner'] == 'M1'
    assert runner.select(partial)['weighted_fraction']['M2'] is None
    partial[2]['validation']['M1'] = dict(status='invalid_model_no_score',fraction=None)
    assert runner.select(partial)['winner'] is None
    with pytest.raises(ValueError): runner.select(folds()[:4])


def test_worker_policy_requires_bound_sources_private_local_scope_and_equal_effort(tmp_path, monkeypatch):
    monkeypatch.setattr(runner,'ROOT',tmp_path); monkeypatch.setattr(runner,'WORK',tmp_path/'work')
    source=tmp_path/'synthetic.py';source.write_text('# synthetic only\n')
    monkeypatch.setattr(runner,'REQUIRED_SOURCES',('synthetic.py',))
    output=tmp_path/'work'/'fit';goal=put(tmp_path/'goal.json',dict(synthetic_only=True))
    reg=dict(schema=runner.FIT_SCHEMA,task='3class',context='source_0',output=str(output),
        held_human_outcomes_read=False,source_sha256={'synthetic.py':runner.bind(source)['sha256']},
        goal=goal,attempt_seconds=120.,max_nfev=2000,confidence_norm=100.,inner_folds=5,
        inner_improvement_fraction=.001,max_fit_processes=2,threads_per_process=1,require_native_controller_terminal=True)
    path=tmp_path/'reg.json';put(path,reg)
    runner.policy(path,runner.FIT_SCHEMA,output)
    bad=deepcopy(reg);bad['max_fit_processes']=3;put(path,bad)
    with pytest.raises(ValueError):runner.policy(path,runner.FIT_SCHEMA,output)
    put(path,reg);source.write_text('# changed\n')
    with pytest.raises(ValueError):runner.policy(path,runner.FIT_SCHEMA,output)
