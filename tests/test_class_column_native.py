from copy import deepcopy
from pathlib import Path

import json

import numpy as np
import pytest

from behavioral.pilot.common import fingerprint
from behavioral.research import class_column_plan as plan_module
from behavioral.research.class_column_gpu import merge_worker_results
from behavioral.research.class_column_validation import validate_rows, validate_union
from behavioral.research.case_locked_readout import row_metadata
from behavioral.research.current_noisy_r10 import make_plan as reference_plan
from bridge import class_column_capsule as capsule_module
from decision.extended import ExtendedCircuit
from decision.synaptic_precision import SynapticCircuit
from tools.class_column_sources import verify
from tools.build_class_column_jobs import BOOT as CLASS_COLUMN_BOOT, ORIGINAL_BOOT as NMDA_BOOT
from test_class_column_transfer import setup as capsule_setup


def setup_plan(tmp_path, monkeypatch, repeat=0):
    cap, _, _, cfg, base = capsule_setup(tmp_path, monkeypatch,
        point_values=plan_module.point_parameters())
    from bridge.incumbent_wang_capsule import EvidenceCapsule
    typed_base = object.__new__(EvidenceCapsule)
    typed_base.__dict__.update(base.__dict__)
    base = typed_base; cap.base = typed_base
    base.samples['test_clean'] = [dict(row, noise_level=0.) for row in base.samples['test_noisy'][::5]]
    for arrays in base.arrays.values():
        arrays['test_clean'] = arrays['test_noisy'][::5]
    reference = dict(id='reference', evidence_case='causal-kernel', mapping_sha256='visual-reference',
        gain=16., contrast=1., window_ms=1000., circuit=ExtendedCircuit().to_dict())
    full = reference_plan(base, '3class', reference, shard_index=0, shard_count=1)
    anchors = deepcopy(full['batches'][:3]); anchors[2]['phase'] = 'baseline_anchor'
    for b in anchors:
        b['setting']['circuit'] = SynapticCircuit().to_dict()
    parent = deepcopy(anchors[2]); parent['setting'].update(id='exact-t11', evidence_case='source_0',
        mapping_sha256=capsule_module.HEAD_SHA256, contrast=.25,
        circuit=capsule_module.parent_circuit())
    sources = []
    for label in range(3):
        sources.extend(sorted({r['source_id'] for r in cap.samples['test_noisy'] if r['label'] == label})[:28])
    selection = plan_module.select_pilot(cap, sources)
    spec = dict(task='3class', context='source_0', parameter_key=plan_module.key(cap), repeat=repeat,
        ownTRAIN_source_ids=sources, pilot_selection=selection, reference_candidate=reference,
        anchor_batches=anchors, parent_anchor_batch=parent,
        parent_anchor=dict(relative_path='validation_evidence/class_column/3class_t11_parent.npz',
            sha256='bound-before-dispatch', ref='owner/current-t11', version=1, batch=7),
        method='prospective_two_DoF_central_native_credit')
    return cap, spec, plan_module.make_plan(cap, '3class', spec), cfg


def rows_for(plan, ref):
    policy = dict(rule='gated_sustained_same_winner', threshold_hz=20., margin_hz=0.,
        dwell_ms=50., gate_fraction=.25)
    rows = []
    for b in plan['batches']:
        if b['phase'] != plan_module.DATA_PHASE:
            continue
        for slot, item in enumerate(b['items']):
            if item is None:
                continue
            rows.append(dict(task='3class', candidate=b['setting']['id'], setting=b['setting'],
                phase=b['phase'], batch=b['index'], slot=slot, **item,
                threshold_hz=20., readout_gate_fraction=.25, **row_metadata(policy),
                native_seed=plan_module.NATIVE_SEED,
                physical_native_path=dict(ref=ref, version=1, batch=b['index'], slot=slot,
                    seed=plan_module.NATIVE_SEED)))
    return rows, policy


def test_outcome_free_source_selection_balanced_noises_and_five_groups(tmp_path, monkeypatch):
    cap, spec, plan, _ = setup_plan(tmp_path, monkeypatch)
    selection = spec['pilot_selection']
    assert len(selection['selected_source_ids']) == 30 and len(selection['rows']) == 150
    assert all(sum(r['inner_source_block'] == b for r in selection['rows']) == 30 for b in range(5))
    assert selection == plan_module.select_pilot(cap, reversed(spec['ownTRAIN_source_ids']))
    assert not selection['human_outcomes_used']
    assert not plan['coverage']['full_presented_stimulus_coverage']
    bad = spec['ownTRAIN_source_ids'][:-1]
    with pytest.raises(ValueError):
        plan_module.select_pilot(cap, bad)


def test_three_repeat_shards_keep_five_paired_cases_and_original_slots(tmp_path, monkeypatch):
    cap, spec, first, _ = setup_plan(tmp_path, monkeypatch)
    plans = [first] + [plan_module.make_plan(cap, '3class', dict(spec, repeat=r)) for r in (1, 2)]
    streams = {}
    for p in plans:
        assert p['coverage']['native_data_paths'] == 750 and p['technical_batch_count'] == 8
        assert p['cached_image_paths'] == 0 and p['coverage']['all2250_are_new']
        for b in p['batches'][8:]:
            assert b['phase'] == plan_module.DATA_PHASE
            for slot, item in enumerate(b['items']):
                if item is not None:
                    streams.setdefault((item['index'], item['repeat']), set()).add(slot)
                    assert slot == item['expected_slot']
    assert len(streams) == 450 and all(len(v) == 1 for v in streams.values())
    for i in first['coverage']['image_indices']:
        assert len({next(iter(streams[i, r])) for r in range(3)}) == 3
        start = next(iter(streams[i, 0]))
        assert all(next(iter(streams[i, r])) == (start+r) % 20 for r in range(3))


def test_registered_point_scope_and_padding_mutations_are_rejected(tmp_path, monkeypatch):
    _, _, p, _ = setup_plan(tmp_path, monkeypatch)
    def refreshed(value):
        value['plan_sha256'] = fingerprint({k: v for k, v in value.items() if k != 'plan_sha256'})
        return value
    edits = [lambda q: q['coverage'].update(full_presented_stimulus_coverage=True),
        lambda q: q['coverage'].update(native_data_paths=540),
        lambda q: q['coverage'].update(target_native_repeats_per_image=10),
        lambda q: q['point_parameters']['center'].update(u_cow=.2),
        lambda q: q['candidates'][1]['circuit'].update(tau_nmda_ms=75.),
        lambda q: q['batches'].pop()]
    for edit in edits:
        bad = deepcopy(p); edit(bad)
        with pytest.raises(ValueError):
            plan_module.dispatch(refreshed(bad))
    # Plans are built on Windows and dispatched on Linux Kaggle workers. The
    # 5% trade step must remain byte-stable across libm implementations.
    serialized = json.loads(json.dumps(p, sort_keys=True, separators=(',', ':')))
    assert plan_module.STEP.hex() == '0x1.8fb063ef2c7efp-5'
    assert plan_module.dispatch(serialized)['native_plan_sha256'] == p['plan_sha256']
    bad = deepcopy(p)
    item = next(i for b in bad['batches'][8:] for i in b['items'] if i is not None)
    item['expected_slot'] = (item['expected_slot']+1) % 20
    with pytest.raises(ValueError, match='alignment'):
        plan_module.dispatch(refreshed(bad))


def test_native_gate_uses_the_packaged_protected_kinetics_index():
    assert CLASS_COLUMN_BOOT.replace('behavioral.research.class_column_gpu',
        'behavioral.research.nmda_charge_image_gpu').replace(
        'validation_evidence/protected_kinetics', 'validation_evidence/nmda_charge') == NMDA_BOOT
    assert "validation_evidence/protected_kinetics" in CLASS_COLUMN_BOOT


def test_row_union_needs_every_actual_stream_and_never_counts_technical_paths(tmp_path, monkeypatch):
    cap, spec, first, _ = setup_plan(tmp_path, monkeypatch)
    plans = [first] + [plan_module.make_plan(cap, '3class', dict(spec, repeat=r)) for r in (1, 2)]
    shards = []
    for r, p in enumerate(plans):
        rows, policy = rows_for(p, 'owner/repeat-'+str(r))
        proof = validate_rows(rows, p, policy)
        assert proof['native_data_paths'] == 750 and proof['registered_repeat'] == r
        shards.append(dict(rows=rows, plan=p))
    proof = validate_union(shards, policy)
    assert proof['native_data_paths'] == 2250 and proof['native_repeats_per_image_per_point'] == 3
    assert not proof['full_presented_stimulus_coverage'] and not proof['human_fit_accepted']
    with pytest.raises(ValueError):
        validate_rows(shards[0]['rows'][:-1], first, policy)
    bad = deepcopy(shards); bad[2] = deepcopy(bad[0])
    with pytest.raises(ValueError):
        validate_union(bad, policy)
    bad = deepcopy(shards[0]['rows']); bad[-1] = deepcopy(bad[0])
    with pytest.raises(ValueError):
        validate_rows(bad, first, policy)


def test_canonical_worker_union_and_frozen_numerical_child(tmp_path, monkeypatch):
    _, _, p, _ = setup_plan(tmp_path, monkeypatch)
    allocation = plan_module.dispatch(p); workers = []
    for gpu in (0, 1):
        indices = allocation['batches_by_gpu'][str(gpu)]
        workers.append(dict(gpu=gpu, status='complete', assigned_batches=indices,
            batches=[dict(index=i, candidate=p['batches'][i]['setting']['id'], phase=p['batches'][i]['phase'],
                n=sum(x is not None for x in p['batches'][i]['items'])) for i in indices]))
    assert len(merge_worker_results(p, workers, complete=True)) == len(p['batches'])
    bad = deepcopy(workers); bad[1]['batches'].append(deepcopy(bad[0]['batches'][0]))
    with pytest.raises(ValueError):
        merge_worker_results(p, bad, complete=True)
    proof = verify(Path(__file__).resolve().parents[1])
    assert proof['native_child_AST_unchanged'] and proof['CPU_CUDA_old_anchor_parallel_proofs_AST_unchanged']
    assert not proof['actual_CUDA_qualification'] and not proof['execution_ready']


def test_new_input_keeps_parent_center_exact_and_excludes_probes_from_data(tmp_path, monkeypatch):
    from behavioral.research.class_column_input import batch_input, metadata_capsule
    from bridge.synaptic_image_capsule import batch_input as parent_input
    cap, _, p, cfg = setup_plan(tmp_path, monkeypatch)
    parent, center, nonzero = p['batches'][3], p['batches'][6], p['batches'][7]
    e, gain, slots, physical, schedule, audit = batch_input(cap, parent, cfg)
    expected = parent_input(cap.base, parent, cfg)
    np.testing.assert_array_equal(e, expected[0]); np.testing.assert_array_equal(schedule, expected[4])
    assert gain == expected[1] and physical == expected[3] and audit['technical_fixed_parent_anchor']
    e0, g0, _, _, r0, a0 = batch_input(cap, center, cfg)
    np.testing.assert_array_equal(e0, e); np.testing.assert_array_equal(r0, schedule)
    assert g0 == gain and a0['technical_probe_kind'] == 'center_exact_parent'
    en, _, _, _, _, an = batch_input(cap, nonzero, cfg)
    assert not np.array_equal(en, e) and an['technical_probe_kind'] == 'nonzero_input_reconstruction'
    assert metadata_capsule(cap, parent) is cap.base and metadata_capsule(cap, center) is cap
    assert all(b['phase'] != plan_module.DATA_PHASE for b in p['batches'][:8])
