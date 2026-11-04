"""Preparation is outcome-free, immutable and preserves exact source bytes."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pytest

from behavioral.research.goal32_gp_search import new_history
from tools import build_goal32_native_jobs as builder


def history_for(path, task='3class'):
    return new_history(dict(task=task, context='source_0', head_sha256=builder.HEADS[task],
        objective_sha256=builder.sha(path), support_sha256='e'*64,
        noise_assumption='unresolved_R1_prior', assumed_R1_observation_variance=.01))


def test_initial_six_native_reservations_are_paired_not_measured(tmp_path):
    objective = tmp_path/'registration.json';objective.write_text('{"prospective":true}')
    results = {}
    for task in ('3class','4class'):
        initial = history_for(objective, task)
        proposals, snapshots = builder.initial_reservations(initial, task, objective)
        assert initial['records'] == [] and initial['transitions'] == []
        assert [p['kind'] for p in proposals] == ['reference','paired_local_Sobol','paired_local_Sobol']
        assert len(snapshots[-1]['records']) == 3
        assert all(r['status']=='pending' and r['objective'] is None
                   and r['native_measurement_verified'] is False for r in snapshots[-1]['records'])
        assert [len(s['records']) for s in snapshots] == [1,2,3]
        assert len({p['evaluation_key'] for p in proposals}) == 3
        np.testing.assert_allclose(np.array(proposals[1]['unit_point'])+proposals[2]['unit_point'], 1.)
        results[task] = [p['unit_point'] for p in proposals]
    assert results['3class'] == results['4class']


def test_reservations_reject_changed_objective_head_or_existing_work(tmp_path):
    objective = tmp_path/'registration.json';objective.write_text('{}')
    initial=history_for(objective)
    changed=deepcopy(initial);changed['identity']['head_sha256']='a'*64
    from behavioral.research.goal32_gp_search import identity_fingerprint
    changed['identity_sha256']=identity_fingerprint(changed['identity'])
    with pytest.raises(ValueError,match='exact-head'):builder.initial_reservations(changed,'3class',objective)
    _, snapshots=builder.initial_reservations(initial,'3class',objective)
    with pytest.raises(ValueError,match='Empty'):builder.initial_reservations(snapshots[0],'3class',objective)
    unassumed=deepcopy(initial)
    del unassumed['identity']['noise_assumption'];del unassumed['identity']['assumed_R1_observation_variance']
    unassumed['identity_sha256']=identity_fingerprint(unassumed['identity'])
    with pytest.raises(ValueError,match='variance assumption'):builder.initial_reservations(unassumed,'3class',objective)
    objective.write_text('{"changed":true}')
    with pytest.raises(ValueError,match='prospective objective'):builder.initial_reservations(initial,'3class',objective)


def test_K4_anchor_uses_original_exact_raw_activity_and_preserves_batch_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(builder,'WORK',tmp_path)
    folder=tmp_path/'kaggle_parallel_vision/run/artifact_inventory';folder.mkdir(parents=True)
    raw=tmp_path/'activity.npz';raw.write_bytes(b'exact-original-raw-spikes')
    item=dict(name='human_outputs/batches/batch_0002/activity.npz',local_path=str(raw),sha256=builder.sha(raw))
    inv=folder/'job.json';inv.write_text(json.dumps(dict(backup_complete=True,files=[item])))
    parent=dict(tasks=['4class'],job='job',kernel_slug='owner/original-run')
    spec,path=builder.reference_anchor(parent,'run')
    assert path==raw and spec['batch']==2 and spec['version']==1
    assert spec['source_inventory_sha256']==builder.sha(inv)
    raw.write_bytes(b'corrupted')
    with pytest.raises(ValueError,match='anchor changed'):builder.reference_anchor(parent,'run')


def test_safe_hardlinks_preserve_both_complete_payloads_and_reject_foreign_destination(tmp_path, monkeypatch):
    work=tmp_path/'work';work.mkdir();monkeypatch.setattr(builder,'WORK',work)
    monkeypatch.setattr(builder,'ROOT',tmp_path/'repo')
    source=work/'canonical.zip';source.write_bytes(b'complete-payload'*1024)
    dest=work/'copy.zip';method=builder.link_identical(source,dest,builder.sha(source))
    assert method in ('verified_SHA_identical_hardlink','verified_copy')
    assert source.read_bytes()==dest.read_bytes() and source.exists()
    with pytest.raises(ValueError,match='fresh paths'):builder.link_identical(source,dest)
    with pytest.raises(ValueError,match='inside project'):builder.link_identical(source,tmp_path/'foreign.zip')


def test_payload_keeps_original_wheels_and_evidence_but_freezes_new_code(tmp_path, monkeypatch):
    root=tmp_path/'repo';work=tmp_path/'work';root.mkdir();work.mkdir()
    monkeypatch.setattr(builder,'ROOT',root);monkeypatch.setattr(builder,'WORK',work)
    physical=root/'decision/current.py';physical.parent.mkdir();physical.write_text('PHYSICS=1\n')
    cpu=work/'CPU';cpu.mkdir();(cpu/'index.json').write_text('{}');monkeypatch.setattr(builder,'CPU_PORTABLE',cpu)
    anchor=work/'old_activity.npz';anchor.write_bytes(b'exact-anchor')
    members={'wheelhouse/frozen.whl':b'exact-wheel', 'evidence_inputs/features.npy':b'exact-frozen-evidence',
             'decision/current.py':b'OLD_PHYSICS=1\n'}
    old=dict(files={n:hashlib.sha256(v).hexdigest() for n,v in members.items()},
        contains_human_data=False,human_outcomes_included=False,contains_vision_weights=False)
    parent=work/'old.zip'
    with zipfile.ZipFile(parent,'x') as z:
        for n,v in members.items():z.writestr(n,v)
        z.writestr('source_manifest.json',json.dumps(old))
    data=dict(parent=dict(bundle_path=str(parent),bundle_sha256=builder.sha(parent),tasks=['4class']),
        anchor=dict(relative_path='input_anchor/activity.npz',sha256=builder.sha(anchor)),anchor_path=anchor)
    portable=work/'portable';bundle=root/'dist/new.zip';bundle.parent.mkdir()
    bound=builder.make_payload(data,portable,bundle)
    with zipfile.ZipFile(bundle) as z:
        manifest=json.loads(z.read('source_manifest.json'))
        assert set(z.namelist())==set(manifest['files'])|{'source_manifest.json'}
        for n,d in manifest['files'].items():assert hashlib.sha256(z.read(n)).hexdigest()==d
        assert z.read('wheelhouse/frozen.whl')==members['wheelhouse/frozen.whl']
        assert z.read('evidence_inputs/features.npy')==members['evidence_inputs/features.npy']
        assert z.read('decision/current.py')==physical.read_bytes()
        assert not any(manifest[k] for k in ('contains_human_data','human_response_targets_included'))
    assert bound['sha256']==builder.sha(bundle)
    physical.write_text('PHYSICS=2\n')
    assert (portable/'decision/current.py').read_text()=='PHYSICS=1\n'
    assert not (portable/'wheelhouse/frozen.whl').exists()


def test_forecast_accounts_for_six_logical_sources_all_outputs_and_reserve(tmp_path):
    first=tmp_path/'k3.zip';second=tmp_path/'k4.zip';first.write_bytes(b'x'*100);second.write_bytes(b'x'*200)
    tasks={'3class':dict(parent=dict(bundle_path=str(first)),plans=[({},dict(batches=[None]*32))]*3),
           '4class':dict(parent=dict(bundle_path=str(second)),plans=[({},dict(batches=[None]*41))]*3)}
    f=builder.storage_forecast(tasks)
    assert f['six_logical_source_ZIP_bytes']==900
    assert f['full_output_forecast_bytes']==3*((32+8)+(41+8))*4*1024**2
    assert f['save_reserve_bytes']==512*1024**2
    assert f['required_bytes']==900+300+f['full_output_forecast_bytes']+f['save_reserve_bytes']
