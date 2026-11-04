from copy import deepcopy
from pathlib import Path
import pytest
from tools.build_synaptic_full_TRAIN_jobs import complementary_shards
from tools.synaptic_fulltrain_api import collector_source


def fixture():
    samples=[];train=[];cached=[]
    for label in range(3):
        for source in range(36):
            name=f'K3-class{label}-source{source}'
            if source<28:train.append(name)
            for noise in (.68,.74,.80,.86,.92):
                i=len(samples);samples.append(dict(source_id=name,label=label,noise_level=noise))
                if source<10:cached.append(i)
    return samples,train,cached


def test_complement_preserves_sources_noise_balanced_classes_and_all_original_paths():
    samples,train,cached=fixture();full,parts=complementary_shards(samples,train,cached)
    assert len(full)==420 and len(cached)==150 and list(map(len,parts))==[90,90,90]
    assert set(full)==set(cached)|set().union(*map(set,parts))
    for p in parts:
        assert not set(p)&set(cached)
        assert [sum(samples[i]['label']==k for i in p) for k in range(3)]==[30]*3
        assert all(sum(samples[i]['source_id']==s for i in p)==5 for s in {samples[i]['source_id'] for i in p})
    changed=deepcopy(samples)
    for row in changed:
        if row['source_id'] not in train:row['label']=(row['label']+1)%3
    assert complementary_shards(changed,train,list(reversed(cached)))==(full,parts)


def test_cached_and_new_groups_cannot_split_noise_or_include_held_sources():
    samples,train,cached=fixture()
    with pytest.raises(ValueError,match='noise'):complementary_shards(samples,train,cached[:-1])
    with pytest.raises(ValueError,match='ownTRAIN'):complementary_shards(samples,train,cached+[179])


def test_full_collector_keeps_all_physical_checks_and_only_changes_scope_binding():
    root=Path(__file__).resolve().parents[1];old=(root/'tools/collect_synaptic_images.py').read_bytes();new=collector_source()
    assert old!=new
    restored=new.replace(b'from tools.synaptic_fulltrain_api import bind,read,sha,DESIGN',
                         b'from tools.build_recurrence_image_jobs import bind,read,sha,DESIGN')
    restored=restored.replace(b"len(manifest['jobs'])==3,'All three registered complementary K3 shards required'",
                             b"len(manifest['jobs'])==4,'All four registered sensory-precision initial measurements required'")
    restored=restored.replace(b"schema='verified_sensory_precision_complementary_K3_image_R3_v30'",
                             b"schema='verified_sensory_precision_initial_image_R3_v30'")
    assert restored==old


def test_controller_label_distinguishes_complements_from_old_six_point_pilot():
    from tools.watch_research import controller_label
    label=controller_label(dict(schema='finite_complementary_K3_full_TRAIN_controller_v30',phase='monitoring_exact_versions'))
    assert 'three' in label and 'complementary' in label and 'six' not in label and 'nominal' not in label


def test_actual_cached_and_complement_union_rejects_a_duplicate_physical_trajectory(tmp_path,monkeypatch):
    import json
    from tools import assemble_synaptic_full_TRAIN as module
    from tools.synaptic_fulltrain_api import bind
    from tools.kaggle_parallel_vision import write_json
    point={'id':'frozen-point'};entries=[]
    supports=[list(range(150)),list(range(150,240)),list(range(240,330)),list(range(330,420))]
    for part,ids in enumerate(supports):
        path=tmp_path/f'rows{part}.jsonl';rows=[]
        for i in ids:
            for r in range(3):
                slot=(i+5*r)%20
                rows.append(dict(index=i,repeat=r,slot=slot,setting=point,split='test_noisy',
                    physical_native_path=dict(ref=f'account/run{part}',version=1,batch=i*3+r,slot=slot,seed=2026110201)))
        path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        entries.append(dict(task='3class',candidate=point,sensory_event_scale=2.5,readout_eligible=True,
            endpoint_path=str(path),endpoint_sha256=bind(path)['sha256'],image_indices=ids))
    pilot=tmp_path/'pilot.json';write_json(pilot,dict(status='verified',candidates=entries[:1]))
    design=tmp_path/'design.json';write_json(design,dict(cached_candidate_bank=bind(pilot),frozen_candidate=point,
        cached_pilot_image_indices=supports[0],all_full_TRAIN_image_indices=list(range(420)),cached_reference_bank={'original':True}))
    bank=tmp_path/'new.json';value=dict(status='verified',schema='verified_sensory_precision_complementary_K3_image_R3_v30',
        native_data_paths=810,design=bind(design),candidates=entries[1:]);write_json(bank,value)
    monkeypatch.setattr(module,'DESIGN',design)
    proof=module.assemble(bank,tmp_path/'valid')
    assert proof['native_data_paths']==1260 and proof['new_actual_paths']==810 and proof['reused_cached_paths']==450
    cached_row=json.loads(Path(entries[0]['endpoint_path']).read_text().splitlines()[0])
    p=Path(entries[1]['endpoint_path']);rows=[json.loads(line) for line in p.read_text().splitlines()]
    rows[0]['physical_native_path']=cached_row['physical_native_path'];rows[0]['slot']=cached_row['slot']
    p.write_text(''.join(json.dumps(r)+'\n' for r in rows));value['candidates'][0]['endpoint_sha256']=bind(p)['sha256'];write_json(bank,value)
    with pytest.raises(ValueError,match='duplicate or mismatch'):module.assemble(bank,tmp_path/'invalid')


def test_failed_reporter_is_preserved_with_cost_and_no_valid_score(tmp_path,monkeypatch):
    import json
    from contextlib import nullcontext
    from tools import synaptic_fulltrain_behavior as module
    from tools import cpu_fit_slots
    from behavioral.research import nmda_charge_reporting
    review=tmp_path/'review.json';review.write_text('{}')
    proof=dict(policy={'original':True})
    reg=dict(reference_report={'path':'unchanged-cache','sha256':'old'},prior_costs=[],worker_watchdog_seconds=1200,
        attempt_watchdogs_seconds={'histogram':10,'confidence':120})
    monkeypatch.setattr(module,'prepared',lambda path:(proof,reg,{},[],{'candidate':[]}))
    monkeypatch.setattr(cpu_fit_slots,'reserve',lambda *args,**kw:nullcontext())
    def fail(*args,**kw):raise ValueError('demonstrated numerical failure')
    monkeypatch.setattr(nmda_charge_reporting,'calibrate',fail)
    with pytest.raises(ValueError,match='demonstrated numerical failure'):module.fit(review,tmp_path/'failed-fit')
    ledger=json.loads((tmp_path/'failed-fit/outer_ledger.json').read_text())
    assert ledger['candidate_status']=='failed_before_result' and ledger['candidate_result'] is None
    assert ledger['actual_process_seconds']>=0 and ledger['human_fit_accepted'] is False and ledger['no_reference_refit']


def test_full_confirmation_failure_label_is_not_a_human_fit_or_unrelated_stage(tmp_path):
    from tools.sensory_fulltrain_dashboard import reviewed,stage_label,local_row
    assert reviewed(tmp_path,'unsubmitted-new-run') is None
    p={'candidate':dict(choice_jsd=.024,max_response_bias=.046),'reference':dict(choice_jsd=.026,max_response_bias=.042)}
    assert 'bias worse' in stage_label(p) and 'Goal unmet' in stage_label(p)
    assert local_row(p)['full_human_fit_acceptance_met'] is False
