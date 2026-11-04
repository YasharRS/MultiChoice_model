import csv
import json
from pathlib import Path
import zipfile

import numpy as np
import pytest

from behavioral.research import goal32_native_objective as target
from behavioral.research.joint_intrinsic_domain import circuit,key
from behavioral.research.pooled_protocol import training_signature


def human_rows(k=3):
    rows=[]
    for noise in (.68,.74,.8,.86,.92):
        for label in range(k):
            for subject in range(20):
                rows.append(dict(task=f'{k}class',trial_id=f'{noise}-{label}-{subject}',
                    subject_id=str(subject),source_id=f'c{label}/source',true_label_vision=label,
                    choice_vision=(label+(subject%5==0))%k,noise_level=noise,
                    decision_time_s=.5+label*.01,reaction_time_s=1.5+noise/10,
                    confidence_0_100=75.-noise*10,
                    valid_choice=True,valid_DT=True,valid_RT=True,valid_C=True))
    return rows


def test_joint_objective_weights_accuracy_and_both_times():
    raw=dict(choice_jsd=.2,accuracy_mae=.3,DT_mean_mae_s=.2,RT_mean_mae_s=.4,C_mean_mae=10.)
    margins=dict(choice_jsd=.1,accuracy=.1,DT=.1,RT=.2,C=5.)
    actual=target.joint_from_raw(raw,margins)
    assert actual['choice_component']==pytest.approx(2.5)
    assert actual['time_component']==pytest.approx(2.)
    assert actual['confidence_component']==pytest.approx(2.)
    assert actual['total']==pytest.approx(6.5/3.)
    assert actual['total']!=pytest.approx(2.)  # Legacy JSD-only total.
    raw['RT_mean_mae_s']=None
    assert target.joint_from_raw(raw,margins)['total'] is None


def test_choice_gate_cannot_rescue_bias_with_better_average_fit():
    ref=dict(choice_jsd=.1,accuracy_mae=.1,max_response_bias=.04,tie_fraction=0.,timeout_fraction=.01)
    candidate=dict(ref,choice_jsd=.05,accuracy_mae=.05,max_response_bias=.04001)
    checked=target.choice_gate(candidate,ref,True)
    assert not checked['eligible'] and not checked['guards']['max_response_bias']
    assert target.choice_gate(ref,ref,True)['eligible']
    assert not target.choice_gate(ref,ref,False)['eligible']


def test_held_outcomes_not_parsed_before_source_mask(tmp_path):
    rows=human_rows();fields=list(rows[0]);path=tmp_path/'trials.csv'
    with path.open('w',newline='',encoding='utf-8') as stream:
        w=csv.DictWriter(stream,fieldnames=fields);w.writeheader();w.writerows(rows)
        held=dict(rows[0],source_id='held-source',decision_time_s='HELD_NOT_A_NUMBER',
                  confidence_0_100='HELD_MUST_NOT_BE_PARSED',choice_vision='HELD')
        w.writerow(held)
    fold=dict(train_ids=sorted({r['source_id'] for r in rows}),train_rows=len(rows),
              train_signature=training_signature(rows))
    actual=target.own_rows(path,'3class',fold)
    assert len(actual)==300 and training_signature(actual)==fold['train_signature']


def native_bank(tmp_path,task='3class'):
    k=int(task[0]);unit=[.5]*6;point_key=key(task,'source_0',unit)
    setting=dict(id='center',mapping_sha256=target.HEADS[task],circuit=circuit(unit).to_dict(),**target.INPUTS[task])
    samples=[];rows=[]
    for i in range(180*k):
        label=i//180;noise=(.68,.74,.8,.86,.92)[i%5]
        sample=dict(index=i,source_id=f'c{label}/source{i//5}',label=label,noise_level=noise)
        row=dict(sample,task=task,split='test_noisy',setting=setting,repeat=0,phase=target.DATA_PHASE,
            native_seed=target.NATIVE_SEED,slot=i%20,expected_slot=i%20,batch=i//20,
            physical_native_path=dict(ref='account/run',version=1,batch=i//20,slot=i%20,seed=target.NATIVE_SEED),
            choice=label,tie=False,timeout=False,L_s=.3,gap_hz=10.,threshold_hz=20.,
            readout_rule='gated_sustained_same_winner',readout_dwell_ms=50.,readout_margin_hz=0.,
            readout_gate_fraction=.25 if k==3 else 0.)
        samples.append(sample);rows.append(row)
    endpoint=tmp_path/'rows.jsonl'
    def write_endpoint():
        endpoint.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
    write_endpoint()
    entry=dict(task=task,context='source_0',job='registered-point',candidate=setting,kinetic_point=dict(parameter_key=point_key,unit_point=unit),
        native_paths=len(rows),native_repeats_per_image=1,image_indices=list(range(len(rows))),
        full_presented_stimulus_coverage=True,final_R10_confirmation=False,
        endpoint_path=str(endpoint),endpoint_sha256=target.sha(endpoint),readout_eligible=True)
    root=Path(target.__file__).resolve().parents[2]
    hashes={name:target.sha(root/name) for name in target.NATIVE_SOURCES}
    registration=tmp_path/'objective.json'
    registration.write_text(json.dumps(dict(schema=target.SCHEMA,source_sha256=hashes)),encoding='utf-8')
    bundle=tmp_path/'source.zip'
    bundled={name:digest for name,digest in hashes.items() if name.startswith(('behavioral/','bridge/','decision/'))}
    with zipfile.ZipFile(bundle,'x') as archive:
        for name in bundled:archive.write(root/name,name)
        archive.writestr('source_manifest.json',json.dumps(dict(files=bundled)))
    design=tmp_path/'native_measurement_design.json';manifest=tmp_path/'jobs_manifest.json'
    terminal=tmp_path/'terminal_deployment.json';inventory=tmp_path/'artifact_inventory/registered-point.json'
    inventory.parent.mkdir()
    spec=dict(parameter_key=point_key,unit_point=unit)
    design.write_text(json.dumps(dict(run_id='fresh-run',jobs={'registered-point':spec},
        bindings=dict(objective_registration=target.bind(registration)),source_sha256=hashes)),encoding='utf-8')
    job=dict(job='registered-point',tasks=[task],account='account',kernel_slug='account/run',
        expected_version_number=1,current_goal32_six_intrinsic=True,
        objective_registration_sha256=target.sha(registration),joint_intrinsic_design=spec,
        native_plan=dict(point=entry['kinetic_point'],candidates=[setting],coverage=dict(native_data_paths=len(rows))),
        bundle_path=str(bundle),bundle_sha256=target.sha(bundle))
    manifest.write_text(json.dumps(dict(run_id='fresh-run',native_measurement_design=target.bind(design),jobs=[job])),encoding='utf-8')
    terminal.write_text(json.dumps(dict(run_id='fresh-run',jobs={'registered-point':dict(status='COMPLETE',version_number=1,ref='account/run')})),encoding='utf-8')
    inventory.write_text(json.dumps(dict(schema='vision_artifact_inventory_v1',job='registered-point',
        account='account',ref='account/run',version_number=1,backup_complete=True,
        files=[dict(name='source_manifest.json',backup_status='verified')])),encoding='utf-8')
    bank=dict(schema=target.BANK_SCHEMA,status='verified',jobs=[dict(job='registered-point',status='verified',
        inventory=target.bind(inventory),published_files=1)],candidates=[entry],
        jobs_manifest=target.bind(manifest),terminal_state=target.bind(terminal),design=target.bind(design),
        collector_source_sha256=hashes)
    path=tmp_path/'comparison.json'
    path.write_text(json.dumps(bank),encoding='utf-8')
    return path,bank,rows,samples,point_key,write_endpoint


@pytest.mark.parametrize('drift',('manifest_bytes','terminal_owner','inventory_owner','selected_job','collector_source','source_bundle'))
def test_native_verified_status_cannot_replace_transitive_job_and_source_provenance(tmp_path,drift):
    path,bank,rows,samples,point_key,_=native_bank(tmp_path)
    # The complete unmodified certificate is accepted before each corruption.
    target.load_native_entry(path,'3class',point_key,samples)
    if drift=='manifest_bytes':
        Path(bank['jobs_manifest']['path']).write_text('{}',encoding='utf-8')
    elif drift=='terminal_owner':
        p=Path(bank['terminal_state']['path']);data=target.read(p)
        data['jobs']['registered-point']['ref']='another/account-run';p.write_text(json.dumps(data),encoding='utf-8')
        bank['terminal_state']=target.bind(p)
    elif drift=='inventory_owner':
        p=Path(bank['jobs'][0]['inventory']['path']);data=target.read(p)
        data['account']='another-account';p.write_text(json.dumps(data),encoding='utf-8')
        bank['jobs'][0]['inventory']=target.bind(p)
    elif drift=='selected_job':bank['candidates'][0]['job']='unverified-other-point'
    elif drift=='collector_source':bank['collector_source_sha256']['decision/model.py']='0'*64
    elif drift=='source_bundle':
        manifest=Path(bank['jobs_manifest']['path']);data=target.read(manifest)
        bundle=Path(data['jobs'][0]['bundle_path'])
        with zipfile.ZipFile(bundle) as archive:contents={name:archive.read(name) for name in archive.namelist()}
        contents['decision/model.py']=b'changed physics'
        with zipfile.ZipFile(bundle,'w') as archive:
            for name,value in contents.items():archive.writestr(name,value)
        data['jobs'][0]['bundle_sha256']=target.sha(bundle)
        manifest.write_text(json.dumps(data),encoding='utf-8');bank['jobs_manifest']=target.bind(manifest)
    path.write_text(json.dumps(bank),encoding='utf-8')
    with pytest.raises(ValueError):target.load_native_entry(path,'3class',point_key,samples)


def test_native_center_from_another_objective_registration_is_not_fresh_matched_reference(tmp_path):
    path,bank,rows,samples,point_key,_=native_bank(tmp_path)
    actual=target.read(bank['design']['path'])['bindings']['objective_registration']
    target.load_native_entry(path,'3class',point_key,samples,objective_registration=actual)
    old=tmp_path/'older_objective.json';old.write_text('{}',encoding='utf-8')
    with pytest.raises(ValueError,match='fresh objective'):
        target.load_native_entry(path,'3class',point_key,samples,objective_registration=target.bind(old))


@pytest.mark.parametrize('task',('3class','4class'))
@pytest.mark.parametrize('drift',('source_id','native_seed','expected_slot'))
def test_full_actual_R1_bank_rejects_image_and_seed_drift(tmp_path,task,drift):
    path,bank,rows,samples,point_key,write=native_bank(tmp_path,task)
    loaded=target.load_native_entry(path,task,point_key,samples)
    assert len(loaded[2])==180*int(task[0])
    rows[13][drift]={'source_id':'another-image','native_seed':123,'expected_slot':0}[drift];write()
    bank['candidates'][0]['endpoint_sha256']=target.sha(bank['candidates'][0]['endpoint_path'])
    path.write_text(json.dumps(bank),encoding='utf-8')
    with pytest.raises(ValueError,match='alignment'):
        target.load_native_entry(path,task,point_key,samples)


def test_reference_observer_cache_cannot_cross_training_context(tmp_path):
    from tools.score_goal32_native_point import reuse_reference,fingerprint
    identity=dict(task='3class',TRAIN='source0-ownTRAIN',head='frozen-head')
    (tmp_path/'reference_observer_cache.json').write_text(json.dumps(dict(identity=identity,
        identity_sha256=fingerprint(identity))),encoding='utf-8')
    with pytest.raises(ValueError,match='different TRAIN'):
        reuse_reference(tmp_path,dict(identity,TRAIN='other-fold'))


def test_choice_failure_starts_no_observer_optimizer(tmp_path,monkeypatch):
    from tools import score_goal32_native_point as scorer
    train=human_rows();fold=dict(train_signature=training_signature(train),norms=dict(choice_jsd=.1,DT=.1,RT=.1,C=10.),
        human_human_margins=dict(choice_jsd=.1,accuracy=.1,DT=.1,RT=.1,C=10.))
    tt=target.make_target(train,3,norms=fold['norms'])
    source=tmp_path/'input.json';source.write_text('{}',encoding='utf-8')
    prepared=dict(reg=dict(source_sha256={}),fold=fold,train=train,rows=[{}]*15,reference=[],
        entry=dict(kinetic_point=dict(unit_point=[.5]*6),candidate=dict(mapping_sha256=target.HEADS['3class'])),
        endpoint=target.bind(source),reference_endpoint=target.bind(source),models={},
        gate=dict(eligible=False,guards=dict(max_response_bias=False),controls_eligible=True),target=tt)
    monkeypatch.setattr(scorer,'prepare',lambda *args:prepared)
    def forbidden(*args,**kwargs):raise AssertionError('Observer rescue invoked')
    monkeypatch.setattr(scorer,'calibrate_and_verify',forbidden)
    result=scorer.score(source,source,source,'3class','point',tmp_path/'attempt')
    assert result['status']=='infeasible' and result['objective'] is None
    assert not result['observer_fits_started']
    assert not (tmp_path/'attempt/observers').exists()
    assert result['noise_variance'] is None


def test_rounded_input_diagnostic_preserves_zero_temporal_order_and_no_held_targets():
    rows=human_rows();samples=[]
    for label in range(3):
        for noise in (.68,.74,.8,.86,.92):
            samples.append(dict(source_id=f'c{label}/source',label=label,noise_level=noise,index=len(samples)))
    # One source/noise with no human TRAIN observations is an unread held input.
    samples.append(dict(source_id='held',label=0,noise_level=.92,index=len(samples)))
    evidence=np.zeros((len(samples),30,3))
    evidence[:15,:,0]=.1;evidence[0]=0
    evidence[-1]=9999.  # Excluded by TRAIN metadata before the Hz-domain check.
    first=target.input_diagnostics(evidence,samples,rows,3,gain_multiplier=16.,contrast=.25,clean_TRAIN_q95=1.)
    assert first['images']==15 and first['human_TRAIN_rows']==300
    assert first['prefix_summary'][0]['zero_evidence_images']==1
    lengths=first['physical_bin_lengths_seconds']
    assert set(round(x,4) for x in lengths)=={.0333,.0334}
    assert sum(lengths)==pytest.approx(1.)
    assert not first['normalized_masses_are_sensory_input'] and not first['rate_is_measured_AMPA_current']
    changed=evidence.copy();changed[:15,5:,:]*=2
    later=target.input_diagnostics(changed,samples,rows,3,gain_multiplier=16.,contrast=.25,clean_TRAIN_q95=1.)
    assert first['prefix_summary'][0]==later['prefix_summary'][0]
    assert first['prefix_summary'][-1]!=later['prefix_summary'][-1]
