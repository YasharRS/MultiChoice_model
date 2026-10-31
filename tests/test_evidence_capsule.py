"""Portable sensory banks require full identity alignment and frozen TRAIN selections."""
import json
import numpy as np
import pytest
from bridge.evidence_capsule import EvidenceCapsule
from behavioral.pilot.common import write,sha
from behavioral.research.connector_plan import make_plan
from behavioral.research.connector_gpu import batch_input
from decision.config import WangConfig
from decision.extended import ExtendedCircuit


def fixture(root):
    path=root/'mapping.npz';np.savez_compressed(path,weights=np.zeros((3,400)),rms=np.ones(400))
    meta=dict(schema='robust_spike_evidence_mapping_v1',classes=['a','b','c'],npz_sha256=sha(path),family='linear',representation='global_sum',
        positive_scale95=2.,fit_manifest=dict(drive_mode='signed_integrated',training_data='clean_and_noisy_visual_TRAIN_only'))
    write(path.with_suffix('.json'),meta)
    lock=dict(test_used_for_selection=False,human_outcomes_used=False,selection={'3class':{'linear':dict(model_sha256=sha(path),threshold=2.,mode='signed_integrated')}})
    write(root/'visual_train_selection.json',lock)
    case=dict(mapping_relative_path=path.name,mapping_sha256=sha(path),mapping_metadata_sha256=sha(path.with_suffix('.json')),
        positive_scale95=2.,family='linear',representation='global_sum',threshold=2.,drive_mode='signed_integrated',splits={})
    for split,levels in (('test_clean',(0.,)),('test_noisy',(.68,.74,.8,.86,.92))):
        labels=np.array([c for c in range(3) for i in range(36) for n in levels]);noise=np.array([n for c in range(3) for i in range(36) for n in levels])
        ids=np.array([f'{c}/{i}' for c in range(3) for i in range(36) for n in levels]);e=np.zeros((len(labels),30,3));e[:,15,0]=1.
        p=root/(split+'.npz');np.savez_compressed(p,evidence=e,labels=labels,noise=noise,source_ids=ids)
        case['splits'][split]=dict(relative_path=p.name,sha256=sha(p),n=len(labels))
    m=dict(schema='prepared_robust_spike_evidence_bank_v1',status='prepared',human_data_included=False,wang_simulated=False,test_training=False,
        selection_sha256=sha(root/'visual_train_selection.json'),tasks={'3class':dict(classes=['a','b','c'],checkpoint_sha256='original-SNN',cases={'robust-linear':case})})
    write(root/'manifest.json',m);return m


def load(root):return EvidenceCapsule(root,sha(root/'manifest.json'),'3class','original-SNN')


def test_capsule_preserves_ordinal_bins_identities_and_fixed_clean_train_scale(tmp_path):
    fixture(tmp_path);capsule=load(tmp_path)
    assert capsule.gain_hz('robust-linear',8)==160.
    item=dict(capsule.samples['test_noisy'][15],index=15)
    e=capsule.evidence('robust-linear',item);assert e[15,0]==1. and not e[:15].any()
    e[:]=99
    assert capsule.evidence('robust-linear',item)[15,0]==1.
    with pytest.raises(ValueError):capsule.evidence('robust-linear',dict(item,index=-1))
    with pytest.raises(ValueError):capsule.evidence('robust-linear',dict(item,label=2))
    with pytest.raises(ValueError):capsule.gain_hz('robust-linear',-1)


def test_capsule_rejects_changed_files_or_frozen_model_identity(tmp_path):
    m=fixture(tmp_path);p=tmp_path/'test_noisy.npz'
    with p.open('ab') as stream:stream.write(b'changed')
    with pytest.raises(ValueError,match='hash differs'):load(tmp_path)
    fixture(tmp_path)
    with pytest.raises(ValueError,match='checkpoint'):EvidenceCapsule(tmp_path,sha(tmp_path/'manifest.json'),'3class','other-SNN')


def test_capsule_rejects_outside_paths_and_test_selected_connectors(tmp_path):
    m=fixture(tmp_path);m['tasks']['3class']['cases']['robust-linear']['mapping_relative_path']='../outside.npz';write(tmp_path/'manifest.json',m)
    with pytest.raises(ValueError):load(tmp_path)
    m=fixture(tmp_path);p=tmp_path/'visual_train_selection.json';lock=json.loads(p.read_text());lock['test_used_for_selection']=True;write(p,lock)
    m['selection_sha256']=sha(p);write(tmp_path/'manifest.json',m)
    with pytest.raises(ValueError,match='forbidden'):load(tmp_path)


def test_sensory_native_plan_preserves_circuit_parameters_slots_and_real_duration(tmp_path):
    fixture(tmp_path);capsule=load(tmp_path)
    candidate=dict(id='robust-A',gain=8.,contrast=2.,window_ms=1500,evidence_case='robust-linear',
        circuit=ExtendedCircuit(w_plus=1.7,selective_recurrence_scale=.7,excitatory_tau_ms=35.).to_dict())
    plan=make_plan(capsule,'3class',[candidate],sources_per_class=5)
    assert len(plan['batches'])==7
    assert all(b['setting']['circuit']['excitatory_tau_ms']==35. for b in plan['batches'])
    assert plan['batches'][0]['phase']=='background_control'
    cfg=WangConfig(3,stim_on_ms=50,stim_off_ms=1550)
    e,gain,valid,parameters,schedule=batch_input(capsule,plan['batches'][2],cfg)
    assert valid==list(range(15)) and not e[15:].any() and not schedule[:,15:].any()
    assert not schedule[:500].any() and not schedule[15500:].any()
    assert schedule[8000:8500].any() and parameters.excitatory_tau_ms==35.
    zero=batch_input(capsule,plan['batches'][0],cfg)[-1];assert not zero.any()
    control=plan['batches'][1];rates=batch_input(capsule,control,cfg)[-1]
    assert np.all(rates[1000,0]==40.)
    with pytest.raises(ValueError,match='truncated'):batch_input(capsule,plan['batches'][2],WangConfig(3,stim_off_ms=550))
    wrong=dict(candidate,gain=100000.)
    with pytest.raises(ValueError,match='domain'):make_plan(capsule,'3class',[wrong],5)
    # Clean diagnostics are not scheduled by the noisy human screen. Their
    # eventual physical validity is checked if/when a clean trial is simulated.
    capsule.arrays['robust-linear']['test_clean']=np.full((108,30,3),1e8)
    assert make_plan(capsule,'3class',[candidate],5)['stage']=='robust_connector_search'
    clean_item=dict(capsule.samples['test_clean'][0],index=0)
    clean_batch=dict(plan['batches'][2],items=[clean_item]+[None]*19)
    with pytest.raises(ValueError,match='saturates'):batch_input(capsule,clean_batch,cfg)


def test_portable_native_capsule_keeps_only_requested_task_and_archived_mapping_hashes(tmp_path):
    from tools.build_robust_wang_jobs import capsule_files,prior_circuits
    m=fixture(tmp_path);m['tasks']['4class']=dict(classes=['other'],cases={});write(tmp_path/'manifest.json',m)
    files=capsule_files(tmp_path,'3class');portable=tmp_path/'portable';portable.mkdir()
    for name,value in files.items():p=portable/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(value)
    capsule=EvidenceCapsule(portable/'evidence_inputs',sha(portable/'evidence_inputs/manifest.json'),'3class','original-SNN')
    assert list(capsule.manifest['tasks'])==['3class']
    assert not (portable/'evidence_inputs/mapping.npz').exists()
    assert capsule.cases['robust-linear']['mapping_sha256']==sha(tmp_path/'mapping.npz')
    original=ExtendedCircuit();other=ExtendedCircuit(excitatory_tau_ms=35.)
    rows=[dict(task='3class',aggregate=dict(total=.1),setting=dict(circuit=original.to_dict())),
        dict(task='3class',aggregate=dict(total=.2),setting=dict(circuit=other.to_dict()))]
    assert prior_circuits(dict(cases=rows),'3class')==(original,other)


def test_explicit_case_locks_keep_multiple_models_of_one_family_distinct(tmp_path):
    import copy
    m=fixture(tmp_path);case=m['tasks']['3class']['cases']['robust-linear']
    second=copy.deepcopy(case);second['mapping_relative_path']='second.npz'
    (tmp_path/'second.npz').write_bytes((tmp_path/'mapping.npz').read_bytes())
    meta=json.loads((tmp_path/'mapping.json').read_text());meta['fit_manifest']['drive_mode']='instant'
    write(tmp_path/'second.json',meta);second['mapping_metadata_sha256']=sha(tmp_path/'second.json');second['drive_mode']='instant'
    m['tasks']['3class']['cases']['second']=second
    lock=json.loads((tmp_path/'visual_train_selection.json').read_text());lock['schema']='locked_activation_case_selection_v1'
    lock['selection']['3class']={name:dict(model_sha256=c['mapping_sha256'],metadata_sha256=c['mapping_metadata_sha256'],threshold=c['threshold'],mode=c['drive_mode'],family=c['family'],representation=c['representation']) for name,c in m['tasks']['3class']['cases'].items()}
    write(tmp_path/'visual_train_selection.json',lock);m['selection_sha256']=sha(tmp_path/'visual_train_selection.json');write(tmp_path/'manifest.json',m)
    assert set(load(tmp_path).cases)=={'robust-linear','second'}
    lock['selection']['3class']['second']['metadata_sha256']=case['mapping_metadata_sha256']
    write(tmp_path/'visual_train_selection.json',lock);m['selection_sha256']=sha(tmp_path/'visual_train_selection.json');write(tmp_path/'manifest.json',m)
    with pytest.raises(ValueError,match='metadata differs'):load(tmp_path)


def test_causal_class_gains_and_time_envelope_must_match_the_frozen_train_lock(tmp_path):
    m=fixture(tmp_path);case=m['tasks']['3class']['cases']['robust-linear'];path=tmp_path/'mapping.json'
    meta=json.loads(path.read_text());meta.update(schema='causal_calibrated_spike_mapping_v1',family='causal_calibrated_linear')
    meta['fit_manifest'].update(class_rms_beta=.5,time_power=2.)
    write(path,meta);case.update(family=meta['family'],class_rms_beta=.5,time_power=2.,mapping_metadata_sha256=sha(path))
    lock=dict(schema='locked_causal_train_selection_v1',test_used_for_selection=False,human_outcomes_used=False,
        selection={'3class':{'robust-linear':dict(model_sha256=case['mapping_sha256'],metadata_sha256=case['mapping_metadata_sha256'],
            threshold=case['threshold'],mode=case['drive_mode'],family=case['family'],representation=case['representation'],class_rms_beta=.5,time_power=2.)}})
    write(tmp_path/'visual_train_selection.json',lock);m['selection_sha256']=sha(tmp_path/'visual_train_selection.json');write(tmp_path/'manifest.json',m)
    assert load(tmp_path).cases['robust-linear']['time_power']==2.
    lock['selection']['3class']['robust-linear']['time_power']=1.
    write(tmp_path/'visual_train_selection.json',lock);m['selection_sha256']=sha(tmp_path/'visual_train_selection.json');write(tmp_path/'manifest.json',m)
    with pytest.raises(ValueError,match='Causal calibration differs'):load(tmp_path)
