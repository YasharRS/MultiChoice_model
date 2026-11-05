from copy import deepcopy
import json
from types import SimpleNamespace
import numpy as np
import pytest
from bridge import class_shared_coupling_capsule as module
from behavioral.pilot.common import fingerprint
from decision.synaptic_precision import SynapticCircuit
from decision.config import WangConfig


def setup(tmp_path, monkeypatch, k=3, settings=None):
    task = f'{k}class'; n = 180*k; root = tmp_path/'class_shared_evidence'; root.mkdir()
    C = np.eye(k)*.7+np.ones((k,k))*.3/k
    np.savez(root/'operator_weights.npz', C_direction=C,
             maximum_direction_strength=np.array(1., dtype=np.float64))
    raw = np.arange(n*30*k, dtype=np.float64).reshape(n,30,k)/1e7
    samples = [dict(source_id=f'source{i//5}', label=(i//180),
                    noise_level=(.68,.74,.8,.86,.92)[i%5]) for i in range(n)]
    case = 'source_0' if k == 3 else 'causal-kernel'
    base = SimpleNamespace(classes=tuple(str(i) for i in range(k)), task=task,
        manifest=dict(identity={'checkpoint':'fixed'}), samples={'test_noisy':samples},
        cases={'causal-kernel':dict(mapping_sha256=module.HEADS[task] if k==4 else 'oldvisual',positive_scale95=1.)},
        arrays={'causal-kernel':{'test_noisy':raw}})
    base.cases[case] = dict(mapping_sha256=module.HEADS[task],positive_scale95=1.)
    base.arrays[case] = {'test_noisy':raw}
    base.evidence = lambda name,item: raw[item['index']].copy()
    monkeypatch.setattr(module, 'load_parent', lambda *args:base)
    m = dict(schema=module.SCHEMA,task=task,classes=list(base.classes),identity=base.manifest['identity'],
        parent=dict(directory='human_evidence' if k==3 else 'evidence_inputs',manifest_sha256='x'*64,
            case=case,mapping_sha256=module.HEADS[task],contrast=.25 if k==3 else 1.,
            positive_scale95=1.,circuit=SynapticCircuit().to_dict()),
        weights=dict(relative_path='operator_weights.npz',sha256=module.sha256(root/'operator_weights.npz')),
        parameters=settings or dict(mix=0.,gain=1.,temporal_tilt=0.),context='source_0',TRAIN_signature='a'*64,
        training_scope='human_ownTRAIN_native_response_proposal_direction',human_supervision_used=True,
        raw_human_records_included=False,human_response_targets_included=False,SNN_training=False,
        per_image_normalization=False,probabilities_are_sensory_input=False)
    def load(value=m):
        value['mapping_sha256'] = module.mapping_identity(value)
        (root/'manifest.json').write_text(json.dumps(value),encoding='utf-8')
        return module.ClassSharedEvidenceCapsule(root,module.sha256(root/'manifest.json'),task,'fixed')
    cap = load(); cfg = WangConfig(k,batch_size=20,seed=1729,stim_on_ms=50,stim_off_ms=1050)
    return cap, m, load, cfg


@pytest.mark.parametrize('k',[3,4])
def test_identity_keeps_parent_bytes_scale_and_changed_scope(tmp_path,monkeypatch,k):
    cap,m,_,_=setup(tmp_path,monkeypatch,k)
    np.testing.assert_array_equal(cap.arrays[module.CASE]['test_noisy'],cap.parent_evidence)
    assert cap.gain_hz(module.CASE,16 if k==3 else 8)==40*(16 if k==3 else 8)
    assert cap.cases[module.CASE]['mapping_sha256'] != cap.cases[module.CASE]['parent_mapping_sha256']
    assert m['human_supervision_used'] and not m['human_response_targets_included']


def test_metadata_cannot_change_connections_and_misalignment_rejected(tmp_path,monkeypatch):
    cap,_,_,_=setup(tmp_path,monkeypatch,settings=dict(mix=.7,gain=.8,temporal_tilt=.2))
    item=dict(index=0,split='test_noisy',**cap.samples['test_noisy'][0])
    result=cap.evidence(module.CASE,item)
    with pytest.raises(ValueError):cap.evidence(module.CASE,dict(item,label=2))
    with pytest.raises(ValueError):cap.evidence(module.CASE,dict(item,noise_level=.92))
    result[0]=99
    assert not np.any(cap.evidence(module.CASE,item)==99)


@pytest.mark.parametrize('field,value',[('human_response_targets_included',True),
    ('training_scope','visual_TRAIN_only'),('per_image_normalization',True),('subject_rows',[1])])
def test_forbidden_training_scope_and_private_targets_rejected(tmp_path,monkeypatch,field,value):
    _,m,load,_=setup(tmp_path,monkeypatch);m[field]=value
    with pytest.raises(ValueError):load(m)


def test_nominal_controls_explicitly_bypass_transfer(tmp_path,monkeypatch):
    cap,_,_,cfg=setup(tmp_path,monkeypatch,settings=dict(mix=1.,gain=.5,temporal_tilt=.5))
    setting=dict(id='test',evidence_case=module.CASE,mapping_sha256=cap.cases[module.CASE]['mapping_sha256'],
        gain=16.,contrast=1.,window_ms=1000.,circuit=SynapticCircuit().to_dict())
    from behavioral.research.intrinsic_plan import control_evidence
    item=dict(control='equal',source_id='control')
    batch=dict(setting=setting,items=[item]+[None]*19)
    e,gain,valid,_,schedule,audit=module.batch_input(cap,batch,cfg)
    np.testing.assert_array_equal(e[0],control_evidence(item,3,gain))
    assert valid==[0] and audit['nominal_controls_are_direct_class_rates_bypassing_transfer']
    assert not audit['class_shared_transfer_applied'] and np.all(schedule>=0)
    wrong=deepcopy(batch);wrong['setting']['circuit']['tau_nmda_ms']=120
    with pytest.raises(ValueError):module.batch_input(cap,wrong,cfg)
