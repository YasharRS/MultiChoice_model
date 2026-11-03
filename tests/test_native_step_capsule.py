import hashlib,json
from types import SimpleNamespace
import numpy as np
import pytest
import bridge.native_step_capsule as module


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def capsule_files(tmp_path,monkeypatch):
    base=tmp_path/'evidence_inputs';base.mkdir();human=tmp_path/'human_evidence';human.mkdir()
    samples=[dict(source_id='cow/a',label=0,noise_level=.68,split='test_noisy'),dict(source_id='dog/b',label=1,noise_level=.68,split='test_noisy')]
    prior=np.zeros((256,3));prior[:3]=np.eye(3)
    np.savez_compressed(base/'mapping.npz',weights=prior)
    frozen=SimpleNamespace(root=base,manifest=dict(identity=dict(checkpoint_sha256='checkpoint')),
        classes=('cow','dog','horse'),samples=dict(test_noisy=samples),
        cases={'causal-kernel':dict(positive_scale95=.8,mapping_sha256='basis')},arrays={})
    monkeypatch.setattr(module,'FrozenCaseEvidenceCapsule',lambda *a:frozen)
    name='source_0__native_step_g025';folder=human/name;folder.mkdir()
    d=np.zeros_like(prior);d[0]=[.01,-.01,0.];raw=prior+.25*.8*d;w=raw*np.linalg.norm(prior)/np.linalg.norm(raw)
    np.save(folder/'head.npy',w);np.save(folder/'direction.npy',d)
    e=np.ones((2,30,3));np.savez_compressed(folder/'evidence.npz',evidence=e,labels=[0,1],noise=[.68,.68],source_ids=['cow/a','dog/b'])
    c=dict(context='source_0',independently_TRAIN_probe_qualified=True,held_responses_used_for_learning=False,
        head_learning_method=module.LEARNING,bias=False,output='relu_causal_linear_head',positive_scale95=.8,
        scale_anchor=module.ANCHOR,normalized_probabilities_are_sensory_input=False,gamma=.25,gamma_id='g025',qualification_scope='existing_direction_only_not_native_choice_improvement',
        parent_direction_sha256=sha(folder/'direction.npy'),parent_gamma1_head_sha256='qualified-parent',
        maximum_pre_norm_relative_update=.25,pre_norm_rank_limit=1,source_frozen_RFF_mapping_sha256='basis',
        head_path=name+'/head.npy',mapping_sha256=sha(folder/'head.npy'),direction_path=name+'/direction.npy',
        direction_sha256=sha(folder/'direction.npy'),evidence_path=name+'/evidence.npz',evidence_sha256=sha(folder/'evidence.npz'),
        allowed_TRAIN_source_ids=['cow/a','dog/b'])
    m=dict(schema=module.SCHEMA,task='3class',scale_anchor=module.ANCHOR,head_learning_method=module.LEARNING,
        human_supervision_used=True,independent_TRAIN_review_sha256='review',raw_human_records_included=False,
        human_response_targets_included=False,SNN_training=False,probabilities_are_sensory_input=False,
        reference_directory='evidence_inputs',reference_manifest_sha256='base',identity=frozen.manifest['identity'],
        classes=list(frozen.classes),fixed_visual_positive_scale95=.8,registered_gamma_values=[.25,.5],step_proposal_sha256='proposal',contexts={name:c})
    def load():
        path=human/'manifest.json';path.write_text(json.dumps(m),encoding='utf8')
        return module.NativeStepEvidenceCapsule(human,sha(path),'3class','checkpoint')
    return human,folder,m,c,load


def test_explicit_human_scope_and_immutable_reference_scale(tmp_path,monkeypatch):
    _,_,m,c,load=capsule_files(tmp_path,monkeypatch)
    cap=load();assert cap.gain_hz('source_0__native_step_g025',16.)==800.
    c['positive_scale95']=.9
    with pytest.raises(ValueError):load()
    c['positive_scale95']=.8;m['human_supervision_used']=False
    with pytest.raises(ValueError):load()


def test_fullrank_or_changed_global_head_transport_rejected(tmp_path,monkeypatch):
    _,folder,_,c,load=capsule_files(tmp_path,monkeypatch)
    d=np.load(folder/'direction.npy');d[1]=[0.,.01,-.01];np.save(folder/'direction.npy',d);c['direction_sha256']=sha(folder/'direction.npy')
    with pytest.raises(ValueError,match='rank1'):load()


def test_stimulus_alignment_and_raw_target_upload_rejected(tmp_path,monkeypatch):
    _,folder,_,c,load=capsule_files(tmp_path,monkeypatch)
    np.savez_compressed(folder/'evidence.npz',evidence=np.ones((2,30,3)),labels=[1,0],noise=[.68,.68],source_ids=['cow/a','dog/b'])
    c['evidence_sha256']=sha(folder/'evidence.npz')
    with pytest.raises(ValueError,match='alignment'):load()
    np.savez_compressed(folder/'evidence.npz',evidence=np.ones((2,30,3)),labels=[0,1],noise=[.68,.68],source_ids=['cow/a','dog/b'],human_targets=[0,1])
    c['evidence_sha256']=sha(folder/'evidence.npz')
    with pytest.raises(ValueError,match='Only evidence'):load()


def test_unregistered_step_or_false_native_qualification_is_rejected(tmp_path,monkeypatch):
    _,_,_,c,load=capsule_files(tmp_path,monkeypatch)
    c['gamma']=1.
    with pytest.raises(ValueError):load()
    c['gamma']=.25;c['qualification_scope']='native_choice_improvement_verified'
    with pytest.raises(ValueError):load()
