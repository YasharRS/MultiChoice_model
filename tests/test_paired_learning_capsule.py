import json
import numpy as np
import pytest
from behavioral.pilot.common import write,sha
from bridge.paired_learning_capsule import PairedLearningEvidenceCapsule


def capsule(root,case='sg'):
    classes=['cow','dog','horse'];identity=dict(task='3class',classes=classes,checkpoint_sha256='a'*64,
        parameter_sha256='b'*64,profile='gray_background',model_settings=dict(conv1_t=5.,conv2_t=5.,conv3_t=10.),
        channel_threshold_sha256='c'*64,learning_arm='sg' if case=='sg' else 'stdp')
    np.savez_compressed(root/'mapping.npz',inverse_rms=np.ones(400),weights=np.zeros((256,3)))
    meta=dict(schema='causal_cumulative_kernel_mapping_v1',npz_sha256=sha(root/'mapping.npz'),classes=classes,
        family='causal_cumulative_anchored_rff',representation='global_sum',temporal=True,bias=False,positive_scale95=1.,
        fit_manifest=dict(provenance=dict(identity,case=case,proof_sha256='d'*64)))
    write(root/'mapping.json',meta)
    review=dict(schema='independently_verified_paired_learning_kernel_TRAIN_v1',status='verified',case=case,case_identity=identity,
        task='3class',model_sha256=sha(root/'mapping.npz'),model_metadata_sha256=sha(root/'mapping.json'),contexts_replayed=41,
        normal_equation_fits_checked=369,max_relative_residual=1e-14,test_or_human_labels_used_for_fitting=False,wang_simulated=False)
    write(root/'training_review.json',review)
    write(root/'visual_train_selection.json',dict(case=case,identity=identity,test_used_for_selection=False,human_outcomes_used=False))
    entry=dict(mapping_relative_path='mapping.npz',mapping_sha256=sha(root/'mapping.npz'),mapping_metadata_sha256=sha(root/'mapping.json'),
        training_review_sha256=sha(root/'training_review.json'),representation='global_sum',positive_scale95=1.,splits={})
    for split,levels in [('test_clean',(0.,)),('test_noisy',(.68,.74,.8,.86,.92))]:
        rows=[(c+'/'+str(i),label,level) for label,c in enumerate(classes) for i in range(36) for level in levels]
        path=root/(split+'.npz');np.savez_compressed(path,evidence=np.zeros((len(rows),30,3)),
            labels=np.array([r[1] for r in rows]),noise=np.array([r[2] for r in rows]),source_ids=np.array([r[0] for r in rows]))
        entry['splits'][split]=dict(relative_path=path.name,sha256=sha(path),n=len(rows))
    m=dict(schema='prepared_paired_learning_case_evidence_v1',status='prepared',task='3class',case=case,classes=classes,identity=identity,
        human_data_included=False,wang_simulated=False,snn_training=False,test_training=False,selection_sha256=sha(root/'visual_train_selection.json'),
        cache_proof_sha256='d'*64,cases={'causal-kernel':entry})
    write(root/'manifest.json',m);return m


def test_case_capsule_preserves_zero_input_alignment_and_explicit_activation(tmp_path):
    m=capsule(tmp_path);c=PairedLearningEvidenceCapsule(tmp_path,sha(tmp_path/'manifest.json'),'3class','a'*64)
    assert len(c.samples['test_noisy'])==540 and c.gain_hz('causal-kernel',2)==80.
    item=dict(c.samples['test_clean'][0],index=0)
    assert not c.evidence('causal-kernel',item).any()
    with pytest.raises(ValueError,match='checkpoint'):
        PairedLearningEvidenceCapsule(tmp_path,sha(tmp_path/'manifest.json'),'3class','f'*64)
    m['identity']['channel_threshold_sha256']=None;write(tmp_path/'manifest.json',m)
    with pytest.raises(ValueError,match='activation'):
        PairedLearningEvidenceCapsule(tmp_path,sha(tmp_path/'manifest.json'),'3class','a'*64)


def test_case_capsule_rejects_relabelled_stimuli_even_when_their_file_hash_is_updated(tmp_path):
    m=capsule(tmp_path);path=tmp_path/'test_clean.npz'
    with np.load(path,allow_pickle=False) as a:values={key:a[key].copy() for key in a.files}
    values['labels']=(values['labels']+1)%3;np.savez_compressed(path,**values)
    m['cases']['causal-kernel']['splits']['test_clean']['sha256']=sha(path);write(tmp_path/'manifest.json',m)
    with pytest.raises(ValueError,match='source/class'):
        PairedLearningEvidenceCapsule(tmp_path,sha(tmp_path/'manifest.json'),'3class','a'*64)


def test_class_modulated_stdp_cannot_be_relabelled_as_the_sg_arm(tmp_path):
    m=capsule(tmp_path,case='class_stdp')
    c=PairedLearningEvidenceCapsule(tmp_path,sha(tmp_path/'manifest.json'),'3class','a'*64)
    assert c.manifest['identity']['learning_arm']=='stdp'
    m['identity']['learning_arm']='sg';write(tmp_path/'manifest.json',m)
    with pytest.raises(ValueError,match='learning identity'):
        PairedLearningEvidenceCapsule(tmp_path,sha(tmp_path/'manifest.json'),'3class','a'*64)


def test_paired_evidence_derivation_keeps_the_original_causal_numeric_function():
    import ast
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    def function(name):
        node=next(n for n in ast.parse((root/name).read_text()).body
                  if isinstance(n,ast.FunctionDef) and n.name=='independent_evidence')
        return ast.dump(node,include_attributes=False)
    assert function('tools/prepare_frozen_case_capsule.py')==function('tools/prepare_paired_learning_capsule.py')
