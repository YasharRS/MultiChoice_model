import json
import numpy as np
import pytest
from behavioral.pilot.common import write,sha
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule


def capsule(root):
    classes=['cow','dog','horse'];identity=dict(task='3class',classes=classes,checkpoint_sha256='a'*64,
        parameter_sha256='b'*64,profile='gray_background',model_settings=dict(conv1_t=5.,conv2_t=5.,conv3_t=10.),
        channel_threshold_sha256='c'*64)
    np.savez_compressed(root/'mapping.npz',inverse_rms=np.ones(400),weights=np.zeros((256,3)))
    meta=dict(schema='causal_cumulative_kernel_mapping_v1',npz_sha256=sha(root/'mapping.npz'),classes=classes,
        family='causal_cumulative_anchored_rff',representation='global_sum',temporal=True,bias=False,positive_scale95=1.,
        fit_manifest=dict(provenance=dict(identity,case='trained',proof_sha256='d'*64)))
    write(root/'mapping.json',meta)
    review=dict(schema='independently_verified_matched_case_kernel_TRAIN_v1',status='verified',case='trained',case_identity=identity,
        task='3class',model_sha256=sha(root/'mapping.npz'),model_metadata_sha256=sha(root/'mapping.json'),contexts_replayed=41,
        normal_equation_fits_checked=369,max_relative_residual=1e-14,test_or_human_labels_used_for_fitting=False,wang_simulated=False)
    write(root/'training_review.json',review)
    write(root/'visual_train_selection.json',dict(case='trained',identity=identity,test_used_for_selection=False,human_outcomes_used=False))
    entry=dict(mapping_relative_path='mapping.npz',mapping_sha256=sha(root/'mapping.npz'),mapping_metadata_sha256=sha(root/'mapping.json'),
        training_review_sha256=sha(root/'training_review.json'),representation='global_sum',positive_scale95=1.,splits={})
    for split,levels in [('test_clean',(0.,)),('test_noisy',(.68,.74,.8,.86,.92))]:
        rows=[(c+'/'+str(i),label,level) for label,c in enumerate(classes) for i in range(36) for level in levels]
        path=root/(split+'.npz');np.savez_compressed(path,evidence=np.zeros((len(rows),30,3)),
            labels=np.array([r[1] for r in rows]),noise=np.array([r[2] for r in rows]),source_ids=np.array([r[0] for r in rows]))
        entry['splits'][split]=dict(relative_path=path.name,sha256=sha(path),n=len(rows))
    m=dict(schema='prepared_frozen_case_evidence_v1',status='prepared',task='3class',case='trained',classes=classes,identity=identity,
        human_data_included=False,wang_simulated=False,snn_training=False,test_training=False,selection_sha256=sha(root/'visual_train_selection.json'),
        cache_proof_sha256='d'*64,cases={'causal-kernel':entry})
    write(root/'manifest.json',m);return m


def test_case_capsule_preserves_zero_input_alignment_and_explicit_activation(tmp_path):
    m=capsule(tmp_path);c=FrozenCaseEvidenceCapsule(tmp_path,sha(tmp_path/'manifest.json'),'3class','a'*64)
    assert len(c.samples['test_noisy'])==540 and c.gain_hz('causal-kernel',2)==80.
    item=dict(c.samples['test_clean'][0],index=0)
    assert not c.evidence('causal-kernel',item).any()
    with pytest.raises(ValueError,match='checkpoint'):
        FrozenCaseEvidenceCapsule(tmp_path,sha(tmp_path/'manifest.json'),'3class','f'*64)
    m['identity']['channel_threshold_sha256']=None;write(tmp_path/'manifest.json',m)
    with pytest.raises(ValueError,match='activation'):
        FrozenCaseEvidenceCapsule(tmp_path,sha(tmp_path/'manifest.json'),'3class','a'*64)


def test_case_capsule_rejects_relabelled_stimuli_even_when_their_file_hash_is_updated(tmp_path):
    m=capsule(tmp_path);path=tmp_path/'test_clean.npz'
    with np.load(path,allow_pickle=False) as a:values={key:a[key].copy() for key in a.files}
    values['labels']=(values['labels']+1)%3;np.savez_compressed(path,**values)
    m['cases']['causal-kernel']['splits']['test_clean']['sha256']=sha(path);write(tmp_path/'manifest.json',m)
    with pytest.raises(ValueError,match='source/class'):
        FrozenCaseEvidenceCapsule(tmp_path,sha(tmp_path/'manifest.json'),'3class','a'*64)
