"""Robust readouts preserve true Ridge units, zero drive and temporal causality."""
import numpy as np
import pytest
from scipy.sparse import csr_matrix
from bridge.augmented_evidence import fit_augmented,drive,RobustEvidenceModel
from bridge.evidence import EvidenceModel


def data():
    rows=[];arrays=[]
    for c in range(3):
        for i in range(5):
            for noise in (0.,.68):
                x=np.zeros((30,400),dtype=np.uint16);x[10+c,c]=2+i%2;x[3,10]=1
                rows.append(dict(source_id=f'{c}-{i}',label=c,noise_level=noise,split='train_augmented'));arrays.append(x)
    x=np.stack(arrays)
    return dict(rows=rows,classes=['a','b','c'],matrices=dict(times=csr_matrix(x.reshape(-1,400)),totals=csr_matrix(x.sum(axis=1))),
        provenance=dict(representation='global_sum',training_scope='visual_TRAIN')),x


def test_augmented_ridge_matches_dense_same_objective_and_scale_uses_clean_only():
    d,x=data();ids=np.arange(len(x));model=fit_augmented(d,ids,family='linear',mode='instant',alpha=1.)
    active=[0,1,2,10];a=x.sum(axis=1).astype(float)[:,active]/model.rms[active]
    y=np.array([[1. if r['label']==c else -.5 for c in range(3)] for r in d['rows']])
    exact=np.linalg.solve(a.T@a+np.eye(4),a.T@y).T
    np.testing.assert_allclose(model.weights[:,active],exact,atol=1e-6,rtol=1e-5)
    np.testing.assert_allclose(model.sparse_transform(d,ids),model.transform(x),atol=1e-12)
    clean=[i for i,r in enumerate(d['rows']) if r['noise_level']==0];positive=model.transform(x[clean])
    assert model.positive_scale95==pytest.approx(np.quantile(positive[positive>0],.95))
    assert model.fit_manifest['source_count']==15 and model.fit_manifest['row_count']==30


def test_signed_memory_cancels_later_negative_evidence_and_never_looks_forward():
    scores=np.array([[[0.],[2.],[-1.],[-3.]]]);current=drive(scores,'signed_integrated')
    np.testing.assert_array_equal(current[0,:,0],[0,2,1,0])
    changed=scores.copy();changed[:,3]=100
    np.testing.assert_array_equal(drive(changed,'signed_integrated')[:,:3],current[:,:3])
    assert not drive(np.zeros((2,30,3)),'signed_integrated').any()


def test_robust_schema_prevents_legacy_loader_from_ignoring_memory(tmp_path):
    d,x=data();model=fit_augmented(d,np.arange(len(x)),family='soft',mode='signed_integrated')
    p=tmp_path/'mapping.npz';model.save(p)
    loaded=RobustEvidenceModel.load(p);np.testing.assert_allclose(loaded.transform(x),model.transform(x))
    with pytest.raises(ValueError):EvidenceModel.load(p)
    assert not loaded.transform(np.zeros((1,30,400),dtype=np.uint16)).any()


def test_shared_mean_loss_scaling_preserves_weights_when_training_is_duplicated():
    from scipy.sparse import vstack
    d,x=data();indices=np.arange(len(x));model=fit_augmented(d,indices,family='linear',mode='instant',mean_loss_lambda=.1)
    duplicated=dict(d,rows=d['rows']*2,matrices={name:vstack([a,a],format='csr') for name,a in d['matrices'].items()})
    other=fit_augmented(duplicated,np.arange(len(x)*2),family='linear',mode='instant',mean_loss_lambda=.1)
    np.testing.assert_allclose(model.weights,other.weights,atol=1e-6)
    assert other.alpha==pytest.approx(2*model.alpha)
    clean=[i for i,r in enumerate(d['rows']) if r['noise_level']==0]
    model.set_mode('signed_integrated',d,clean)
    assert not model.transform(np.zeros_like(x[:1])).any()
    with pytest.raises(ValueError,match='clean visual TRAIN'):model.set_mode('instant',d,[1])
