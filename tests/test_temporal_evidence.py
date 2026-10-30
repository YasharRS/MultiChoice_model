"""A causal temporal decoder can distinguish equal spike totals without future leakage."""
import numpy as np
import pytest
from scipy.sparse import csr_matrix
from bridge.temporal_evidence import fit_temporal,image_design,TemporalEvidenceModel
from bridge.augmented_evidence import fit_augmented
from bridge.evidence import evidence_metrics


def data():
    rows=[];arrays=[]
    for c in range(3):
        for i in range(5):
            for noise in (0.,.68):
                x=np.zeros((30,400),dtype=np.uint16);x[10+c,0]=2+i%2
                rows.append(dict(source_id=f'{c}-{i}',label=c,noise_level=noise,split='train_augmented'));arrays.append(x)
    x=np.stack(arrays)
    return dict(rows=rows,classes=['a','b','c'],matrices=dict(times=csr_matrix(x.reshape(-1,400)),totals=csr_matrix(x.sum(axis=1))),
        provenance=dict(representation='global_sum')),x


def test_temporal_ridge_separates_equal_total_features_and_matches_dense_objective(tmp_path):
    d,x=data();ids=np.arange(len(x));design=image_design(d['matrices']['times'],len(x));model=fit_temporal(d,design,ids,1.)
    np.testing.assert_array_equal(design.toarray(),x.reshape(len(x),-1))
    active=[10*400,11*400,12*400];a=design[:,active].toarray()/model.rms.ravel()[active]
    y=np.array([[1. if r['label']==c else -.5 for c in range(3)] for r in d['rows']]);expected=np.linalg.solve(a.T@a+np.eye(3),a.T@y).T
    np.testing.assert_allclose(model.weights.transpose(1,0,2).reshape(3,-1)[:,active],expected,atol=1e-6,rtol=1e-5)
    e=model.sparse_transform(d,ids);np.testing.assert_allclose(e,model.transform(x),atol=1e-12)
    labels=np.array([r['label'] for r in d['rows']]);assert evidence_metrics(e,labels,3)['balanced_accuracy']==1.
    shared=fit_augmented(d,ids,family='linear',mode='instant',alpha=1.)
    assert evidence_metrics(shared.transform(x),labels,3)['balanced_accuracy']<=1/3
    assert not e[:,:10].any();later=x.copy();later[:,25,5]=100
    np.testing.assert_array_equal(model.transform(later)[:,:25],e[:,:25])
    assert not model.transform(np.zeros((1,30,400),dtype=np.uint16)).any()
    p=tmp_path/'model.npz';model.save(p);np.testing.assert_allclose(TemporalEvidenceModel.load(p).transform(x),e)
    with pytest.raises(ValueError):image_design(d['matrices']['times'],len(x)-1)


def test_mean_loss_regularization_keeps_same_shrinkage_when_training_rows_repeat():
    from scipy.sparse import vstack
    d,x=data();ids=np.arange(len(x));design=image_design(d['matrices']['times'],len(x));model=fit_temporal(d,design,ids,None,mean_loss_lambda=.1)
    repeated=dict(d,rows=d['rows']*2,matrices={key:vstack([value,value],format='csr') for key,value in d['matrices'].items()})
    other=fit_temporal(repeated,image_design(repeated['matrices']['times'],len(x)*2),np.arange(len(x)*2),None,mean_loss_lambda=.1)
    np.testing.assert_allclose(other.weights,model.weights,atol=1e-8,rtol=1e-6)
    assert model.alpha==.1*len(x) and other.alpha==model.alpha*2
    assert model.fit_manifest['regularization']['convention']=='mean squared error plus lambda L2'
    with pytest.raises(ValueError,match='alpha=None'):fit_temporal(d,design,ids,1.,mean_loss_lambda=.1)
    with pytest.raises(ValueError,match='sum-loss alpha'):fit_temporal(d,design,ids,33.)
