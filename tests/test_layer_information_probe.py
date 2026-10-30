"""Layer probes are TRAIN-scaled, causal-prefix diagnostics with explicit zero evidence."""
import numpy as np
from scipy.sparse import csr_matrix
from tools.probe_layer_information import predict_ridge,metrics
from tools.collect_layer_audit import collisions


def test_layer_probe_ignores_validation_only_columns_and_preserves_zero_input():
    x=np.vstack([np.eye(3)[c]*v for c in range(3) for v in (1.,2.,3.)]);x=np.column_stack((x,np.zeros(len(x))))
    y=np.repeat(np.arange(3),3);test=np.vstack((np.column_stack((np.eye(3),np.zeros(3))),np.zeros((1,4))))
    scores,fit,model=predict_ridge(csr_matrix(x),y,csr_matrix(test),3)
    altered=test.copy();altered[:,-1]=1e9
    other,_,_=predict_ridge(csr_matrix(x),y,csr_matrix(altered),3)
    np.testing.assert_allclose(scores,other,atol=1e-14);assert fit['status']=='converged' and 3 not in model['active']
    np.testing.assert_array_equal(scores[-1],np.zeros(3));assert np.array_equal(scores[:3].argmax(axis=1),np.arange(3))


def test_zero_layer_is_an_unresolved_exact_fit_not_a_fabricated_choice():
    scores,fit,model=predict_ridge(csr_matrix((6,10)),np.repeat(np.arange(3),2),csr_matrix((3,10)),3)
    result=metrics(scores,np.arange(3),3)
    assert fit['status']=='exact_zero_design' and result['unresolved']==3 and result['balanced_accuracy']==0
    assert not len(model['active'])
    tiny=metrics(np.ones((3,3))*1e-14,np.arange(3),3);assert tiny['unresolved']==3
    bound=collisions([dict(label=c) for c in range(3)]*2,['same']*6,3)
    assert bound['observed_code_classification_bound']==1/3 and bound['unique_first_event_codes']==1
