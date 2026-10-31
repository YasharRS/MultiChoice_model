import numpy as np
from tools.audit_temporal_confidence import feature_vector,fit_regression,prediction,corr


def test_continuation_changes_confidence_features_without_changing_earlier_choice():
    t=np.arange(30000)*.1;r=np.zeros((3,len(t)));r[0]=30;r[1]=10
    x=feature_vector(r,t,0,100.,20.)
    r[1,2500:]=50
    changed=feature_vector(r,t,0,100.,20.)
    np.testing.assert_array_equal(x[:4],changed[:4])
    assert changed[4]<0 and changed[5]<0 and x[4]>0
    assert feature_vector(r,t,-1,np.nan,np.nan) is None
    assert feature_vector(r,t,0,2800.,20.) is None


def test_training_only_standardization_and_bounded_confidence_prediction():
    x=np.array([[0,1],[1,2],[2,3],[3,4]],float);y=np.array([10,30,60,90.]);w=np.ones(4)/4
    model=fit_regression(x,y,w,(0,1),.01);original=dict(model)
    p=prediction(model,np.array([[-1e8,-1e8],[1e8,1e8]]))
    assert np.all((p>=0)&(p<=100)) and model==original
    np.testing.assert_array_equal(model['mean'],[1.5,2.5])


def test_machine_precision_ranks_are_not_reported_as_confidence_information():
    assert corr([1,2,3],[50.,50.+1e-13,50.-1e-13]) is None
    assert corr([1,2,3],[10,20,30])==1
