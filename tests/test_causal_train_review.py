import numpy as np
from bridge.causal_calibration import class_scales,clean_scale,calibrate
from bridge.augmented_evidence import drive
from tools.review_causal_train_evidence import independent_statistics,classification


def test_independent_audit_reconstructs_train_only_gains_and_clean_scaling():
    rng=np.random.default_rng(0);raw=rng.normal(size=(12,30,3))
    rows=[dict(split='train_augmented',label=c,noise_level=n) for c in range(3) for n in (0.,.8) for _ in range(2)]
    for mode in ('instant','signed_integrated'):
        for beta,power in [(0.,0.),(.5,1.),(1.,2.)]:
            g,r=class_scales(drive(raw,mode),rows,beta);scale=clean_scale(calibrate(raw,mode,g,power),rows)
            a,b,c=independent_statistics(raw,rows,mode,beta,power)
            np.testing.assert_allclose(a,g,atol=1e-13);np.testing.assert_allclose(b,r,atol=1e-13)
            np.testing.assert_allclose(c,scale,atol=1e-13)


def test_audit_counts_ties_and_zero_evidence_as_unanswered_not_first_class():
    a=np.zeros((3,2,3));a[0,0,0]=1;a[1,0,:2]=1
    result=classification(a,np.array([0,1,2]),3)
    assert result['unresolved']==2 and result['balanced_accuracy']==1/3
    assert result['confusion_matrix']==[[1,0,0,0],[0,0,0,1],[0,0,0,1]]
