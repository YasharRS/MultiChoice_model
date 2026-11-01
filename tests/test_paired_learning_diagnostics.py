import numpy as np
from scipy import sparse
from tools.review_paired_learning_diagnostics import partition,recompute


def data():
    rows=[dict(split='train_augmented',source_id=f'{c}/source{s}',label=c,noise_level=noise)
        for c in range(3) for s in range(10) for noise in (0.,.68,.74,.8,.86,.92)]
    totals=np.zeros((len(rows),400))
    for i,r in enumerate(rows):
        totals[i,r['label']]=4 if r['noise_level']==0 else 2
        totals[i,10+i//6]=1
    return dict(rows=rows,matrices={'totals':sparse.csr_matrix(totals)})


def test_direct_scipy_replay_matches_declared_ridge_classifier_and_excludes_validation():
    from sklearn.linear_model import RidgeClassifier
    d=data();fit,valid,probe=partition(d['rows']);value,weights=recompute(d)
    clf=RidgeClassifier(alpha=10.,fit_intercept=False,solver='lsqr',tol=1e-5)
    clf.fit(d['matrices']['totals'][probe].toarray(),np.array([d['rows'][i]['label'] for i in probe]))
    np.testing.assert_allclose(weights,clf.coef_.T,rtol=0,atol=1e-13)
    assert value['source_counts']==dict(fit=24,validation=6,clean_probe=24)
    assert not set(fit)&set(valid)
    for record in value['records']:
        assert record['n']==6 and record['balanced_accuracy']==1
    changed=d['matrices']['totals'].toarray()
    for i,r in enumerate(d['rows']):
        if r['source_id'] in valid:changed[i]=99
    d['matrices']['totals']=sparse.csr_matrix(changed)
    _,other=recompute(d)
    np.testing.assert_array_equal(weights,other)


def test_silent_features_remain_zero_and_ties_are_not_correct_predictions():
    d=data();d['matrices']['totals']=sparse.csr_matrix(d['matrices']['totals'].shape)
    value,weights=recompute(d)
    np.testing.assert_array_equal(weights,np.zeros((400,3)))
    assert all(r['zero_activity']==6 and r['balanced_accuracy']==0 for r in value['records'])
