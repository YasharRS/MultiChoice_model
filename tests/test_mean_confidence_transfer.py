import copy
import numpy as np
import pytest
from behavioral.pilot.observation import make_native,quadrature
from behavioral.research.mean_confidence_transfer import scales,point_predictions,means,select,Support


def native():
    rows=[dict(noise_level=.5,label=i%3,source_id=str(i),choice=i%3,L_s=.1+i*.01,
        gap_hz=float(i%5),tie=False,timeout=False) for i in range(18)]
    rows.extend([dict(rows[0],source_id='timeout',choice=-1,L_s=None,gap_hz=None,tie=False,timeout=True)])
    return make_native(rows,3)


def test_exact_support_matches_individual_paths_and_missing_stays_missing():
    n=native();s=scales(n);m=dict(status='converged',family='M1',theta=[.5,1.,-1.,.7],scales=s)
    p=point_predictions(n,m);expected=[]
    for g in n.groups:
        ids=[i for i,j in enumerate(n.valid_indices) if (n.rows[j]['noise_level'],n.rows[j]['label'])==g]
        expected.append(np.average(p[ids],weights=n.weights[n.valid_indices[ids]]))
    np.testing.assert_allclose(means(n,m),expected,rtol=0,atol=1e-12)
    assert len(p)==18 and len(n.rows)==19


def test_nested_zero_latency_coefficient_reproduces_geometry_control():
    n=native();m=dict(status='converged',family='M0',theta=[.5,1.,.7],scales=scales(n))
    other=dict(m,family='M1',theta=[.5,1.,0.,.7])
    np.testing.assert_array_equal(point_predictions(n,m),point_predictions(n,other))


def test_feature_scales_depend_only_on_supplied_TRAIN_paths():
    n=native();before=scales(n);held=copy.deepcopy(n.rows);held[0]['L_s']=1000.
    assert scales(n)==before
    assert scales(make_native(held,3))!=before


def test_later_native_time_reduces_confidence_and_never_leaves_bounds():
    n=native();m=dict(status='converged',family='M1',theta=[0.,0.,-1.,0.],scales=scales(n))
    p=point_predictions(n,m);assert np.all(np.diff(p)<0) and np.all((p>0)&(p<100))


def test_invalid_model_or_failed_inner_fit_cannot_be_scored_or_selected():
    with pytest.raises(ValueError):means(native(),dict(status='failed'))
    assert select(dict(M0=[.2]*3,M1=[.1995]*3))=='M0'
    assert select(dict(M0=[.2]*3,M1=[.19]*3))=='M1'
    assert select(dict(M0=[.2]*3,M1=[.1,np.nan,.1]))=='old_gap'
