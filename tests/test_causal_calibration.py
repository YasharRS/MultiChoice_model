import numpy as np
import pytest
from bridge.causal_calibration import class_scales,calibrate,clean_scale,CausalCalibratedEvidenceModel
from bridge.augmented_evidence import drive


def rows():
    return [dict(split='train_augmented',label=c,noise_level=noise,source_id=str(c)) for c in range(3) for noise in (0.,.8)]


def test_identity_calibration_reproduces_existing_drive_exactly_and_zero_stays_zero():
    raw=np.random.default_rng(0).normal(size=(6,30,3))
    for mode in ('instant','signed_integrated'):
        gains,_=class_scales(drive(raw,mode),rows(),0.)
        np.testing.assert_array_equal(calibrate(raw,mode,gains,0.),drive(raw,mode))
        assert not calibrate(np.zeros_like(raw),mode,gains,2.).any()


def test_class_normalization_is_fixed_train_statistics_not_per_image_or_per_noise_normalization():
    e=np.ones((6,30,3))*np.array([1.,2.,4.]);g,rms=class_scales(e,rows(),1.)
    np.testing.assert_allclose(rms,[1,2,4]);np.testing.assert_allclose(g,[2,1,.5])
    a=np.ones((2,30,3));a[1]*=3
    out=calibrate(a,'instant',g,1.)
    np.testing.assert_allclose(out[1],3*out[0])
    with pytest.raises(ValueError):class_scales(e,[dict(r,split='test_noisy') for r in rows()],1.)
    with pytest.raises(ValueError):class_scales(e*np.array([1,0,1]),rows(),1.)


def test_changing_future_bins_cannot_change_prior_evidence_even_with_memory_and_ramp():
    rng=np.random.default_rng(0);a=rng.normal(size=(2,30,3));b=a.copy();b[:,15:]+=100
    for mode in ('instant','signed_integrated'):
        np.testing.assert_array_equal(calibrate(a,mode,np.array([2,1,.5]),2.)[:,:15],calibrate(b,mode,np.array([2,1,.5]),2.)[:,:15])


@pytest.mark.parametrize('representation,temporal',[('global_sum',True),('regional_sum',True),('regional_sum',False)])
def test_saved_mapping_preserves_weights_classes_and_sparse_dense_equivalence(tmp_path,representation,temporal):
    from scipy.sparse import csr_matrix
    rng=np.random.default_rng(0);f=3600 if representation=='regional_sum' else 400
    x=rng.integers(0,3,size=(6,30,400,*((3,3) if f==3600 else ())));flat=x.reshape(6,30,f)
    w=rng.normal(size=(30,3,f) if temporal else (3,f));r=np.ones((30,f) if temporal else f)
    raw=np.einsum('ntf,tkf->ntk',flat,w) if temporal else np.einsum('ntf,kf->ntk',flat,w)
    g,_=class_scales(drive(raw,'signed_integrated'),rows(),.5)
    e=calibrate(raw,'signed_integrated',g,1.)
    model=CausalCalibratedEvidenceModel(('cow','dog','horse'),representation,temporal,w,r,g,clean_scale(e,rows()),dict(drive_mode='signed_integrated',time_power=1.,class_rms_beta=.5),1.)
    path=tmp_path/'model.npz';model.save(path);loaded=CausalCalibratedEvidenceModel.load(path)
    np.testing.assert_array_equal(loaded.weights,w)
    np.testing.assert_allclose(loaded.transform(x),e,atol=1e-11)
    data=dict(matrices=dict(times=csr_matrix(flat.reshape(-1,f))))
    np.testing.assert_allclose(loaded.sparse_transform(data,np.arange(6)),e,atol=1e-11)
    assert loaded.classes==('cow','dog','horse')
