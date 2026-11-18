from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools import export_shared_K3_connector_native_input as e
from behavioral.research.roshan_native_protocol import make_protocol


def protocol(**kw):
    return make_protocol(positive_control="preferred_240_hz_rivals_40_hz",**kw)


def test_fixed_shared_head_relu_contrast_before_working_scaling():
    phi=np.zeros((2,30,4));phi[:,:,0]=1
    head=np.array([[1.,2.,-3.],[0.,0.,0.],[0.,0.,0.],[0.,0.,0.]])
    result=e.evidence_from_head(phi,head,.25)
    expected=.25*np.array([1.,2.,0.])+.75
    assert np.array_equal(result,np.broadcast_to(expected,(2,30,3)))
    assert not np.array_equal(result,result*np.exp([0,.05,-.05]))


def test_zero_input_exact_zero_without_offset():
    phi=np.zeros((2,30,4));head=np.arange(12,dtype=float).reshape(4,3)-5
    assert np.array_equal(e.evidence_from_head(phi,head,.25),np.zeros((2,30,3)))


@pytest.mark.parametrize("mutation",["float32","nonfinite","wrong_bins","different_contrast"])
def test_feature_domain_fail_closed(mutation):
    phi=np.ones((2,30,4));head=np.ones((4,3));contrast=.25
    if mutation=="float32":phi=phi.astype(np.float32)
    if mutation=="nonfinite":head[0,0]=np.nan
    if mutation=="wrong_bins":phi=phi[:,:29]
    if mutation=="different_contrast":contrast=.5
    with pytest.raises(ValueError):e.evidence_from_head(phi,head,contrast)


def test_scheduled_probability_includes_exact_dose_and_scaling_once():
    candidate=np.ones((2,30,3))
    d=e.scheduled_domain(candidate,600.,protocol(),[0.,.05,-.05])
    widths=np.diff(e.bin_ticks(.1,1000.))/np.diff(e.bin_ticks(.1,500.))
    expected=600.*np.exp(.05)*widths.max()
    assert d["maximum_scheduled_rate_Hz"]==expected
    assert d["maximum_dt_times_rate"]==expected*.1/1000
    assert d["maximum_dt_times_rate"]>600.*np.exp(.05)*.1/1000
    assert d["nominal_controls_dose_compensated"] is False
    assert d["working_scaling_application_count_in_this_check"]==1


@pytest.mark.parametrize("mutation",["negative","nonfinite","saturated_probability","wrong_scale","wrong_dt","wrong_event_scale","keep_rate","wrong_threshold"])
def test_schedule_domain_rejects_changed_or_invalid_input(mutation):
    candidate=np.ones((2,30,3));gain=600.;p=protocol();u=[0.,.05,-.05];kw={}
    if mutation=="negative":candidate[0,0,0]=-1
    if mutation=="nonfinite":candidate[0,0,0]=np.nan
    if mutation=="saturated_probability":gain=10000.
    if mutation=="wrong_scale":u=[0.,0.,0.]
    if mutation=="wrong_dt":kw["dt_ms"]=.2
    if mutation=="wrong_event_scale":kw["sensory_event_scale"]=2.
    if mutation=="keep_rate":p=protocol(rate_dose="keep_rate")
    if mutation=="wrong_threshold":p=protocol(threshold_hz=20.)
    with pytest.raises(ValueError):e.scheduled_domain(candidate,gain,p,u,**kw)


def review_fixture(tmp_path):
    d=tmp_path/"diagnostic.json";d.write_text("{}")
    w=tmp_path/"direction.json";w.write_text("[]")
    dp,wp=e.pin(d),e.pin(w)
    return dict(schema="independent_shared_K3_saved_direction_review_v1",status="PASS",diagnostic=dp,direction=wp),dp,wp


def test_independent_exact_diagnostic_and_direction_receipt(tmp_path):
    r,dp,wp=review_fixture(tmp_path)
    assert e.reviewed_direction(r,dp,wp) is None


@pytest.mark.parametrize("mutation",["wrong_schema","failed","missing_direction","wrong_direction_SHA","wrong_path","accepted"])
def test_independent_review_is_not_a_metadata_only_PASS_flag(tmp_path,mutation):
    r,dp,wp=review_fixture(tmp_path)
    if mutation=="wrong_schema":r["schema"]="some_PASS_review"
    if mutation=="failed":r["status"]="FAIL"
    if mutation=="missing_direction":r.pop("direction")
    if mutation=="wrong_direction_SHA":r["direction"]={**wp,"sha256":"0"*64}
    if mutation=="wrong_path":r["direction"]={**wp,"path":str(tmp_path/"foreign.json")}
    if mutation=="accepted":r["accepted"]=True
    with pytest.raises(ValueError):e.reviewed_direction(r,dp,wp)


def test_immutable_bytes_preserve_exact_technical_tensor(tmp_path):
    payload=b"original technical tensor bytes"
    p=tmp_path/"original.npz"
    result=e.save_bytes(p,payload)
    assert p.read_bytes()==payload and result["sha256"]==e.digest(payload)
    with pytest.raises(FileExistsError):e.save_bytes(p,b"changed")
