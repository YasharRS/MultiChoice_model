"""The gain control cannot silently change its head or fabricate neural times."""
from copy import deepcopy
import json
import numpy as np
import pytest
from tools.review_drive_matched_native_choices import require_gain_only,check_bank,neural_diagnostic


def settings():
    old=dict(id='drive-time-source_0__drive_time',evidence_case='source_0__drive_time',
             gain=16.,contrast=1.,window_ms=1000.,mapping_sha256='frozen-head',
             circuit=dict(w_plus=1.6,inhibition_scale=1.,tau_nmda_ms=100.))
    new=deepcopy(old);new.update(id='drive-matched-source_0__drive_time',gain=1.4)
    return new,old


def test_one_explicit_positive_gain_changes_and_the_original_is_immutable():
    new,old=settings();before=deepcopy(old)
    require_gain_only(new,old)
    assert old==before
    for gain in (0.,-1.,float('nan'),float('inf')):
        changed=deepcopy(new);changed['gain']=gain
        with pytest.raises(ValueError,match='positive gain'):require_gain_only(changed,old)


@pytest.mark.parametrize('field,value', [('mapping_sha256','other-head'),('window_ms',500.),
    ('contrast',2.),('evidence_case','subject_0__drive_time'),('circuit',dict(w_plus=1.7))])
def test_a_different_head_clock_contrast_or_circuit_is_not_a_gain_control(field,value):
    new,old=settings();new[field]=value
    with pytest.raises(ValueError,match='Only gain'):require_gain_only(new,old)


def test_hidden_extra_setting_is_rejected():
    new,old=settings();new['normalize_each_image']=True
    with pytest.raises(ValueError,match='Only gain'):require_gain_only(new,old)


def test_incomplete_bank_is_rejected_before_any_native_endpoint_access(tmp_path):
    p=tmp_path/'comparison.json'
    p.write_text(json.dumps(dict(schema='drive_matched_native_TRAIN_gain_control_bank_v1',status='incomplete_or_invalid')))
    with pytest.raises(ValueError,match='independently verified'):check_bank(p,{}, {},{})


def fixture():
    samples=[dict(label=c,noise_level=.68) for c in (0,0,1,1,2)]
    counts=np.asarray([[20.,0,0],[10.,0,0],[0,10.,0],[0,10.,0],[0,0,10.]])
    rows=[dict(index=i,choice=c,tie=False,timeout=False,L_s=t,gap_hz=gap)
          for i,c,t,gap in [(0,0,.2,4.),(1,0,.6,8.),(2,1,1.,12.),(3,-1,float('nan'),float('nan')),(4,-1,float('nan'),float('nan'))]]
    rows[3]['tie']=True;rows[4]['timeout']=True
    return rows,counts,samples


def test_tie_timeout_latencies_are_missing_not_imputed_and_conditions_are_balanced():
    rows,counts,samples=fixture();r=neural_diagnostic(rows,counts,samples)
    assert r['actual_unique_paths']==3
    assert r['class_noise_balanced_mean_neural_L_s']==pytest.approx((1./3+1.)/2)
    assert r['neural_time_is_not_human_DT_RT'] and r['missing_decisions_not_imputed']
    assert {g['label'] for g in r['groups']}=={0,1}


def test_common_unique_subset_and_empty_subset_never_fill_missing_times():
    rows,counts,samples=fixture()
    r=neural_diagnostic(rows,counts,samples,{0})
    assert r['actual_unique_paths']==1 and r['class_noise_balanced_mean_neural_L_s']==.2
    r=neural_diagnostic(rows,counts,samples,set())
    assert r['actual_unique_paths']==0 and r['class_noise_balanced_mean_neural_L_s'] is None
    assert r['class_noise_balanced_mean_gap_hz'] is None


def test_invalid_unique_measurement_or_duplicate_path_cannot_be_scored():
    rows,counts,samples=fixture();rows[0]['L_s']=float('nan')
    with pytest.raises(ValueError,match='Finite actual'):neural_diagnostic(rows,counts,samples)
    rows,counts,samples=fixture()
    with pytest.raises(ValueError,match='Duplicate'):neural_diagnostic(rows+[rows[0]],counts,samples)
