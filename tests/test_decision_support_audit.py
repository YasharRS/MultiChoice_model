import json
import pytest
from tools.audit_decision_readout_support import support


def test_availability_gate_mass_is_distinct_from_free_neural_latency():
    rows=[dict(source_id='a',noise_level=.7,choice=0,L_s=t,gap_hz=g,tie=False,timeout=False)
          for t,g in [(.75,5.1),(.75,8.),(.9,5.2)]]
    rows.append(dict(source_id='b',noise_level=.7,choice=-1,L_s=None,gap_hz=None,tie=False,timeout=True))
    r=support(rows,.75,5.)
    json.dumps(r,allow_nan=False)
    assert r['native_paths']==4 and r['unique_choices']==3 and r['at_gate_count']==2
    assert r['at_gate_fraction']==pytest.approx(2/3)
    assert r['fraction_within_half_hz_of_dominance_margin']==pytest.approx(2/3)
    assert r['images_with_constant_native_latency']==0
    assert support(rows,.75)['fraction_within_half_hz_of_dominance_margin'] is None


def test_an_unresolved_trial_cannot_supply_a_time_or_confidence_measurement():
    row=dict(source_id='b',noise_level=.7,choice=-1,L_s=None,gap_hz=None,tie=True,timeout=False)
    assert support([row],.75)['at_gate_fraction'] is None
    bad=dict(row,choice=0,L_s=.2,gap_hz=10.)
    with pytest.raises(ValueError,match='clock/gap'):support([bad],.75)
