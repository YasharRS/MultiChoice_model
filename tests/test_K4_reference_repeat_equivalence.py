from copy import deepcopy
import pytest
from tools.review_K4_reference_repeat_equivalence import selected_outcomes,semantic_setting,FLOAT_ABS_TOL
from decision.extended import ExtendedCircuit
from decision.synaptic_precision import SynapticCircuit


def test_fixed_float_tolerance_never_hides_discrete_outcome_or_missing_decision():
    a=dict(choice=1,tie=False,timeout=False,L_s=.25,gap_hz=12.)
    assert selected_outcomes(a,deepcopy(a))=={'L_s':0.,'gap_hz':0.}
    for field in ('L_s','gap_hz'):
        b=deepcopy(a);b[field]+=FLOAT_ABS_TOL*.5
        assert selected_outcomes(a,b)[field]>0
        b[field]=a[field]+FLOAT_ABS_TOL*2
        with pytest.raises(ValueError,match='fixed1e-8'):selected_outcomes(a,b)
    for field,value in [('choice',2),('tie',True),('timeout',True),('L_s',None),('gap_hz',float('nan'))]:
        b=deepcopy(a);b[field]=value
        with pytest.raises(ValueError):selected_outcomes(a,b)


def test_omissions_remain_none_and_are_not_replaced_by_numeric_predictions():
    a=dict(choice=-1,tie=False,timeout=True,L_s=None,gap_hz=None)
    assert selected_outcomes(a,deepcopy(a))=={'L_s':0.,'gap_hz':0.}
    with pytest.raises(ValueError):selected_outcomes(a,dict(a,L_s=0.))


def test_only_harmless_setting_id_and_explicit_default_extensions_normalize():
    original=dict(id='original',gain=8.,contrast=1.,window_ms=1000.,evidence_case='causal-kernel',
        mapping_sha256='head',circuit=ExtendedCircuit().to_dict())
    extended=dict(original,id='current',circuit=SynapticCircuit().to_dict())
    assert semantic_setting(original)==semantic_setting(extended)
    changed=deepcopy(extended);changed['circuit']['sensory_event_scale']=1.5
    assert semantic_setting(original)!=semantic_setting(changed)
    for n,v in [('mapping_sha256','another'),('gain',16.),('window_ms',500.)]:
        assert semantic_setting(original)!=semantic_setting(dict(extended,**{n:v}))
    with pytest.raises(ValueError):semantic_setting(dict(original,normalization='perimage'))
