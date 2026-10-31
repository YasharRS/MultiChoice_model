import pytest
from tools.prepare_coupling_ablation import candidates
from decision.extended import ExtendedCircuit


def test_every_contrast_preserves_the_original_full_circuit_and_reference():
    for task in ('3class','4class'):
        items=candidates(task)
        assert len(items)==5 and len({r['id'] for r in items})==5
        assert all(ExtendedCircuit.from_dict(r['circuit'])==ExtendedCircuit() for r in items)
        first=items[0]
        assert (first['gain'],first['contrast'],first['window_ms'],first['evidence_case'])==(8.,1.,1000.,'reference-global-temporal')


def test_k3_connector_effects_have_a_matched_gain_and_duration_comparator():
    rows=candidates('3class')
    at_reference=[r for r in rows if r['window_ms']==1000.]
    assert {r['evidence_case'] for r in at_reference}=={'reference-global-temporal','regional-shared','regional-temporal'}
    assert all(r['gain']==8. and r['contrast']==1. for r in at_reference)
    for name in ('reference-global-temporal','regional-temporal'):
        assert {r['window_ms'] for r in rows if r['evidence_case']==name}=={250.,1000.}


def test_k4_strength_and_duration_do_not_change_at_the_same_time():
    rows=candidates('4class')
    for r in rows:
        assert r['evidence_case']=='reference-global-temporal'
        assert r['gain']==8. or r['window_ms']==1000.
    assert {r['gain'] for r in rows}=={2.,8.,16.}
    assert {r['window_ms'] for r in rows}=={250.,500.,1000.}
    with pytest.raises(ValueError):candidates('2class')
