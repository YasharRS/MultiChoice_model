"""A gate is a readout view, not another measured six-dimensional circuit."""
import copy
import pytest
from behavioral.research.profiled_search import profile_cases
from decision.extended import ExtendedCircuit


def fixture():
    cases=[]
    for physical in ('sobol-00','sobol-01'):
        for gate in (0,.25,.5,.75,1):
            cases.append(dict(setting=dict(id=physical+str(gate),physical_candidate_id=physical,
                readout_gate_fraction=gate,circuit=ExtendedCircuit().to_dict(),gain=8,contrast=1,window_ms=1000,
                evidence_case='fixed',mapping_sha256='fixed'),threshold_hz=25,confidence='parametric',
                status='coarse_only',aggregate=dict(total=1-gate/2),folds=[dict(validation={}) for _ in range(10)]))
    return dict(status='complete',calibration_status='coarse_only',cases=cases)


def test_each_physical_circuit_contributes_one_profiled_observation_without_new_trials():
    source=fixture();original=copy.deepcopy(source);r=profile_cases(source)
    assert source==original and len(r['cases'])==2 and r['new_neural_simulations']==0
    assert [c['setting']['id'] for c in r['cases']]==['sobol-00','sobol-01']
    assert all(c['setting']['readout_gate_fraction']==1 for c in r['cases'])
    assert r['views_are_not_independent_repetitions'] and not r['final_model_fit_claimed']


def test_incomplete_fit_and_circuit_changes_cannot_supply_a_profiled_objective():
    r=fixture();r['cases'][0]['folds'].pop()
    with pytest.raises(ValueError,match='ten'):profile_cases(r)
    r=fixture();r['cases'][0]['setting']['circuit']['w_plus']=1.7
    with pytest.raises(ValueError,match='conflicting'):profile_cases(r)
    r=fixture();r['cases'][0]['setting']['readout_gate_fraction']=.3
    with pytest.raises(ValueError,match='prespecified'):profile_cases(r)


def test_intrinsic_gain_is_compared_to_default_circuit_with_the_same_readout_family():
    from tools.fit_intrinsic_humans import reference_candidate
    prior=dict(original=dict(setting=dict(id='original-circuit')),selected=dict(setting=dict(
        id='original-circuit-gate075',physical_candidate_id='original-circuit',
        circuit=ExtendedCircuit().to_dict(),readout_gate_fraction=.75)))
    assert reference_candidate(prior)==prior['original']
    assert reference_candidate(prior,True)==prior['selected']
    prior['selected']['setting']['circuit']['w_plus']=1.7
    with pytest.raises(ValueError,match='recurrent dynamics'):reference_candidate(prior,True)
    prior['selected']['setting']['physical_candidate_id']='sobol-00'
    with pytest.raises(ValueError,match='original Wang'):reference_candidate(prior,True)
