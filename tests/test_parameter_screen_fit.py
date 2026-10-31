from copy import deepcopy
import pytest
from tools.fit_parameter_screen_humans import summarize,shared_readout_shortlist,METRICS
from decision.extended import ExtendedCircuit


def case(name,loss,circuit):
    scores={key:loss for key in METRICS}
    return dict(status='converged',setting=dict(id=name,physical_candidate_id=name,circuit=circuit.to_dict()),
        aggregate=scores,folds=[dict(grouping=kind,fold=i,status='converged',validation=dict(scores))
                              for kind in ('source','subject') for i in range(5)])


def test_an_improved_internal_parameter_fit_cannot_be_promoted_to_full_acceptance():
    a=case('paired-original',.2,ExtendedCircuit());b=case('nmda-fast',.1,ExtendedCircuit(tau_nmda_ms=75.))
    v=summarize([a,b],{key:.15 for key in METRICS})
    assert v['status']=='complete' and all(v['within_unchanged_human_bands'].values())
    assert all(x<0 for x in v['delta_candidate_minus_original'].values())
    assert v['changed_circuit']=={'tau_nmda_ms':[100.,75.]}
    assert not v['full_human_fit_acceptance_met'] and not v['goal_achieved']


def test_duplicate_folds_or_invented_aggregate_cannot_enter_parameter_selection():
    a=case('paired-original',.2,ExtendedCircuit())
    bad=deepcopy(a);bad['folds'][9]=deepcopy(bad['folds'][0])
    with pytest.raises(ValueError,match='distinct'):summarize([bad],{})
    bad=deepcopy(a);bad['aggregate']['total']=.1
    with pytest.raises(ValueError,match='retained fold'):summarize([bad],{})
    bad=deepcopy(a);bad['folds'][0]['status']='timeout'
    assert summarize([bad],{})['status']=='incomplete_or_invalid_parameter_contrast'


def test_intrinsic_comparison_cannot_cherry_pick_different_availability_gates():
    cases=[]
    for name,losses in [('paired-original',(.1,.3,.2)),('alternate',(.5,.1,.2))]:
        for g,loss in zip((0.,.5,.75),losses):
            cases.append(dict(status='coarse_only',setting=dict(id=name+str(g),physical_candidate_id=name,
                readout_gate_fraction=g,readout_margin_hz=5.),threshold_hz=25.,confidence='parametric',aggregate={'total':loss}))
    short=shared_readout_shortlist({'cases':cases})
    assert short['shared_gate_selection']['gate_fraction']==.5
    assert len(short['nominees'])==2 and {c['setting']['readout_gate_fraction'] for c in short['nominees']}=={.5}


def test_intrinsic_effect_cannot_hide_different_thresholds_between_circuits():
    cases=[]
    for name,losses in [('paired-original',(.1,.5)),('alternate',(.6,.2))]:
        for h,loss in zip((15.,25.),losses):
            cases.append(dict(status='coarse_only',setting=dict(id=name+str(h),physical_candidate_id=name,
                readout_gate_fraction=.5,readout_margin_hz=5.),threshold_hz=h,confidence='parametric',aggregate={'total':loss}))
    short=shared_readout_shortlist({'cases':cases})
    assert short['shared_gate_selection']['threshold_hz']==25.
    assert {c['threshold_hz'] for c in short['nominees']}=={25.}
