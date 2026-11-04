import numpy as np
from tools.prepare_v30_cached_readouts import canonical
from tools.review_v30_cached_readouts import decode_one
from behavioral.research.case_locked_readout import apply_policy
from decision.readout import causal_rates
from decision.extended import ExtendedCircuit


def policy(threshold=20.,gate=.25):
    return dict(rule='gated_sustained_same_winner',threshold_hz=threshold,margin_hz=0.,dwell_ms=50.,gate_fraction=gate)


def test_scalar_replica_gate_and_dwell_have_correct_physical_end_time():
    counts=np.zeros((3,30000),dtype=np.uint16);counts[0,500:]=1
    clock=np.arange(30000)*.1
    a=decode_one(counts,clock,policy())
    assert a['choice']==0 and a['L_s']==.3 and not a['tie'] and not a['timeout']
    produced=apply_policy(causal_rates(counts[None]),clock,policy(),window_ms=1000.)
    assert produced['choice'][0]==a['choice']
    assert produced['neural_latency_ms'][0]/1000.==a['L_s']
    assert produced['confidence_rate_gap_hz'][0]==a['gap_hz']
    changed=counts.copy();changed[:,4000:]=0
    assert decode_one(changed,clock,policy())==a


def test_zero_equal_and_strict_threshold_are_not_fabricated_decisions():
    clock=np.arange(30000)*.1;counts=np.zeros((3,30000),dtype=np.uint16)
    assert decode_one(counts,clock,policy())==dict(choice=-1,tie=False,timeout=True,L_s=None,gap_hz=None)
    counts[:]=1
    assert decode_one(counts,clock,policy())['choice']==-1
    counts[:]=0;counts[0]=np.tile(np.r_[np.ones(240,dtype=np.uint16),np.zeros(260,dtype=np.uint16)],60)
    assert decode_one(counts,clock,policy())['choice']==-1
    assert decode_one(counts,clock,policy(15.))['choice']==0


def test_reference_canonicalization_ignores_only_metadata_ids_and_unit_nmda_scale():
    a=dict(id='old',gain=16.,contrast=.25,window_ms=1000.,evidence_case='coupling_positive',mapping_sha256='frozen',circuit=ExtendedCircuit().to_dict())
    b=dict(a,id='renamed',circuit=dict(a['circuit'],nmda_conductance_scale=1.))
    assert canonical(a)==canonical(b)
    assert canonical(dict(a,contrast=.5))!=canonical(b)
