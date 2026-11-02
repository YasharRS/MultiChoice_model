import numpy as np
from tools.derive_lower_readout_views import project
from behavioral.research.case_locked_readout import apply_policy,row_metadata
from decision.readout import causal_rates
from tools.screen_native_link_late_gate import eligibility


def test_late_view_replays_original_spikes_and_never_backdates_dwell():
    old=dict(rule='gated_sustained_same_winner',threshold_hz=20.,margin_hz=0.,dwell_ms=50.,gate_fraction=0.)
    counts=np.zeros((20,4,30000),np.int16);counts[:,0,500:]=1;clock=np.arange(30000)*.1
    r=apply_policy(causal_rates(counts),clock,old,window_ms=1000.)
    row=dict(slot=0,choice=int(r['choice'][0]),tie=bool(r['tie'][0]),timeout=bool(r['timeout'][0]),
        L_s=float(r['neural_latency_ms'][0]/1000),gap_hz=float(r['confidence_rate_gap_hz'][0]),threshold_hz=20.,readout_gate_fraction=0.,**row_metadata(old))
    late=project(dict(pool_counts=counts,time_ms=clock),[row],old,dict(old,gate_fraction=1.))[0]
    assert late['choice']==row['choice']==0 and late['L_s']>=1.05 and late['L_s']>row['L_s']


def test_TRAIN_screen_requires_stable_choice_benefit_and_qualified_controls():
    humans=[];baseline=[];candidate=[]
    for label in range(4):
        for i in range(5):
            for noise in (.2,.8):
                source=f'{label}/{i}';humans.append(dict(source_id=source,subject_id='s0',noise_level=noise,true_label_vision=label,choice_vision=label,valid_choice=True))
                baseline.append(dict(source_id=source,noise_level=noise,label=label,choice=(label+1)%4,tie=False))
                candidate.append(dict(source_id=source,noise_level=noise,label=label,choice=label,tie=False))
    fold=dict(norms=dict(choice_jsd=.1),accuracy_margin=.1)
    fit=eligibility(humans,baseline,candidate,fold,True)
    assert fit['eligible'] and fit['blocks_ge5percent']==5
    assert not eligibility(humans,baseline,candidate,fold,False)['eligible']
    assert not eligibility(humans,candidate,candidate,fold,True)['eligible']
