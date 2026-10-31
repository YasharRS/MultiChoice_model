import numpy as np
from tools.audit_causal_native_transfer import leader,summarize


def test_rate_leader_never_invents_a_winner_for_zero_or_tied_evidence():
    np.testing.assert_array_equal(leader([[0,0,0],[2,2,0],[0,3,1]]),[-1,-1,1])


def test_transfer_loss_separates_wrong_attractor_and_missing_readout_with_ties_in_denominators():
    rows=[dict(label=0,input_choice=0,legacy_choice=1,end_of_input_rate_leader=1),
          dict(label=0,input_choice=0,legacy_choice=-1,end_of_input_rate_leader=0,legacy_tie=True),
          dict(label=1,input_choice=0,legacy_choice=1,end_of_input_rate_leader=1),
          dict(label=1,input_choice=1,legacy_choice=-1,end_of_input_rate_leader=-1,legacy_timeout=True)]
    s=summarize(rows,2)
    assert s['input_correct_native_wrong']==1 and s['input_correct_native_unanswered']==2
    assert s['input_correct_end_rate_correct_but_legacy_wrong']==1 and s['input_wrong_native_correct']==1
    assert s['ties']==1 and s['timeouts']==1 and s['unanswered']==2
    assert s['legacy_confusion']==[[0,1,1,0],[0,1,0,1]]
    assert s['legacy_decision_accuracy']==.25 and s['input_integral_accuracy']==.75
    assert s['input_rank_summary']['recall']==[1.,.5]
    assert s['input_rank_summary']['response_frequencies']==[.75,.25,0.]
    assert s['end_rate_rank_summary']['response_frequencies']==[.25,.5,.25]
