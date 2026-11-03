from itertools import combinations
import numpy as np
import pytest
from tools.audit_ownTRAIN_native_variability import pair_disagreement,balanced,raw_counts,is_native_excluded


def test_pair_probability_matches_actual_without_replacement_pairs():
    observations=[0,0,0,1,1,2]
    pairs=list(combinations(observations,2));expected=sum(a!=b for a,b in pairs)/len(pairs)
    assert pair_disagreement([[3,2,1,0,0]])[0]==pytest.approx(expected)
    assert pair_disagreement([[3,0,0,0,0]])[0]==0
    assert pair_disagreement([[1,1,1,0,0]])[0]==1


@pytest.mark.parametrize('counts',([[1,0]],[[1.5,1.5]],[[-1,4]],[[float('nan'),3]]))
def test_no_missing_or_fractional_response_pairs_are_invented(counts):
    with pytest.raises(ValueError):pair_disagreement(counts)


def test_group_balance_does_not_weight_overrepresented_source_groups_more():
    samples=[dict(noise_level=n,label=k) for n in (.68,.74,.8,.86,.92) for k in range(3)]
    samples.append(dict(samples[0]));values=np.r_[1.,np.zeros(14),1.]
    assert balanced(values,list(range(16)),samples,3)==pytest.approx(1/15)
    with pytest.raises(ValueError):balanced(values[:14],list(range(14)),samples,3)


def test_raw_integer_recount_keeps_invalid_choices_missing_and_rejects_repeated_people():
    samples=[dict(source_id='a',noise_level=.68,label=0)]
    base=dict(source_id='a',noise_level=.68,true_label_vision=0)
    rows=[dict(base,subject_id='s0',choice_vision=0),dict(base,subject_id='s1',choice_vision=1),
          dict(base,subject_id='s2',choice_vision=None,valid_choice=False)]
    np.testing.assert_array_equal(raw_counts(rows,samples,3),[[1,1,0]])
    with pytest.raises(ValueError,match='Distinct people'):raw_counts(rows+[rows[0]],samples,3)


def test_common_initial_and_owned_exclusions_remain_unscored():
    assert is_native_excluded(dict(status='ineligible_native_controls',v29_objective=None))
    assert is_native_excluded(dict(status='ineligible_native_controls',owned_native_view=dict(readout_eligible=False)))
    with pytest.raises(ValueError):is_native_excluded(dict(status='ineligible_native_controls',owned_native_view=dict(readout_eligible=True)))
