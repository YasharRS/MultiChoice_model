from copy import deepcopy
import time
import numpy as np
import pytest
from behavioral.research.current_R10_fit import evaluate_fold
from behavioral.research.current_R10_fit import split
from tools.fit_current_R10_human import allowances
from tools.summarize_staged_pooled_fit import replay_case
from tests.test_staged_human_fit import setup


def test_fixed_model_observer_uses_original_training_only_and_saves_both_families(tmp_path):
    human,context,points=setup();fold=dict(context,fold=0)
    native=[dict(r,candidate=r['setting']['id']) for r in points['staged-wp155']]
    first=evaluate_fold(human,native,fold,'source',3,tmp_path/'first',
        deadline=time.monotonic()+20,limits=dict(histogram=5.,parametric=5.))
    changed=deepcopy(human)
    for r in changed:
        if r['source_id'] in context['validation_ids']:
            r.update(choice_vision=(r['choice_vision']+1)%3,decision_time_s=2.,reaction_time_s=3.,confidence_0_100=99.)
    second=evaluate_fold(changed,native,fold,'source',3,tmp_path/'second',
        deadline=time.monotonic()+20,limits=dict(histogram=5.,parametric=5.))
    assert first['status']==second['status']=='complete'
    assert len(first['calibrations'])==2 and not first['model_selection_performed']
    for a,b in zip(first['calibrations'],second['calibrations']):
        np.testing.assert_array_equal(a['calibration']['theta'],b['calibration']['theta'])
        assert a['calibration']['confidence']==b['calibration']['confidence']
        assert a['validation']!=b['validation']
    assert (tmp_path/'first/histogram.json').is_file() and (tmp_path/'first/parametric.json').is_file()
    train,held,nf,nv=split(human,native,fold,'source')
    for case in first['calibrations']:
        proof=replay_case(train,held,nf,nv,case,3)
        assert proof['max_absolute_mean_error']<1e-9
        changed_case=deepcopy(case);changed_case['validation']['curves'][0]['model']['C']+=1.
        with pytest.raises(AssertionError):replay_case(train,held,nf,nv,changed_case,3)


def test_full_R10_fits_carry_remaining_local_costs_and_bound_all_twenty_attempts():
    prior=dict(status='complete',independent_arithmetic_review={'status':'verified'},
        retained_local_fit_seconds={'3class':210.46866509999745,'4class':223.53553270002885})
    remaining,limits,reserved=allowances(prior)
    assert reserved=={'3class':195.,'4class':215.}
    assert reserved['3class']<remaining['3class'] and reserved['4class']<remaining['4class']
