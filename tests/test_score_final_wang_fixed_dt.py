import numpy as np

from tools import score_final_wang_fixed_dt as score


def test_mean_DT_scale_solves_bounded_absolute_errors():
    latency = np.array([1., 2., 5.])
    dt = np.array([1., 8., 15.])
    assert score.linear_scale(latency, dt) == 3.
    assert np.isclose(score.linear_scale(latency, dt * 100.), 10.)


def test_equal_blocks_and_reaction_time_independence():
    margins = dict(choice_jsd=.5, accuracy=.2, DT=.4, C=10.)
    errors = dict(choice_jsd=.5, accuracy_mae=.4, DT_mean_mae_s=.4, C_mean_mae=20.)
    a = score.loss(errors, margins)
    b = score.loss(dict(errors, RT_mean_mae_s=100000.), margins)
    assert a == b
    assert (a["J"], a["choice"], a["DT"], a["confidence"]) == (1.5, 1.5, 1., 2.)
    assert score.loss(dict(errors, DT_mean_mae_s=None), margins) is None


def test_reaction_time_cannot_enter_target_or_no_image():
    human = [dict(trial_id=str(i), subject_id="1", source_id="cow/1", noise_level=noise,
                  true_label_vision=0, choice_vision=0, decision_time_s=.4+i/20, confidence_0_100=60)
             for i, noise in enumerate((.68, .74, .80, .86, .92))]
    margins = dict(choice_jsd=.5, accuracy=.2, DT=.4, RT=1., C=10.)
    target = score.target_for(human, 1, margins)
    alternate = score.target_for([dict(r, reaction_time_s="irrelevant", valid_RT="irrelevant") for r in human],
                                 1, margins)
    assert set(target.means) == {"DT", "C"} == set(alternate.means)
    assert score.no_image(target, margins) == score.no_image(alternate, margins)
