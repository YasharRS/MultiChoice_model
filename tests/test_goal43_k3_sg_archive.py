from copy import deepcopy

from tools.audit_goal43_k3_sg_archive import CONTROLS, SG, guards


def summary(wrong, difficulty, dog_error):
    score = dict(wrong_alternative=wrong, difficulty=difficulty)
    return dict(pooled=score, folds=[dict(score) for _ in range(3)],
                easy={level:dict(score) for level in ("0.68", "0.74")},
                focal=dict(**score, dog_absolute_error=dog_error))


def test_sg_requires_every_original_comparator_and_protection():
    scores = {arm:summary(.09, .03, .02) for arm in CONTROLS}
    scores[SG] = summary(.08, .02, .01)
    assert all(guards(scores, .05).values())
    assert not guards(scores, .052)["paired_shuffle_tail_at_most_05"]

    one_fold_regresses = deepcopy(scores)
    one_fold_regresses["t11_sensory_Hz"]["folds"][1]["wrong_alternative"] = .07
    assert not guards(one_fold_regresses, .01)["pooled_and_all_folds_rivals_improve"]

    easy_regresses = deepcopy(scores)
    easy_regresses["class_noise"]["easy"]["0.74"]["difficulty"] = .01
    assert not guards(easy_regresses, .01)["easy_difficulty_and_rivals_nonworse"]

    focal_regresses = deepcopy(scores)
    focal_regresses["raw_Conv3"]["focal"]["dog_absolute_error"] = .005
    assert not guards(focal_regresses, .01)["cow92_rival_brier_and_dog_error_improve"]
