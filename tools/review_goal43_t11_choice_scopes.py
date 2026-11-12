"""Review protected t11 recurrence attribution at the original easier noise levels."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.special import rel_entr

from tools import score_goal43_t11_recurrence as scorer
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


SCOPES = {"all": (.68, .74, .80, .86, .92), "easy": (.68, .74),
          "noise68": (.68,), "noise74": (.74,)}
ARMS = (*scorer.ARMS, "no_image")
METRICS = ("choice_jsd", "accuracy_mae", "max_response_bias", "tie_fraction", "timeout_fraction")


def choice_metrics(human, model, labels):
    mean = (human + model) / 2
    idx = np.arange(len(labels))
    return dict(
        choice_jsd=float((rel_entr(human, mean) + rel_entr(model, mean)).sum(axis=1).mean() / (2 * np.log(2))),
        accuracy_mae=float(np.abs(human[idx, labels] - model[idx, labels]).mean()),
        max_response_bias=float(np.abs((human - model).mean(axis=0)[:3]).max()),
        tie_fraction=float(model[:, 3].mean()),
        timeout_fraction=float(model[:, 4].mean()),
    )


def summaries(value):
    cells = value["cells"]
    require([(row["noise"], row["label"]) for row in cells]
            == [(noise, k) for noise in SCOPES["all"] for k in range(3)],
            "Original source_0 class/noise order differs")
    labels = np.array([row["label"] for row in cells], dtype=np.int64)
    noise = np.array([row["noise"] for row in cells])
    human = np.asarray(value["human"], dtype=np.float64)
    matrices = {arm: np.asarray(value["matrices"][arm], dtype=np.float64) for arm in ARMS}
    for matrix in (human, *matrices.values()):
        require(matrix.shape == (15, 5) and np.isfinite(matrix).all() and (matrix >= 0).all(),
                "Invalid original aggregate response shares")
        np.testing.assert_allclose(matrix.sum(axis=1), 1., atol=1e-12, rtol=0.)
    output = {}
    for name, levels in SCOPES.items():
        keep = np.isin(noise, levels)
        scores = {arm: choice_metrics(human[keep], matrix[keep], labels[keep]) for arm, matrix in matrices.items()}
        output[name] = dict(
            levels=list(levels), cells=int(keep.sum()), scores=scores,
            OFF_minus_ON={policy: {key: scores[f"{policy}_OFF"][key] - scores[f"{policy}_ON"][key]
                                   for key in METRICS} for policy in ("fixed", "accumulated")},
        )
    for arm, score in output["all"]["scores"].items():
        np.testing.assert_allclose([score[key] for key in METRICS],
                                   [value["scores"][arm][key] for key in METRICS], atol=1e-12, rtol=0.)
    return output


def review(source, digest, output):
    source = scorer.own.fixed(source, digest)
    value = read(checked(source))
    require(value["schema"] == scorer.SCHEMA and value["status"] == "verified_ownTRAIN_mechanism_choice_comparison"
            and value["stimuli"] == 420 and value["observations"] == 8400 and not value["held_outcomes_opened"]
            and not value["human_fit_accepted"] and value["fits"] == 0,
            "Expected one verified exact ownTRAIN R0 score")
    checked(value["verified_bank"])
    checked(value["pretarget"])
    return save_new(scorer.fresh(output), dict(
        schema="goal43_t11_recurrence_choice_scope_review_v1", status="verified_original_choice_scope_recount",
        original_comparison=source, source=bind(__file__), scopes=summaries(value),
        original_margins=value["original_margins"],
        matched_source_intervals=value["paired_OFF_minus_ON_source_intervals_95"],
        cow92_dog={arm: value["scores"][arm]["focal_cow92_dog"] for arm in scorer.ARMS},
        new_native_paths=0, human_trial_rows_opened=False, held_outcomes_opened=False,
        human_fit_accepted=False, recorded_at=now(),
    ))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for arg in ("source", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--digest", required=True)
    print(review(**vars(parser.parse_args())))
