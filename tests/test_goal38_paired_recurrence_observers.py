"""Check fold isolation and preserve missing paired reports."""

import csv
from copy import deepcopy

import numpy as np
import pytest

from behavioral.research.pooled_observation import make_target
from behavioral.research.pooled_protocol import training_signature
from tools.fit_goal38_paired_recurrence_observers import (
    fold_targets, score_one, validate_decisions,
)


NORMS = dict(choice_jsd=.1, accuracy=.2, DT=.03, RT=.04, C=5.0)


def observed():
    return dict(
        trial_id="u1s1", task="3class", subject_id="u1", source_id="s1", noise_level=.68,
        true_label_vision=0, choice_vision=0, decision_time_s=.45, reaction_time_s=.7,
        confidence_0_100=70.0, valid_choice=True, valid_DT=True, valid_RT=True, valid_C=True,
    )


def test_fit_reads_only_original_training_groups(tmp_path):
    train = observed()
    held = dict(train, trial_id="u1s2", source_id="s2", confidence_0_100="not parsed")
    file = tmp_path / "trials.csv"
    with file.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(train))
        writer.writeheader()
        writer.writerows((train, held))
    spec = dict(train_ids=["s1"], validation_ids=["s2"], train_rows=1, validation_rows=1,
                train_signature=training_signature([train]), norms=NORMS, accuracy_margin=NORMS["accuracy"])
    protocol = {"folds": {"source": [spec]}}
    _, _, target, validation = fold_targets(file, protocol, "3class", "source", 0)
    assert [r["trial_id"] for r in target.rows] == ["u1s1"]
    assert validation is None
    with pytest.raises(ValueError, match="not parsed"):
        fold_targets(file, protocol, "3class", "source", 0, include_held=True)


def test_rejections_keep_their_categories_and_invalid_fit_has_no_reports():
    target = make_target([observed()], 3, norms=NORMS)
    native = dict(source_id="s1", noise_level=.68, label=0, choice=-1, tie=True, timeout=False, L_s=None, gap_hz=None)
    outcome = score_one(target, [native], {"status": "invalid_no_decisions"}, NORMS)
    assert outcome["native_response_matrix"] == [[0, 0, 0, 1, 0]]
    assert outcome["choice_jsd"] == 1 and outcome["accuracy_mae"] == 1
    assert outcome["DT_mean_mae_s"] is outcome["RT_mean_mae_s"] is outcome["C_mean_mae"] is None
    assert outcome["joint"] is None
    assert not any(outcome["inside_original_human_human_margin"].values())


def test_missing_native_groups_disqualify_continuous_endpoints():
    target = make_target([observed(), dict(observed(), trial_id="u1s2", source_id="s2", noise_level=.74)], 3, norms=NORMS)
    arm = [
        dict(source_id="s1", noise_level=.68, label=0, choice=0, tie=False, timeout=False, L_s=.35, gap_hz=1.),
        dict(source_id="s2", noise_level=.74, label=0, choice=-1, tie=False, timeout=True, L_s=None, gap_hz=None),
    ]
    fit = dict(status="converged", theta=[0, 0, -1, 0, 0, 1, 0], confidence={"kind": "parametric"})
    outcome = score_one(target, arm, fit, NORMS)
    assert outcome["timeout_fraction"] == .5
    assert outcome["joint"] is None
    assert all(v["missing_model_groups"] == 1 for v in outcome["endpoint_errors"].values())
    assert outcome["DT_mean_mae_s"] is outcome["RT_mean_mae_s"] is outcome["C_mean_mae"] is None


def test_readout_support_cannot_invent_latencies_for_ties():
    data = np.array([[[0, 0, 0, .3, .05], [-1, 1, 0, np.nan, np.nan]]] * 2)
    validate_decisions(data, n=2, k=3)
    changed = deepcopy(data)
    changed[1, 1, 3] = .7
    with pytest.raises(ValueError, match="rejection became a decision"):
        validate_decisions(changed, n=2, k=3)
