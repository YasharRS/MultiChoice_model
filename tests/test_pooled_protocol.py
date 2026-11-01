import copy
import numpy as np
import pytest
from behavioral.research.pooled_protocol import (bootstrap_margins, discrepancies,
    fold_maps, grid_summary, make_grid, training_signature)


def rows():
    result = []
    for subject in range(10):
        for label in range(3):
            for source in range(10):
                for noise in (.68, .74, .8, .86, .92):
                    result.append(dict(trial_id=f"{subject}|{label}|{source}|{noise}",
                        subject_id=f"person{subject}", source_id=f"class{label}/source{source}",
                        true_label_vision=label, choice_vision=(label + (subject % 3 == 0)) % 3,
                        noise_level=noise, decision_time_s=.2 + subject / 20 + noise,
                        reaction_time_s=.8 + subject / 20 + noise,
                        confidence_0_100=100 * (1 - noise) + subject,
                        valid_choice=True, valid_DT=True, valid_RT=True, valid_C=True))
    return result


def test_folds_are_balanced_and_all_noise_versions_grouped():
    data = rows(); maps = fold_maps(data, 3)
    assert set(maps["source"].values()) == set(range(5))
    for fold in range(5):
        for label in range(3):
            assert sum(s.startswith(f"class{label}/") and f == fold for s, f in maps["source"].items()) == 2
    assert maps == fold_maps(list(reversed(data)), 3)


def test_arithmetic_means_and_invalid_endpoint_are_independent():
    data = rows(); data[0]["confidence_0_100"] = float("nan"); data[0]["valid_C"] = False
    summary = grid_summary(make_grid(data, 3))
    selected = [r for r in data if r["true_label_vision"] == 0 and r["noise_level"] == .68]
    assert summary["DT"][0] == pytest.approx(np.mean([r["decision_time_s"] for r in selected]))
    subject_means = [np.mean([r["confidence_0_100"] for r in selected
                            if r["valid_C"] and r["subject_id"] == subject])
                     for subject in sorted({r["subject_id"] for r in selected})]
    assert summary["C"][0] == pytest.approx(np.mean(subject_means))
    assert summary["matrix"][0].sum() == pytest.approx(1)


def test_validation_outcomes_cannot_change_training_margins():
    data = rows(); mapping = fold_maps(data, 3)["source"]
    train = [r for r in data if mapping[r["source_id"]] != 0]
    original = bootstrap_margins(train, 3, subject_draws=10, source_draws=[2] * 3, iterations=8)
    changed = copy.deepcopy(data)
    for r in changed:
        if mapping[r["source_id"]] == 0:
            r["decision_time_s"] *= 100; r["confidence_0_100"] = 100 - r["confidence_0_100"]
    newtrain = [r for r in changed if mapping[r["source_id"]] != 0]
    assert training_signature(train) == training_signature(newtrain)
    assert original == bootstrap_margins(newtrain, 3, subject_draws=10, source_draws=[2] * 3, iterations=8)


def test_identical_summary_zero_discrepancy_and_duplicate_rejected():
    data = rows(); summary = grid_summary(make_grid(data, 3))
    assert all(v == 0 for v in discrepancies(summary, summary).values())
    with pytest.raises(ValueError, match="repetition policy"):
        make_grid(data + [data[0]], 3)
