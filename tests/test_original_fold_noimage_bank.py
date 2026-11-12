"""The original-fold no-image control must ignore every held response."""

import csv

import numpy as np
import pytest

from behavioral.research.pooled_observation import make_target
from behavioral.research.pooled_protocol import NOISES, training_signature
from tools.build_original_fold_noimage_bank import (
    MASKS, build_noise_map, predict_conditions, read_own_train, verify_legacy_parity,
)


@pytest.fixture
def trials():
    rows = []
    for subject in ("a", "b"):
        for label in range(3):
            for source in ("x", "y"):
                for noise in NOISES:
                    rows.append(dict(
                        task="3class", trial_id=str(len(rows)), subject_id=subject, source_id=f"{label}{source}",
                        true_label_vision=label, choice_vision=(label + (subject == "b")) % 3,
                        noise_level=noise, decision_time_s=noise, reaction_time_s=2. * noise,
                        confidence_0_100=100. * (1. - noise), **dict.fromkeys(MASKS, True),
                    ))
    return rows


def save(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


@pytest.mark.parametrize("grouping", ["source", "subject"])
def test_held_outcomes_do_not_reach_original_fold_control(tmp_path, trials, grouping):
    path = tmp_path / "trials.csv"
    key = grouping + "_id"
    allowed = {"a"} if grouping == "subject" else {"0x", "1x", "2x"}
    training = [row for row in trials if row[key] in allowed]
    fold = dict(train_ids=sorted(allowed), validation_ids=sorted({row[key] for row in trials} - allowed),
                train_rows=len(training), validation_rows=len(trials) - len(training),
                train_signature=training_signature(training))
    norms = dict(choice_jsd=1., DT=1., RT=1., C=1.)
    save(path, trials)
    target = make_target(read_own_train(path, "3class", grouping, fold), 3, norms=norms)
    baseline = build_noise_map(target)
    verify_legacy_parity(target, baseline)

    invalid_held = dict.fromkeys(("choice_vision", "decision_time_s", "reaction_time_s", "confidence_0_100", *MASKS), "unparseable")
    altered = [row if row[key] in allowed else dict(row, **invalid_held) for row in trials]
    save(path, altered)
    revised = make_target(read_own_train(path, "3class", grouping, fold), 3, norms=norms)
    assert build_noise_map(revised) == baseline

    response, means = predict_conditions(baseline, [(NOISES[0], label) for label in (0, 1, 2)])
    assert np.array_equal(response, np.tile(response[0], (3, 1)))
    assert all(np.unique(values).size == 1 for values in means.values())

    altered[0] = dict(altered[0], choice_vision=2)
    save(path, altered)
    with pytest.raises(ValueError, match="signature differs"):
        read_own_train(path, "3class", grouping, fold)
