"""Synthetic checks only: these tests do not optimize real human observations."""
import copy
import time

import numpy as np
import pytest

from behavioral.pilot.observation import make_native, predict, quadrature
from behavioral.research.pooled_observation import (
    fit_histogram, fit_staged, make_target, predict_means, score, truth,
)

NORMS = dict(choice_jsd=.1, DT=.2, RT=.2, C=10.)


def samples():
    human, native = [], []
    for label in range(3):
        for noise in (.2, .8):
            for image in range(2):
                source = f"{label}/{image}"
                latency = .1 + .12 * label + .03 * image + .1 * noise
                gap = 1 + 2 * label + image
                native.append(dict(noise_level=noise, label=label, source_id=source,
                                   choice=label, tie=False, L_s=latency, gap_hz=gap))
                for subject in range(2):
                    human.append(dict(subject_id=f"s{subject}", source_id=source,
                        noise_level=noise, true_label_vision=label, choice_vision=label,
                        decision_time_s=2. * latency, reaction_time_s=2. * latency + .3,
                        confidence_0_100=20. + 10 * gap, valid_choice="True", valid_DT="True",
                        valid_RT="True", valid_C="True", valid_time_pair="True",
                        source_context_valid="True"))
    return human, make_native(native, 3)


def test_arithmetic_means_equal_original_64_point_observer():
    human, native = samples()
    theta = np.array([.2, .3, -1., .2, -1., .7, .5])
    actual = predict_means(native, theta, dict(kind="parametric"))
    old = predict(theta, native)
    expected = {"DT": np.exp(old["DT"]).mean(axis=1),
                "RT": np.exp(old["RT"]).mean(axis=1), "C": old["C"].mean(axis=1)}
    for name in expected:
        pooled = np.array([expected[name][[i for i,row in enumerate(native.rows)
            if (row["noise_level"], row["label"]) == group]].mean() for group in native.groups])
        np.testing.assert_allclose(actual[name], pooled, rtol=2e-15)
    assert np.all(actual["RT"] >= actual["DT"])


def test_endpoint_masks_are_independent_and_boolean_strings_explicit():
    human, native = samples()
    human[0].update(confidence_0_100="", valid_C="False")
    human[1]["confidence_0_100"] = 0
    human[2]["confidence_0_100"] = 100
    target = make_target(human, 3, norms=NORMS)
    assert sum(target.counts["DT"]) == len(human)
    assert sum(target.counts["choice"]) == len(human)
    assert sum(target.counts["C"]) == len(human)-1
    assert truth("False") is False
    with pytest.raises(ValueError):
        truth("perhaps")


def test_histogram_is_deterministic_frozen_common_map_with_ties():
    human, native = samples()
    native.log_gap[:] = np.log1p(3.)
    target = make_target(human, 3, norms=NORMS)
    frozen = fit_histogram(target, native)
    assert frozen["degenerate"] and frozen["source_midrank"] == [.5]
    assert frozen["common_across_classes_noise"]
    assert frozen == fit_histogram(target, native)
    heldout = copy.deepcopy(human)
    for row in heldout:
        row["confidence_0_100"] = 99
    calibration = dict(theta=[0., 0., -1., 0., 0., 1., 0.], confidence=frozen)
    before = predict_means(native, calibration["theta"], frozen)
    score(make_target(heldout, 3, norms=NORMS), native, calibration)
    np.testing.assert_array_equal(before["C"], predict_means(native, calibration["theta"], frozen)["C"])


def test_mean_time_linear_program_recovers_two_effective_coefficients():
    human, native = samples()
    target = make_target(human, 3, norms=NORMS)
    result = fit_staged(target, native, "histogram", deadline=time.monotonic()+10)
    assert result["status"] == "converged"
    assert result["training"]["DT_mean_mae_s"] < 1e-12
    assert result["training"]["RT_mean_mae_s"] < 1e-12
    assert result["time_solver"]["effective_DT_multiplier"] == pytest.approx(2.)
    assert result["time_solver"]["effective_completion_mean_s"] == pytest.approx(.3)
    assert result["shape_parameters"]["identified_from_means"] is False
    assert result["fitted_free_parameters"] == 2


def test_timeout_native_choices_are_retained_without_fabricated_times():
    human, native = samples()
    rows = copy.deepcopy(native.rows)
    for row in rows:
        if row["label"] == 2:
            row.update(choice=-1, tie=False)
    native = make_native(rows, 3)
    target = make_target(human, 3, norms=NORMS)
    result = fit_staged(target, native, "histogram", deadline=time.monotonic()+10)
    assert result["status"] == "converged"
    for group in result["training"]["curves"]:
        if group["label"] == 2:
            assert group["model"] == dict(DT=None, RT=None, C=None)
            assert group["unique_fraction"] == 0
    assert result["training"]["endpoint_errors"]["DT"]["missing_model_groups"] == 2


def test_past_deadline_never_accepts_calibration():
    human, native = samples()
    with pytest.raises(TimeoutError):
        fit_staged(make_target(human, 3, norms=NORMS), native, "histogram", deadline=time.monotonic()-1)


def test_parametric_confidence_fit_is_bounded_and_nonregressing():
    human, native = samples()
    theta = np.array([np.log(2.), 0., np.log(.3), 0., -1., .8, .4])
    c = predict(theta, native)["C"].mean(axis=1)
    lookup = {(row["source_id"], row["noise_level"]):value for row,value in zip(native.rows,c)}
    for row in human:
        row["confidence_0_100"] = lookup[row["source_id"], row["noise_level"]]
    result = fit_staged(make_target(human, 3, norms=NORMS), native, "parametric",
                        deadline=time.monotonic()+15, max_nfev=1000)
    assert result["status"] == "converged"
    assert result["confidence_attempt"]["status"] == "converged"
    assert result["training"]["C_mean_mae"] < .1
    assert result["fitted_free_parameters"] == 5


def test_split_does_not_require_other_endpoints_or_impute_values():
    human, native = samples()
    human[0].update(decision_time_s="", valid_DT="False", valid_time_pair="False")
    human[1].update(reaction_time_s=-1, valid_RT="False", valid_time_pair="False")
    target = make_target(human, 3, norms=NORMS)
    assert sum(target.counts["C"]) == len(human)
    assert sum(target.counts["DT"]) == len(human)-1
    assert sum(target.counts["RT"]) == len(human)-1
    assert human[0]["decision_time_s"] == ""
    assert human[1]["reaction_time_s"] == -1


def test_cli_run_binds_sources_budget_and_train_only_fold(tmp_path):
    import argparse
    import csv
    import json
    from behavioral.pilot.common import sha, write
    from behavioral.research.pooled_protocol import read_rows, training_signature
    from tools.fit_pooled_observation import run
    human, native = samples()
    for index, row in enumerate(human):
        row.update(task="3class", trial_id=f"synthetic{index}")
    trials = tmp_path / "trials.csv"
    with trials.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(human[0])); writer.writeheader(); writer.writerows(human)
    cohort = tmp_path / "cohort.json"; write(cohort, dict(synthetic=True))
    preprocessing = tmp_path / "preprocess.json"; write(preprocessing, dict(synthetic=True))
    path = tmp_path / "native.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in native.rows))
    proof = tmp_path / "proof.json"
    write(proof, dict(status="verified", cohort_sha256=sha(cohort), jobs=[dict(
        task="3class", status="verified", endpoint_path=str(path), endpoint_sha256=sha(path))]))
    protocol = tmp_path / "protocol.json"
    write(protocol, dict(schema="pooled_human_fit_protocol_v1", dataset=dict(
        trials_path=str(trials), trials_sha256=sha(trials), cohort_path=str(cohort), cohort_sha256=sha(cohort),
        preprocessing_manifest_path=str(preprocessing), preprocessing_manifest_sha256=sha(preprocessing)),
        tasks={"3class":dict(classes=["a","b","c"], folds={"subject":[dict(fold=0,
            train_ids=["s0"], validation_ids=["s1"], norms=NORMS,
            train_signature=training_signature([row for row in read_rows(trials) if row["subject_id"] == "s0"])) ]})}))
    output = tmp_path / "attempt"
    allowance = tmp_path / "allowance.json"
    write(allowance, dict(schema="pooled_fit_allowance_v1", task="3class", protocol_sha256=sha(protocol),
        seconds_allowed=10., retained_remaining_seconds=20., output=str(output)))
    args = argparse.Namespace(output=output, protocol=protocol, allowance=allowance,
        task="3class", grouping="subject", fold=0, confidence="histogram", seconds=10.,
        native=path, bank_proof=proof, max_nfev=100)
    result = run(args)
    assert result["status"] == "converged"
    assert result["training_rows"] == result["validation_rows"] == 12
    assert result["charged_wall_seconds"] > 0
    assert result["retained_remaining_seconds_after_attempt"] < 20
    assert result["validation"]["DT_mean_mae_s"] < 1e-12
    with pytest.raises(FileExistsError):
        run(args)


def test_allowance_cannot_exceed_retained_budget(tmp_path):
    from behavioral.pilot.common import sha, write
    from tools.fit_pooled_observation import checked_allowance
    protocol = tmp_path / "protocol.json"; write(protocol, dict(synthetic=True))
    output = tmp_path / "attempt"
    allowance = tmp_path / "allowance.json"
    write(allowance, dict(schema="pooled_fit_allowance_v1", task="3class", protocol_sha256=sha(protocol),
                         seconds_allowed=20., retained_remaining_seconds=3., output=str(output)))
    with pytest.raises(ValueError):
        checked_allowance(allowance, protocol, "3class", output, 4.)
