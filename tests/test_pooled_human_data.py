from tools.prepare_pooled_human_data import derive_rows, endpoint_flags


def row(**changes):
    result = dict(trial_id="3class:s:block1:trial1", task="3class", true_label_vision="0", choice_vision="0",
                  choice_task="1", choice_class="cow", class_name="cow", source_id="cow/image1", noise_level="0.68",
                  vision_match_status="matched", decision_time_s="0.1", reaction_time_s="0.7", confidence_0_100="0",
                  trial_order_provenance="stored trialOrder", historical_capture_commit="", pilot_flags="")
    result.update(changes); return result


def test_missing_confidence_does_not_erase_choice_or_times():
    flags = endpoint_flags(row(confidence_0_100=""))
    assert flags["valid_choice"] and flags["valid_DT"] and flags["valid_RT"]
    assert not flags["valid_C"] and not flags["valid_joint"]


def test_confidence_endpoints_and_fast_after_mask_times_are_retained():
    for confidence in ("0", "100"):
        flags = endpoint_flags(row(confidence_0_100=confidence))
        assert flags["valid_C"] and flags["valid_DT"] and flags["valid_joint"]
        assert "below150ms_descriptive_not_excluded" in flags["preprocess_flags"]


def test_clock_order_violation_needs_pair_review_not_arbitrary_value_replacement():
    flags = endpoint_flags(row(decision_time_s="0.8", reaction_time_s="0.7"))
    assert flags["valid_DT"] and flags["valid_RT"]
    assert not flags["valid_time_pair"] and not flags["valid_joint"]
    assert "RT_before_DT" in flags["preprocess_flags"]


def test_four_class_experiment_and_vision_orders_are_not_interchangeable():
    flags = endpoint_flags(row(task="4class", class_name="car", source_id="car/image1", choice_class="car", choice_task="2"))
    assert flags["valid_choice"]
    assert not endpoint_flags(row(task="4class", class_name="car", source_id="car/image1", choice_class="car", choice_task="1"))["valid_choice"]


def test_true_task_class_and_explicit_image_noise_must_remain_aligned():
    assert not endpoint_flags(row(true_label_task="2"))["source_context_valid"]
    assert endpoint_flags(row(source_id="cow/cow1-090-090", source_image_name="cow1-090-090-0.68.jpg"))["source_context_valid"]
    assert not endpoint_flags(row(source_id="cow/cow1-090-090", source_image_name="cow1-090-090-0.92.jpg"))["source_context_valid"]


def test_same_source_repetition_is_not_an_accidental_duplicate():
    first = row(); repeat = row(trial_id="3class:s:block1:trial2")
    processed = derive_rows([first, repeat])
    assert all(r["valid_joint"] for r in processed)
    assert all(r["preprocess_record_role"] == "canonical" for r in processed)


def test_duplicate_record_retained_but_not_double_weighted():
    first = row(); processed = derive_rows([first, dict(first)])
    assert len(processed) == 2 and processed[0]["valid_joint"] and not processed[1]["valid_joint"]
    assert processed[1]["preprocess_record_role"] == "exact_accidental_duplicate"
    assert all(r["confidence_0_100"] == "0" for r in processed)


def test_conflicting_trial_identity_is_not_resolved_by_keeping_favorable_response():
    processed = derive_rows([row(), row(choice_vision="1", choice_task="2", choice_class="dog")])
    assert not any(r["valid_choice"] for r in processed)
    assert all(r["preprocess_record_role"] == "conflicting_or_missing_trial_identity" for r in processed)


def test_tail_flags_and_wrong_choices_are_behavior_not_exclusion():
    flags = endpoint_flags(row(choice_vision="1", choice_task="2", choice_class="dog", decision_time_s="20", reaction_time_s="25", pilot_flags="decision_time_s_outside_fit_1_99pct"))
    assert flags["valid_joint"]


def test_missing_trial_order_is_not_claimed_as_observed_chronology():
    assert not endpoint_flags(row(trial_order_provenance="source_identity_order; field absent"))["historical_chronology_known"]
