import json

import pytest

from behavioral.research.native_sampling_design import annotate_metrics, describe


def rows(repeats=10, *, shared_seed=False):
    return [dict(index=index, repeat=repeat, native_seed=2026110201 if shared_seed else 100+repeat,
                 slot=(index+repeat) % 20 if shared_seed else index)
            for repeat in range(repeats) for index in range(2)]


def test_one_master_seed_and_ten_slots_preserve_actual_coverage_but_label_rotation_variance():
    design = describe(rows(shared_seed=True), expected_image_ids=[0, 1], expected_repeat_ids=list(range(10)))
    assert design["complete_endpoint_coverage"]
    assert design["unique_physical_seed_count"] == 1
    assert design["unique_seedslot_perimage_min"] == 10
    assert design["all_images_have_distinct_actual_streams_across_repeats"]
    assert design["sampling_variance_interpretation"] == "shared_seed_schedule_variance"
    assert design["repeat_standard_error_label"] == "descriptive_standard_error_across_schedule_rotations"
    assert design["repeat_variance_conditional_on_observed_stream_bank_or_schedule"]
    assert not design["scientific_scores_changed"]
    json.dumps(design, allow_nan=False)


def test_distinct_seed_runs_are_labeled_as_design_not_as_empirically_proven_iid():
    design = describe(rows())
    assert design["unique_physical_seed_count"] == 10
    assert design["unique_seedslot_perimage_min"] == 10
    assert design["sampling_variance_interpretation"] == "independent_seed_variance"
    assert not design["iid_master_seed_assumption_empirically_established"]


def test_r3_sample_variance_remains_single_repeat_variance_and_sem_gets_conditional_label():
    design = describe(rows(3, shared_seed=True))
    annotated = annotate_metrics(design, {"J": {"0": 1., "1": 2., "2": 3.}})["metrics"]["J"]
    assert annotated["sample_variance_single_repeat"] == 1.
    assert annotated["single_repeat_likelihood_variance"] == 1.
    assert annotated["descriptive_standard_error"] == pytest.approx(1./3.**.5)
    assert annotated["conditional_on_observed_schedule"]
    assert annotated["standard_error_label"] == "descriptive_standard_error_across_schedule_rotations"


def test_reused_image_stream_is_separate_from_endpoint_coverage_and_incomplete_coverage_is_visible():
    values = rows(3, shared_seed=True)
    values[-1]["slot"] = values[1]["slot"]
    design = describe(values)
    assert design["complete_endpoint_coverage"] and design["per_image_stream_reuse_detected"]
    assert not design["all_images_have_distinct_actual_streams_across_repeats"]
    incomplete = describe(values[:-1], expected_image_ids=[0, 1], expected_repeat_ids=[0, 1, 2])
    assert not incomplete["complete_endpoint_coverage"]


def test_single_repeat_is_json_safe_and_inconsistent_aliases_or_duplicate_paths_are_rejected():
    design = describe(rows(1))
    report = annotate_metrics(design, {"J": {"0": 2.}})
    assert report["metrics"]["J"]["sample_variance_single_repeat"] is None
    json.dumps(report, allow_nan=False)
    with pytest.raises(ValueError):
        describe([dict(index=0, repeat=0, native_seed=1, seed=2, slot=0)])
    with pytest.raises(ValueError):
        describe([rows(1)[0], rows(1)[0]])
