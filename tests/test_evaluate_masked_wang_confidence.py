"""Synthetic post-lock confidence checks; no actual cohort or GPU outcomes."""
from copy import deepcopy
from contextlib import contextmanager
import json
from types import SimpleNamespace
import csv

import numpy as np
import pytest
from scipy.special import expit

from tools import evaluate_masked_wang_confidence as confidence


def fixtures(k=3):
    human, native, metadata = [], [], {}
    index = 0
    for label in range(k):
        for source in range(3):
            for noise in confidence.NOISES:
                identity = f"class{label}:source{source}"
                metadata[str(index)] = [identity, noise, label]
                gap = 1+(1-noise)*12+source*.2+label*.15
                for person in range(20):
                    if person == 19 and index % 7 == 0:
                        continue
                    human.append(dict(task=f"{k}class", source_id=identity, vision_sample_index=index,
                                      true_label_vision=label, noise_level=noise, subject_id=f"p{person}",
                                      trial_id=f"image{index}:person{person}", valid_C=index != 0,
                                      confidence_0_100=float(100*expit(-.2+.5*np.log1p(gap))+(person-9.5)*.1)))
                for repeat in range(10):
                    native.append(dict(task=f"{k}class", source_id=identity, index=index, label=label,
                                       noise_level=noise, repeat=repeat, native_seed=1000+repeat, slot=index % 20,
                                       choice=label, tie=False, timeout=False, gap_hz=gap+repeat*.025, L_s=.25))
                index += 1
    target = dict(task=f"{k}class", classes=[f"class{i}" for i in range(k)], image_ids=list(range(index)),
                  image_metadata=metadata, observations=len(human), confidence_valid_image_ids=list(range(1, index)))
    expected = dict(retained_rows=len(human), participants=20, images_C=index-1,
                    valid_C_rows=sum(row["valid_C"] for row in human))
    return human, native, target, expected


@pytest.mark.parametrize("k", [3, 4])
def test_unequal_C1_rows_preserve_full_choice_DT_images_and_native_R10(k):
    rows, native, target, expected = fixtures(k)
    h = confidence.human_view(rows, target, expected)
    n = confidence.native_view(native, target)
    assert len(h["images"][7]) == 19
    assert 0 not in h["images"]
    assert len(n["rows"]) == 10*len(target["image_ids"])
    assert n["sampling_design"]["unique_physical_seed_count"] == 10
    assert n["sampling_design"]["all_images_have_distinct_actual_streams_across_repeats"]
    assert len(h["cells"]) == k*5


def test_confidence_masks_do_not_read_excluded_confidence_values():
    rows, _, target, expected = fixtures()
    for row in rows:
        if not row["valid_C"]:
            row["confidence_0_100"] = "preserved_invalid_value"
    result = confidence.human_view(rows, target, expected)
    assert 0 not in result["images"]


@pytest.mark.parametrize("mutation", ["repeat", "gap", "stream", "identity"])
def test_incomplete_or_changed_native_support_is_rejected(mutation):
    _, rows, target, _ = fixtures()
    if mutation == "repeat":
        rows.pop()
    elif mutation == "gap":
        rows[20]["gap_hz"] = -1.
    elif mutation == "stream":
        for row in rows:
            row["native_seed"] = 1000
    else:
        rows[20]["source_id"] = "foreign-source"
    with pytest.raises(ValueError):
        confidence.native_view(rows, target)


@pytest.mark.parametrize("mutation", ["valid_rows", "mask", "duplicate_person", "duplicate_trial"])
def test_frozen_human_counts_mask_and_identity_are_required(mutation):
    rows, _, target, expected = fixtures()
    if mutation == "valid_rows":
        expected["valid_C_rows"] += 1
    elif mutation == "mask":
        target["confidence_valid_image_ids"] = target["confidence_valid_image_ids"][:-1]
    elif mutation == "duplicate_person":
        rows[1]["subject_id"] = rows[0]["subject_id"]
    else:
        rows[50]["trial_id"] = rows[0]["trial_id"]
    with pytest.raises(ValueError):
        confidence.human_view(rows, target, expected)


def test_actual_missing_decisions_remain_undefined_and_coverage_is_explicit():
    rows, paths, target, expected = fixtures()
    original = deepcopy(paths)
    for row in paths:
        if row["index"] == 1:
            row.update(choice=-1, timeout=True, gap_hz=None, L_s=None)
        elif row["index"] == 2 and row["repeat"] == 0:
            row.update(choice=-1, tie=True, gap_hz=None, L_s=None)
    human = confidence.human_view(rows, target, expected)
    native = confidence.native_view(paths, target)
    fitted = confidence.fit_mappings(human, native)
    report = confidence.report_arm(human, native, target, fitted, control_draws=19)
    assert report["coverage"]["choice_DT_images_preserved"] == len(target["image_ids"])
    assert report["coverage"]["C1_requested_images"] == len(target["image_ids"])-1
    assert report["coverage"]["C1_images_with_unique_decisions"] == len(target["image_ids"])-2
    assert report["coverage"]["C1_images_with_mapped_confidence"] == len(target["image_ids"])-2
    assert report["images"][1]["model"]["mean"] is None
    assert report["images"][1]["timeouts"] == 10
    assert report["images"][2]["model"]["n"] == 9
    assert report["images"][2]["ties"] == 1
    assert report["controls"]["tested_images"] == len(target["image_ids"])-2
    assert report["confidence_acceptance_threshold"] is None
    assert report["native_choices_modified"] is False
    assert paths[30:] == original[30:]
    json.dumps(report, allow_nan=False)


def test_both_registered_maps_are_global_monotone_and_predictions_are_bounded():
    rows, paths, target, expected = fixtures()
    human = confidence.human_view(rows, target, expected)
    native = confidence.native_view(paths, target)
    fitted = confidence.fit_mappings(human, native)
    assert set(fitted["families"]) == {"sigmoid", "histogram"}
    assert fitted["selected"] == min(confidence.FAMILIES, key=lambda name: fitted["families"][name]["calibration_MAE"])
    for candidate in fitted["families"].values():
        assert candidate["valid"]
        values = confidence.apply(candidate["parameters"], np.linspace(0, 100, 500))
        assert (values >= 0).all() and (values <= 100).all()
        assert (np.diff(values) >= -1e-12).all()
        assert "class" not in candidate["parameters"]


def test_no_confidence_condition_never_becomes_an_imputed_valid_fit():
    rows, paths, target, expected = fixtures()
    for path in paths:
        if path["label"] == 1 and path["noise_level"] == confidence.NOISES[0]:
            path.update(choice=-1, timeout=True, gap_hz=None, L_s=None)
    h = confidence.human_view(rows, target, expected)
    n = confidence.native_view(paths, target)
    fitted = confidence.fit_mappings(h, n)
    assert fitted["status"] == "missing_native_confidence_condition"
    assert fitted["selected"] is None
    report = confidence.report_arm(h, n, target, fitted, control_draws=3)
    assert report["controls"] is None
    assert any(cell["model"]["mean"] is None for cell in report["cells"])


def test_conditional_shuffle_exposes_class_noise_only_association_without_refitting(monkeypatch):
    images = []
    for group, center in enumerate((10, 40, 70, 90)):
        for residual in (-2, -1, 0, 1, 2):
            images.append(dict(in_C1_mask=True, noise_level=group, label=0,
                               human={"mean": center+residual}, model={"mean": center-residual}))
    def forbidden(*args, **kwargs):
        pytest.fail("Controls must retain the selected mapping")
    monkeypatch.setattr(confidence, "fit_mappings", forbidden)
    first = confidence.controls(images, draws=99, seed=42)
    second = confidence.controls(images, draws=99, seed=42)
    assert first == second
    assert first["observed"]["global_r"] > .9
    assert first["observed"]["within_class_noise_r"] < -.99
    assert first["nulls"]["class_noise_shuffle"]["within_class_noise_r"]["p_upper"] > .9
    assert first["fixed_mapping"] and first["refits"] == 0
    assert first["independent_population_test"] is False


def test_constant_prediction_has_no_fabricated_association_pvalue():
    images = [dict(in_C1_mask=True, noise_level=0, label=0,
                   human={"mean": value}, model={"mean": 50.}) for value in (10, 20, 30)]
    report = confidence.controls(images, draws=9)
    assert report["observed"]["global_r"] is None
    assert report["nulls"]["class_noise_shuffle"]["global_r"]["p_upper"] is None


def test_final_native_admission_precedes_any_human_C_read_or_calibration(tmp_path, monkeypatch):
    reader = tmp_path/"tools/final_native_r10_wang.py"
    reader.parent.mkdir()
    reader.write_text("# synthetic verifier failure only\n", encoding="utf-8")
    protocol = tmp_path/"confidence_protocol.json"
    protocol.write_text(json.dumps(dict(schema=confidence.PROTOCOL_SCHEMA, policy=confidence.POLICY,
                                       evaluator_source=confidence.pin(confidence.__file__))), encoding="utf-8")
    observed = []
    def verify(bank, lock):
        observed.append((bank, lock))
        raise ValueError("Unverified actual native R10")
    module = SimpleNamespace(verify_final_bank=verify)
    monkeypatch.setattr(confidence, "ROOT", tmp_path)
    monkeypatch.setattr(confidence.importlib.util, "spec_from_file_location",
                        lambda *args: SimpleNamespace(loader=SimpleNamespace(exec_module=lambda value: None)))
    monkeypatch.setattr(confidence.importlib.util, "module_from_spec", lambda _: module)
    def forbidden(*args, **kwargs):
        pytest.fail("Human C access and fitting must wait for actual final native verification")
    monkeypatch.setattr(confidence, "human_view", forbidden)
    monkeypatch.setattr(confidence, "fit_mappings", forbidden)
    with pytest.raises(ValueError, match="Unverified actual native R10"):
        confidence.evaluate(protocol, "unverified_lock", "unverified_bank", confidence.pin(reader)["sha256"], tmp_path/"output.json")
    assert observed == [("unverified_bank", "unverified_lock")]
    assert not (tmp_path/"output.json").exists()


def test_final_interface_preserves_C1_counts_and_equal_freedom_per_distinct_arm(tmp_path, monkeypatch):
    rows, paths, target, expected = fixtures()
    def put(name, value):
        path = tmp_path/name
        path.write_text(json.dumps(value), encoding="utf-8")
        return confidence.pin(path)
    dataset = tmp_path/"synthetic_C1.csv"
    with dataset.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    dataset_pin = confidence.pin(dataset)
    manifest = put("manifest.json", dict(schema="user_selected_behavioral_DT3_C1_datasets_v1",
                                         tasks={"3class": expected}, datasets={"3class": dataset_pin}))
    selection = put("selection.json", dict(schema="user_selected_next_fit_behavioral_preprocessing_v1",
                                           dataset_manifest=manifest, datasets={"3class": dataset_pin}))
    target.update(target_sha256="unit_target", input_pins=dict(selection=selection, dataset=dataset_pin))
    clock = put("clock.json", dict(confidence_in_objective=False, DT_slope=1.,
                                    offset_frozen_for_all_candidates=True, DT_offset_s=.6))
    lock = dict(schema="filtered_wang_final_R10_identity_lock_v1", target_sha256="unit_target", task="3class",
                mode="final_native_R10_confirmation_only", final_identity_sha256="unit_final_identity",
                reference_lock=clock, DT_slope=1., DT_offset_s=.6)
    lock_pin = put("lock.json", lock)
    bank = dict(schema="filtered_wang_verified_final_R10_bank_v1")
    bank_pin = put("bank.json", bank)
    endpoints = put("endpoints.json", paths)
    admitted = dict(lock=lock, lock_pin=lock_pin, target=target, bank=bank, bank_pin=bank_pin,
                    records={"reference": dict(endpoints=endpoints, rows=paths),
                             "finalist": dict(endpoints=endpoints, rows=paths)},
                    role_map=dict(original_reference="reference", working_reference="reference", finalist="finalist"))
    reader = tmp_path/"tools/final_native_r10_wang.py"
    reader.parent.mkdir()
    reader.write_text("# synthetic admitted-bank interface fixture\n", encoding="utf-8")
    protocol = put("protocol.json", dict(schema=confidence.PROTOCOL_SCHEMA, policy=confidence.POLICY,
                                         evaluator_source=confidence.pin(confidence.__file__), behavioral_selection=selection))
    monkeypatch.setattr(confidence, "ROOT", tmp_path)
    module = SimpleNamespace(verify_final_bank=lambda *args: admitted)
    monkeypatch.setattr(confidence.importlib.util, "spec_from_file_location",
                        lambda *args: SimpleNamespace(loader=SimpleNamespace(exec_module=lambda value: None)))
    monkeypatch.setattr(confidence.importlib.util, "module_from_spec", lambda _: module)
    actual = confidence.fit_mappings
    calls = []
    def fit(human, native):
        calls.append(len(native["rows"]))
        return actual(human, native)
    monkeypatch.setattr(confidence, "fit_mappings", fit)
    output = confidence.evaluate(protocol["path"], lock_pin["path"], bank_pin["path"],
                                 confidence.pin(reader)["sha256"], tmp_path/"confidence_report.json")
    report = confidence.checked(output)
    assert calls == [len(paths), len(paths)]
    assert set(report["identities"]) == {"reference", "finalist"}
    assert report["role_map"]["working_reference"] == "reference"
    assert all(set(arm["calibration"]["families"]) == set(confidence.FAMILIES) for arm in report["identities"].values())
    assert report["identities"]["finalist"]["coverage"]["valid_human_C_rows"] == expected["valid_C_rows"]
    assert report["confidence_in_circuit_cost"] is False
    assert report["confidence_acceptance_threshold"] is None
    assert report["parameters_or_native_choices_modified"] is False
    with pytest.raises(FileExistsError):
        confidence.evaluate(protocol["path"], lock_pin["path"], bank_pin["path"],
                            confidence.pin(reader)["sha256"], tmp_path/"confidence_report.json")
    assert len(calls) == 2


def slot_fixture(occupied):
    attempts, held = [], set(occupied)
    @contextmanager
    def lock(path):
        attempts.append(path)
        if path in held:
            raise RuntimeError("Another process is using this deployment state")
        held.add(path)
        try:
            yield
        finally:
            held.remove(path)
    return lock, attempts, held


def test_confidence_uses_the_second_exact_native_slot_when_first_is_busy():
    paths = [confidence.CPU_COORDINATION_ROOT/f"single_thread_CPU_slot_{i}" for i in (0, 1)]
    factory, attempts, held = slot_fixture([paths[0]])
    with confidence.shared_numerical_slot(factory):
        assert held == set(paths)
    assert attempts == paths
    assert held == {paths[0]}
    assert confidence.CPU_COORDINATION_ROOT == confidence.ROOT.parent/"work/native_intrinsic_observer_coordination"


def test_two_busy_native_slots_prevent_a_third_confidence_fit():
    from tools.monitor_intrinsic_filtered_wang import CPUUnavailable
    paths = [confidence.CPU_COORDINATION_ROOT/f"single_thread_CPU_slot_{i}" for i in (0, 1)]
    factory, attempts, held = slot_fixture(paths)
    with pytest.raises(CPUUnavailable):
        with confidence.shared_numerical_slot(factory):
            pytest.fail("A third numerical fit must not start")
    assert attempts == paths and held == set(paths)


def test_confidence_fit_failure_releases_the_shared_native_slot():
    factory, attempts, held = slot_fixture([])
    with pytest.raises(ValueError, match="synthetic fitting failure"):
        with confidence.shared_numerical_slot(factory):
            raise ValueError("synthetic fitting failure")
    assert attempts == [confidence.CPU_COORDINATION_ROOT/"single_thread_CPU_slot_0"]
    assert held == set()
