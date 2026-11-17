from collections import defaultdict
from copy import deepcopy
import csv
import hashlib
import json
from statistics import fmean

import pytest

from behavioral.research import filtered_wang_target as adapter


def pin(path):
    data = path.read_bytes()
    return dict(path=str(path), sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))


def save(path, value):
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")


@pytest.fixture(scope="module")
def selected(tmp_path_factory):
    """Full original geometry with two uneven images and an independent C mask."""
    root = tmp_path_factory.mktemp("filtered-human-target")
    rows, by_cell = [], defaultdict(lambda: defaultdict(list))
    for n, noise in enumerate(adapter.NOISES):
        for label in range(3):
            for source in range(36):
                index = (n*3+label)*36+source
                for subject in range(20):
                    if (index == 0 and subject >= 18) or (index == 1 and subject == 19):
                        continue
                    choice, dt = ((label+1) % 3, 4.) if index == 0 else (label, 1.)
                    row = dict(trial_id=f"trial-{index}-{subject}", task="3class",
                               vision_sample_index=index, true_label_vision=label,
                               noise_level=noise, source_id=f"class{label}/object{source}",
                               subject_id=f"person{subject}", class_name=f"class{label}",
                               choice_vision=choice, decision_time_s=dt, reaction_time_s=dt+1,
                               confidence_0_100=70., source_context_valid="True",
                               valid_choice="True", valid_DT="True", valid_RT="True",
                               valid_C=str(index != 0), valid_joint="False")
                    rows.append(row)
                    by_cell[noise, label][subject].append(row)
    filename = root/"processed.csv"
    with filename.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    dataset = pin(filename)
    cells, human = [], {"DT": [[] for _ in range(3)], "accuracy": [[] for _ in range(3)]}
    for noise in adapter.NOISES:
        for label in range(3):
            subjects = by_cell[noise, label].values()
            choice = [fmean(fmean(row["choice_vision"] == c for row in part) for part in subjects)
                      for c in range(3)] + [0., 0.]
            cells.append(choice)
            human["DT"][label].append(fmean(fmean(r["decision_time_s"] for r in part) for part in subjects))
            human["accuracy"][label].append(choice[label])
    targets = dict(schema="combined_DT3_C1_pooled_targets_v1", tasks={"3class": dict(
        classes=[f"class{c}" for c in range(3)], noise_levels=list(adapter.NOISES),
        choice_matrix=cells, human=human, margins=dict(accuracy=.1, DT=.2, choice_jsd=.01, C=10),
        source_dataset=dataset, C_valid_images=539)})
    targets_path = root/"targets.json"
    save(targets_path, targets)
    manifest = dict(schema="user_selected_behavioral_DT3_C1_datasets_v1", targets=pin(targets_path),
                    datasets={"3class": dataset}, tasks={"3class": dict(
                        retained_rows=len(rows), participants=20, images_choice_DT_RT=540,
                        minimum_rows_per_presented_image=18, valid_choice_rows=len(rows),
                        valid_DT_rows=len(rows), valid_RT_rows=len(rows),
                        valid_C_rows=len(rows)-18, images_C=539, local_file=dataset)})
    manifest_path = root/"manifest.json"
    save(manifest_path, manifest)
    selection_path = root/"selection.json"
    save(selection_path, dict(schema="user_selected_next_fit_behavioral_preprocessing_v1",
                             endpoint_aware_validity_required=True, dataset_manifest=pin(manifest_path),
                             targets=pin(targets_path), datasets={"3class": dataset}))
    target = adapter.prepare_target(selection_path, "3class")
    return selection_path, target


def native_rows(target, repeats=1):
    cells = {(cell["noise_level"], cell["label"]): cell for cell in target["cells"]}
    return [dict(index=index, repeat=rep, source_id=source, noise_level=noise, label=label,
                 choice=label, tie=False, timeout=False, L_s=cells[noise, label]["DT"]-.3,
                 seed=123+rep, expected_slot=index % 20)
            for rep in range(repeats) for index in target["image_ids"]
            for source, noise, label in [target["image_metadata"][str(index)]]]


def test_selected_target_preserves_dt_when_confidence_or_joint_is_masked(selected):
    path, target = selected
    assert target == json.loads(json.dumps(target))
    assert target == adapter.prepare_target(path, "3class")
    assert target["observations"] == 10797
    assert target["endpoint_valid_counts"] == dict(choice=10797, DT=10797, RT=10797, C=10779)
    assert target["rows_per_image_range"] == [18, 20]
    assert len(target["image_ids"]) == 540 and len(target["confidence_valid_image_ids"]) == 539
    assert 0 not in target["confidence_valid_image_ids"]
    assert target["cells"][0]["valid_observations"] == dict(choice=717, DT=717)
    # Equal participant means differ from a naive pooled mean after row removal.
    expected_dt = (18*(39/36) + 1 + 1)/20
    assert target["cells"][0]["DT"] == pytest.approx(expected_dt)
    assert abs(target["cells"][0]["DT"] - (18*4+699)/717) > 1e-5
    assert "C" not in target["margins"] and "C" not in target["cells"][0]
    assert not target["contains_individual_or_image_level_human_outcomes"]


def test_pin_change_and_mutated_target_are_rejected(selected, tmp_path):
    path, target = selected
    selection = json.loads(path.read_text())
    selection["datasets"]["3class"]["sha256"] = "0"*64
    bad = tmp_path/"selection.json"
    save(bad, selection)
    with pytest.raises(ValueError, match="Pinned input changed"):
        adapter.prepare_target(bad, "3class")
    changed = deepcopy(target)
    changed["cells"][0]["DT"] += .1
    with pytest.raises(ValueError, match="identity changed"):
        adapter.score_native(changed, native_rows(target), .3)


def test_reference_offset_is_r1_only_and_frozen_for_candidates(selected):
    _, target = selected
    reference = native_rows(target)
    assert adapter.calibrate_dt_offset(target, reference) == pytest.approx(.3)
    changed = [dict(row, L_s=row["L_s"]+.4) for row in reference]
    score = adapter.score_native(target, changed, .3)
    assert score["metrics"]["DT_mean_mae_s"] == pytest.approx(.4)
    assert score["DT_offset_s"] == .3
    assert score["objective"]["J"] == pytest.approx(2.)
    assert score["residuals"]["normalized_DT"] == pytest.approx([2.]*15)
    with pytest.raises(ValueError, match="reference R1"):
        adapter.calibrate_dt_offset(target, native_rows(target, 3))


@pytest.mark.parametrize("bad", ["missing", "duplicate", "foreign_source", "foreign_class", "foreign_noise", "fractional_choice"])
def test_full_native_identity_and_integer_choice_are_required(selected, bad):
    _, target = selected
    rows = native_rows(target)
    if bad == "missing":
        rows.pop()
    elif bad == "duplicate":
        rows[-1] = dict(rows[0])
    elif bad == "foreign_source":
        rows[0]["source_id"] = "another-source"
    elif bad == "foreign_class":
        rows[0]["label"] = 1
    elif bad == "foreign_noise":
        rows[0]["noise_level"] = .74
    else:
        rows[0]["choice"] = .5
    with pytest.raises(ValueError):
        adapter.score_native(target, rows, .3)


def test_ties_and_timeouts_retain_choice_mass_without_imputed_dt(selected):
    _, target = selected
    rows = native_rows(target)
    rows[0].update(choice=-1, tie=True, L_s=99.)
    rows[1].update(choice=-1, timeout=True, L_s=None)
    result = adapter.score_native(target, rows, .3)
    assert result["complete_coverage"] and result["coverage"]["observed_paths"] == 540
    assert result["native_unique_decisions"] == 538
    assert result["metrics"]["tie_fraction"] == pytest.approx(1/540)
    assert result["metrics"]["timeout_fraction"] == pytest.approx(1/540)
    assert result["metrics"]["DT_mean_mae_s"] == pytest.approx(0., abs=1e-12)
    for row in rows[:36]:
        row.update(choice=-1, tie=True, timeout=False, L_s=None)
    missing = adapter.score_native(target, rows, .3)
    assert missing["complete_coverage"] and missing["objective"] is None
    assert missing["conditions"][0]["model"]["DT"] is None
    assert missing["residuals"]["DT_s"][0] is None


def test_max_objective_cannot_compensate_accuracy_with_perfect_dt(selected):
    _, target = selected
    rows = native_rows(target)
    for row in rows:
        row["choice"] = (row["label"]+1) % 3
    result = adapter.score_native(target, rows, .3)
    normalized = result["objective"]["normalized"]
    assert normalized["DT_mean_mae_s"] == pytest.approx(0., abs=1e-12)
    assert result["objective"]["J"] == normalized["accuracy_mae"]
    assert result["objective"]["J"] > fmean(normalized.values())
    assert set(result["metrics"]) == set(adapter.CHOICE_GUARDS) | {"DT_mean_mae_s"}
    invalid = adapter.score_native(target, rows, -2.)
    assert invalid["objective"] is None and invalid["invalid_additive_DT_paths"] == 540


@pytest.mark.parametrize("field", ["seed", "expected_slot"])
def test_optional_pairing_requires_actual_equal_seed_and_slot(selected, field):
    _, target = selected
    rows, reference = native_rows(target, 3), native_rows(target, 3)
    result = adapter.score_native(target, rows, .3, reference_rows=reference)
    assert result["paired_reference_verified"]
    reference[0][field] += 1
    with pytest.raises(ValueError, match="seed or physical slot mismatch"):
        adapter.score_native(target, rows, .3, reference_rows=reference)
    del reference[0][field]
    with pytest.raises(ValueError, match="require consistent measured"):
        adapter.score_native(target, rows, .3, reference_rows=reference)


def test_pairing_cannot_hide_a_missing_repeat(selected):
    _, target = selected
    with pytest.raises(ValueError, match="coverage and repeats"):
        adapter.score_native(target, native_rows(target), .3, reference_rows=native_rows(target, 3))
