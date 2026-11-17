from dataclasses import replace

import numpy as np
import pytest

from behavioral.research.pooled_observation import make_target
from decision.synaptic_precision import SynapticCircuit
from tools import advance_wang_accuracy_dt as advance
from tools import plan_wang_accuracy_dt_search as fit
from tools import score_wang_accuracy_dt as scoring
from tools.final_wang_kaggle_gpu import digest
from tools.propose_final_wang_fit import save


def test_screen_qualification_checks_actual_promotion_of_full_leaders():
    records = []
    for circuit in range(4):
        for stage in (40, 100, 140):
            retained = stage != 40 or circuit not in (0, 3)
            records.append(dict(schema=fit.MEASUREMENT_SCHEMA, scope=scoring.SCOPE, repeat_ids=[0],
                task="3class", registration_sha256="1" * 64, stage=stage, parameters={"test_circuit": circuit},
                actual_native_objective=True, selected=dict(J=float(circuit), score=dict(
                    passes_scientific_gates=False, eligible_for_promotion=retained,
                    matched_reference_choice_guards={"accuracy_mae": retained}))))
    result = fit.qualify_screen(records)
    assert result["qualification"]["40"]["ranked_full_leaders"] == 2
    assert result["qualification"]["40"]["retained_full_leaders"] == 1
    assert result["first_stage"] == 100


def fixture(task, fidelity=40, repeats=(0,)):
    k = scoring.TASKS[task][0]
    levels = [.68, .74, .80, .86, .92]
    cells, meta, humans = [], [], []
    for noise in levels:
        for label in range(k):
            choice = [float(answer == label) for answer in range(k+2)]
            cells.append(dict(noise_level=noise, label=label, choice=choice, DT=.6,
                              valid_observations=dict(choice=560, DT=560)))
            for source in range(28):
                index = len(meta)
                source_id = f"{label}/{source}"
                meta.append(dict(index=index, label=label, noise_level=noise, source_id=source_id))
                humans.extend(dict(vision_sample_index=index, task=task, subject_id=f"s{person}",
                                   source_id=source_id, noise_level=noise, true_label_vision=label,
                                   choice_vision=label, decision_time_s=.6, source_context_valid=True,
                                   valid_choice=True, valid_DT=True, confidence_0_100=700.)
                              for person in range(20))
    count = len(meta)
    full = scoring.aggregate_target(dict(task=task, classes=[str(x) for x in range(k)], images=count,
                            observations=20*count, image_ids=list(range(count)), noise_levels=levels,
                            cells=cells, margins=dict(accuracy=.1, DT=.1), scope=scoring.SCOPE,
                            contains_individual_or_image_level_human_outcomes=False), None, "a"*64)
    subset = [row for row in meta if int(row["source_id"].rsplit("/", 1)[1]) < fidelity//5]
    if fidelity == 140:
        # The fixture computes both full cells from the same human pooling used in production.
        view = make_target(humans, k, norms=dict(DT=.1, choice_jsd=1., RT=1., C=1.))
        full["cells"] = [dict(noise_level=noise, label=label, choice=view.matrix[i].tolist(),
                             DT=float(view.means["DT"][i]), valid_observations=dict(choice=560, DT=560))
                         for i, (noise, label) in enumerate(view.groups)]
    target = fit.make_stage_target(full, subset, humans, dt_offset_s=.2)
    native = [dict(row, repeat=rep, native_seed=1800+rep, slot=i%20, choice=row["label"],
                   tie=False, timeout=False, L_s=.4)
              for rep in repeats for i, row in enumerate(subset)]
    return target, native


def bank(path, target, native, parameters, threshold, *, eligible=True):
    endpoint_pin = save(path.with_suffix(".rows.json"), native) if native else None
    status = "independently_verified_native_bank" if endpoint_pin else "native_controls_ineligible"
    return save(path, dict(schema=fit.BANK_SCHEMA, status=status,
                task=target["task"], image_ids=target["image_ids"],
                registration=dict(sha256=target["registration_sha256"]), threshold_hz=threshold,
                parameters=parameters, physical_trial_identity=digest(parameters),
                geometry_sha256="c"*64, repeat_ids=sorted({row["repeat"] for row in native}) or [0],
                native_controls_eligible=eligible, endpoints=endpoint_pin))


@pytest.mark.parametrize("task", ["3class", "4class"])
def test_stage_scoring_uses_real_matched_paths_and_sweeps_thresholds(tmp_path, task):
    target, native = fixture(task)
    center = SynapticCircuit()
    candidate = replace(center, w_plus=center.w_plus+.1).to_dict()
    baseline = bank(tmp_path/"reference.json", target, [dict(row, L_s=.55) for row in native],
                    center.to_dict(), 25.)
    eligible = bank(tmp_path/"candidate.json", target, native, candidate, 22.5)
    timeout = bank(tmp_path/"rejected.json", target, [], candidate, 25., eligible=False)
    measured = fit.measure(target, [baseline], [eligible, timeout])
    assert measured["selected"]["threshold_hz"] == 22.5
    assert measured["selected"]["J"] == pytest.approx(0., abs=1e-12)
    assert measured["threshold_results"][1]["J"] is None
    assert fit.next_stage(measured) == "extend_same_repeat_to_100"
    assert all("confidence" not in cell for cell in target["cells"])
    changed_slots = [dict(native[0], slot=999), *native[1:]]
    incompatible = bank(tmp_path/"bad.json", target, changed_slots, candidate, 22.5)
    with pytest.raises(ValueError, match="exactly paired"):
        fit.measure(target, [baseline], [incompatible])


def test_paired_r3_locks_only_after_repeatable_full_training_gain(tmp_path):
    target, native = fixture("3class", fidelity=140, repeats=(0,1,2))
    center = SynapticCircuit()
    baseline = bank(tmp_path/"reference.json", target, [dict(row, L_s=.55) for row in native],
                    center.to_dict(), 25.)
    candidate = bank(tmp_path/"trial.json", target, native, replace(center, w_plus=1.72).to_dict(), 25.)
    result = fit.measure(target, [baseline], [candidate])
    assert result["selected"]["paired_improvement_repeats"] == 3
    assert fit.next_stage(result) == "lock_on_TRAIN_for_R10"


def test_initial_proposals_reserve_distinct_settings_in_approved_bounds():
    center = SynapticCircuit().to_dict()
    first = fit.propose(center, [], [], fidelity=140, count=3)
    next_batch = fit.propose(center, [], first["params"], fidelity=140, count=3)
    assert first["actual_costs_only"] and first["observations"] == 0
    assert len({digest(item) for item in [*first["params"], *next_batch["params"]]}) == 6
    for item in next_batch["params"]:
        assert all(low <= item[key] <= high for key, (low, high) in fit.INITIAL.items())
        assert item["background_scale"] == center["background_scale"]


def test_reference_feedback_passes_actual_fixed_threshold_cost_to_model(tmp_path, monkeypatch):
    target, native = fixture("3class", fidelity=100)
    center = SynapticCircuit().to_dict()
    reference = bank(tmp_path/"reference.json", target, [dict(row, L_s=.55) for row in native], center, 25.)
    other_threshold = bank(tmp_path/"other-threshold.json", target, native, center, 20.)
    candidate = bank(tmp_path/"candidate.json", target, native,
                     replace(SynapticCircuit(), w_plus=1.72).to_dict(), 25.)
    record = fit.measure(target, [reference], [candidate])
    records = [record]
    captured = {}

    def capture(X, Y, banned, *args, **kwargs):
        captured.update(X=X, Y=Y, banned=banned)
        return [np.array([.1, .2, .3, .4])], "captured_without_fit", []

    monkeypatch.setattr(fit, "candidates", capture)
    measured, proposal = advance.propose_with_reference(
        center, records, [], target, [other_threshold, reference], count=1, seed=1800)
    center_unit = fit.coordinates(center, center, fit.INITIAL)
    center_rows = [i for i, row in enumerate(captured["X"]) if np.array_equal(row, center_unit)]
    assert center_rows == [1]
    assert proposal["observations"] == 2
    assert measured["selected"]["threshold_hz"] == 25.
    assert measured["selected"]["J"] == pytest.approx(.75)
    assert captured["Y"][1] == pytest.approx(fit._reward(measured))
    assert captured["Y"][1, 0] == pytest.approx(-.75)
    assert all(abs(delta) < 1e-12 for delta in measured["selected"]["score"]["guard_deltas"].values())
    assert records == [record]

    changed_reference = bank(tmp_path/"changed-reference.json", target, native, center, 25.)
    advance.propose_with_reference(center, records, [], target, [changed_reference], count=1, seed=1800)
    assert captured["Y"][1, 0] == pytest.approx(0., abs=1e-12)


def test_reference_feedback_reserves_known_negative_and_center_settings(tmp_path):
    target, native = fixture("3class", fidelity=100)
    center = SynapticCircuit().to_dict()
    reference = bank(tmp_path/"reference.json", target, native, center, 25.)
    failed_parameters = replace(SynapticCircuit(), w_plus=1.72).to_dict()
    failed = bank(tmp_path/"failed.json", target, [], failed_parameters, 25., eligible=False)
    negative = fit.measure(target, [reference], [failed])
    measured, proposal = advance.propose_with_reference(
        center, [negative], [], target, [reference], count=2, seed=1800)
    assert proposal["observations"] == 1
    for parameters in proposal["params"]:
        unit = fit.coordinates(parameters, center, fit.INITIAL)
        for previous in (center, failed_parameters):
            prior = fit.coordinates(previous, center, fit.INITIAL)
            assert np.linalg.norm(unit-prior) >= .07
    with pytest.raises(ValueError, match="Duplicate R1 circuit measurement"):
        advance.propose_with_reference(center, [measured], [], target, [reference], count=1, seed=1800)


def test_full_execution_reuses_exact_100_image_prefix_objective(tmp_path):
    full_target, all_rows = fixture("3class", fidelity=140)
    target, _ = fixture("3class", fidelity=100)
    allowed = set(target["image_ids"])
    ordered = sorted(all_rows, key=lambda row: (row["index"] not in allowed, row["index"]))
    physical_rows = [dict(row, slot=slot % 20) for slot, row in enumerate(ordered)]
    plan = dict(phase_manifest=dict(batch_prefixes=dict(train100=15, train_full=21)),
        repeats=[dict(seed=1800, batches=[
            [dict(row, expected_slot=row["slot"]) for row in physical_rows[start:start+20]]
            for start in range(0, len(physical_rows), 20)])])
    center = SynapticCircuit().to_dict()
    candidate = replace(SynapticCircuit(), w_plus=1.72).to_dict()
    views, direct = [], []
    for name, parameters, latency in (("reference", center, .45), ("candidate", candidate, .36)):
        rows = [dict(row, L_s=latency+(row["index"] % 7)*.01) for row in physical_rows]
        full_pin = bank(tmp_path / f"{name}-full.json", full_target, rows, parameters, 25.)
        full_bank = fit.checked(full_pin) | dict(phase="train_full")
        full_pin = save(tmp_path / f"{name}-phased-full.json", full_bank)
        identity = full_bank["physical_trial_identity"]
        catalog = {(identity, 1, 140, 25.): (full_pin, full_bank)}
        views.append(advance.measurement_view(catalog, identity, 1, 100, plan, tmp_path / "prefix"))
        direct.append(bank(tmp_path / f"{name}-100.json", target,
                           [row for row in rows if row["index"] in allowed], parameters, 25.))
    derived = fit.measure(target, views[0], views[1])
    expected = fit.measure(target, [direct[0]], [direct[1]])
    assert derived["stage"] == expected["stage"] == 100
    assert derived["stage_target_sha256"] == expected["stage_target_sha256"]
    assert derived["selected"]["J"] == expected["selected"]["J"]
    assert derived["selected"]["metrics"] == expected["selected"]["metrics"]
    assert fit._reward(derived) == fit._reward(expected)
