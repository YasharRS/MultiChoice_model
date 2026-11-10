"""Offline policy tests only: synthetic calibrations; no human/native/remote run."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from behavioral.research import recurrence_interaction_objective as objective
from tools import score_goal37_recurrence_point as scorer
from tools import review_goal37_recurrence_point as reviewer


def fixture(tmp_path, *, worse=False, controls=True, guard_only=False):
    source = tmp_path / "source.json"
    scorer.write_json(source, {})
    base = dict(choice_jsd=.1, accuracy_mae=.1, max_response_bias=.02, tie_fraction=0., timeout_fraction=.01)
    models = dict(reference=base, candidate=dict(base, accuracy_mae=.11) if worse else dict(base))
    margins = dict(choice_jsd=.1, accuracy=.1, DT=.1, RT=.1, C=10.)
    unit = [.25, .75, .5]
    point = dict(parameter_key=objective.key("3class", "source_0", unit), unit_point=unit,
                 trial_index=2, evaluation_key="eval-2", optimizer_identity_sha256="a" * 64)
    reg = dict(nonworse_tolerance=1e-12, source_sha256={}, prior_costs=scorer.bind(source),
               anchors={"3class": dict(measurement=scorer.bind(source), independent_review=scorer.bind(source))})
    ref_objective = dict(status="valid_complete_means", total=.7, choice_component=.7, time_component=.7, confidence_component=.7)
    calibration = dict(objective=ref_objective)
    anchor = dict(measurement=dict(objective=.7, candidate_calibration=scorer.bind(source)), calibration=calibration)
    data = dict(reg=reg, fold=dict(train_signature=objective.SUPPORT["3class"], human_human_margins=margins),
                train=[{}] * 8400, rows=[] if guard_only else [{}] * 420,
                point=point, entry=dict(candidate=dict(circuit=objective.circuit("3class", unit).to_dict()),
                                       native_paths=0 if guard_only else 540),
                endpoint=scorer.bind(source), reference_endpoint=scorer.bind(source), anchor=anchor,
                models=None if guard_only else models, target=type("Target", (), {"matrix": np.zeros((15, 5))})(),
                gate=dict(eligible=controls and not worse,
                          controls_eligible=controls,
                          guards=None if guard_only else {k: models["candidate"][k] <= base[k] + 1e-12 for k in base}))
    return source, data


def calibrator(calls, *, invalid=False):
    def run(train, rows, task, fold, folder, reg, progress):
        calls.append(folder)
        folder.mkdir(parents=True)
        scorer.write_json(folder / "TRAIN_result.json", dict(status="synthetic_no_fit"))
        return dict(result=scorer.bind(folder / "TRAIN_result.json"),
                    objective=dict(status="valid_complete_means", total=None if invalid else .6,
                                   choice_component=.6, time_component=.6, confidence_component=.6))
    return run


def test_signed_original_constraints_and_unknown_metric_rejected():
    ref = dict(choice_jsd=.1, accuracy_mae=.1, max_response_bias=.02, tie_fraction=0., timeout_fraction=.01)
    d = objective.choice_constraint_deltas(dict(candidate=dict(ref, accuracy_mae=.11), reference=ref))
    assert d["accuracy_mae"] > 0 and d["choice_jsd"] == -1e-12
    with pytest.raises(ValueError):
        objective.choice_constraint_deltas(dict(candidate={}, reference=ref))
    with pytest.raises(ValueError):
        objective.choice_constraint_deltas(dict(candidate=dict(ref, choice_jsd=float("nan")), reference=ref))


def test_separate_mean_objective_and_missing_groups_have_no_J():
    raw = dict(choice_jsd=.2, accuracy_mae=.3, DT_mean_mae_s=.2, RT_mean_mae_s=.4, C_mean_mae=10.)
    scales = dict(choice_jsd=.1, accuracy=.1, DT=.1, RT=.2, C=5.)
    assert reviewer.independent_J(raw, scales)["total"] == pytest.approx(6.5 / 3)
    raw["RT_mean_mae_s"] = None
    with pytest.raises(ValueError):
        reviewer.independent_J(raw, scales)


def test_choice_infeasible_native_point_still_measures_finite_J(tmp_path, monkeypatch):
    source, data = fixture(tmp_path, worse=True)
    calls = []
    monkeypatch.setattr(scorer, "prepare", lambda *args: data)
    monkeypatch.setattr(scorer, "calibrate_and_verify", calibrator(calls))
    result = scorer.score(source, source, "3class", "p2", tmp_path / "fit")
    assert result["status"] == "measured_infeasible" and result["objective"] == .6
    assert result["choice_guard_deltas"]["accuracy_mae"] > 0 and not result["choice_feasible"]
    assert len(calls) == 1 and calls[0].name == "candidate"
    assert result["reference_observer_reused"] and result["anchor_objective"] == .7
    assert result["noise_variance"] is None and result["constraint_noise_variances"] is None


def test_guard_only_control_failure_never_fabricates_choices_or_J(tmp_path, monkeypatch):
    source, data = fixture(tmp_path, controls=False, guard_only=True)
    monkeypatch.setattr(scorer, "prepare", lambda *args: data)
    def forbidden(*args):
        raise AssertionError("Invalid controls cannot start report fitting")
    monkeypatch.setattr(scorer, "calibrate_and_verify", forbidden)
    result = scorer.score(source, source, "3class", "p2", tmp_path / "fit")
    assert result["status"] == "native_control_infeasible"
    assert result["objective"] is result["choice_guard_deltas"] is None
    assert result["ownTRAIN_native_paths"] == result["full_presented_native_images"] == 0
    assert not result["observer_fits_started"] and not (tmp_path / "fit/observers").exists()


def test_failed_observer_preserves_signed_constraints_and_failure(tmp_path, monkeypatch):
    source, data = fixture(tmp_path, worse=True)
    monkeypatch.setattr(scorer, "prepare", lambda *args: data)
    def fail(*args):
        raise ValueError("Synthetic nonconverged observer")
    monkeypatch.setattr(scorer, "calibrate_and_verify", fail)
    result = scorer.score(source, source, "3class", "p2", tmp_path / "fit")
    assert result["status"] == "invalid" and result["objective"] is None
    assert result["choice_guard_deltas"]["accuracy_mae"] > 0
    assert result["failure_is_not_a_valid_J"] and result["independent_review_ready"]
    assert objective.bind(result["failure"]["path"]) == result["failure"]


def test_nonfinite_report_never_enters_optimizer_as_score(tmp_path, monkeypatch):
    source, data = fixture(tmp_path)
    monkeypatch.setattr(scorer, "prepare", lambda *args: data)
    monkeypatch.setattr(scorer, "calibrate_and_verify", calibrator([], invalid=True))
    result = scorer.score(source, source, "3class", "p2", tmp_path / "fit")
    assert result["status"] == "invalid" and result["objective"] is None


def test_existing_fit_is_never_overwritten(tmp_path):
    output = tmp_path / "fit"
    output.mkdir()
    with pytest.raises(FileExistsError):
        scorer.score(tmp_path / "missing", tmp_path / "missing", "3class", "p2", output)


def test_independent_review_binds_exact_measurement_before_data_access(tmp_path):
    fits = tmp_path / "fit"
    fits.mkdir()
    reg = tmp_path / "reg.json"
    scorer.write_json(reg, {})
    scorer.write_json(fits / "result.json", dict(schema=objective.RESULT_SCHEMA, registration=dict(path="wrong", sha256="a" * 64)))
    with pytest.raises(ValueError):
        reviewer.review(fits, reg, tmp_path / "review")
    assert not (tmp_path / "review").exists()


def test_legacy_review_must_bind_the_exact_measured_anchor(tmp_path):
    source = tmp_path / "measurement.json"
    scorer.write_json(source, {})
    review = tmp_path / "review.json"
    scorer.write_json(review, dict(schema="independently_replayed_goal33_native_wave_v1", status="verified",
                                   held_human_outcomes_read=False, records=[]))
    with pytest.raises(ValueError):
        objective.reviewed_legacy_record(objective.bind(review), objective.bind(source))


def test_anchor_is_rebased_to_itself_without_refitting(tmp_path, monkeypatch):
    source, d = fixture(tmp_path)
    legacy = dict(d["anchor"]["measurement"], candidate_endpoint=d["endpoint"], native_bank=scorer.bind(source),
                  objective=.7197449455773933)
    old = dict(d, models=dict(candidate=dict(choice_jsd=.1, accuracy_mae=.1, max_response_bias=.02,
                                            tie_fraction=0., timeout_fraction=.01)), endpoint=d["endpoint"])
    monkeypatch.setattr(objective, "load_anchor", lambda *args: dict(reg=d["reg"], measurement=legacy,
                                                                     data=old, calibration=d["anchor"]["calibration"]))
    result = objective.anchor_measurement(source, "3class")
    assert result["objective"] == legacy["objective"]
    assert result["unit_point"] == [.5] * 3 and set(result["choice_guard_deltas"].values()) == {-1e-12}
    assert result["new_fits"] == result["new_native_paths"] == 0
    assert result["noise_variance"] is None


def test_compiler_supersession_reverses_only_exact_compile_hook_AST(tmp_path):
    old = """def run_gpu():
    import brian2 as br
    br.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc = [s for s in br.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc if s not in ('-use_fast_math', '--use_fast_math')]
    model.E.V, model.I.V = e * br.mV, i * br.mV
    model.run()
    br.device.build(directory=str(build), run=False)
    report = dict(passed=True)
"""
    new = """def run_gpu():
    import brian2 as br
    from .cuda_toolchain import configure_brian2cuda, build_with_verified_standard
    compiler_setup = configure_brian2cuda(br)
    model.E.V, model.I.V = e * br.mV, i * br.mV
    model.run()
    build_with_verified_standard(br.device, build, run=False)
    report = dict(passed=True, compiler_setup=compiler_setup)
"""
    old_path, new_path, patch = [tmp_path / n for n in ("old.py", "new.py", "change.patch")]
    old_path.write_text(old)
    new_path.write_text(new)
    patch.write_text("synthetic compile-only fixture")
    native = tmp_path / "native.json"
    scorer.write_json(native, dict(status="independently_verified_negative_TRAIN_control",
                                   CPU_CUDA_and_fixed_parent_controls_replayed=True, held_outcomes_read=False))
    original_reg = tmp_path / "original.json"
    scorer.write_json(original_reg, {})
    source = "decision/protected_kinetic_validation.py"
    audit = dict(schema="goal37_cause_only_source_continuity_v1", status="verified_no_model_or_objective_change",
                 source=source, old_sha256=objective.sha(old_path), new_sha256=objective.sha(new_path),
                 original_registration=objective.bind(original_reg), cause_normalized_AST_equals_original=True,
                 legacy_anchor_results_immutable=True, held_human_outcomes_read=False,
                 old_source=objective.bind(old_path), current_source_copy=objective.bind(new_path),
                 patch=objective.bind(patch), independent_native_replay=objective.bind(native))
    audit_path = tmp_path / "audit.json"
    scorer.write_json(audit_path, audit)
    proof = {k: audit[k] for k in ("source", "old_sha256", "new_sha256")}
    proof["independent_review"] = objective.bind(audit_path)
    objective.verify_technical_supersession(proof, objective.bind(original_reg),
                                            {source: proof["old_sha256"]}, {source: proof["new_sha256"]})
    # Even a freshly hashed receipt cannot authorize a voltage/dynamics edit.
    new_path.write_text(new.replace("e * br.mV", "(e + 1) * br.mV"))
    audit["new_sha256"] = objective.sha(new_path)
    audit["current_source_copy"] = objective.bind(new_path)
    scorer.write_json(audit_path, audit)
    proof["new_sha256"] = audit["new_sha256"]
    proof["independent_review"] = objective.bind(audit_path)
    with pytest.raises(ValueError, match="nontechnical"):
        objective.verify_technical_supersession(proof, objective.bind(original_reg),
                                                {source: proof["old_sha256"]}, {source: proof["new_sha256"]})


def test_proposal_owned_by_exact_frozen_Ax_trial_and_history(tmp_path):
    registration = tmp_path / "reg.json"
    scorer.write_json(registration, {})
    task = "3class"
    unit = [.2, .4, .6]
    identity = dict(task=task, context="source_0", head_sha256=objective.HEADS[task],
                    objective_sha256=objective.sha(registration), support_sha256=objective.SUPPORT[task],
                    anchor_sha256=objective.anchor_signature(task))
    identity_sha = objective.fingerprint(identity)
    parameter_key = objective.key(task, "source_0", unit)
    row = dict(status="pending", unit_point=unit, parameter_key=parameter_key,
               parameters=objective.circuit(task, unit).to_dict(), method="Sobol", trial_index=2,
               evaluation_key=objective.fingerprint(dict(identity_sha256=identity_sha, parameter_key=parameter_key)))
    point = dict(row, optimizer_identity_sha256=identity_sha)
    state_path, history_path = tmp_path / "state.json", tmp_path / "history.json"
    scorer.write_json(state_path, dict(identity=identity, identity_sha256=identity_sha, records=[row]))
    scorer.write_json(history_path, dict(identity=identity, identity_sha256=identity_sha, records=[row],
                                        ax_state_snapshot_binding=objective.bind(state_path)))
    requests = dict(schema="goal37_recurrence_native_candidates_v1", registration=objective.bind(registration),
                    held_human_outcomes_read=False, tasks={task: dict(identity=identity, identity_sha256=identity_sha,
                    candidates=[row], ax_state_binding=objective.bind(state_path), history_binding=objective.bind(history_path))})
    objective.proposal_ownership(requests, task, point, registration)
    for change in ({"trial_index": 3}, {"evaluation_key": "f" * 64}, {"optimizer_identity_sha256": "d" * 64}):
        with pytest.raises(ValueError):
            objective.proposal_ownership(requests, task, dict(point, **change), registration)


def test_independent_review_exports_finite_infeasible_measurement_without_rescuing_it(tmp_path, monkeypatch):
    source, data = fixture(tmp_path, worse=True)
    monkeypatch.setattr(scorer, "prepare", lambda *args: data)
    monkeypatch.setattr(scorer, "calibrate_and_verify", calibrator([]))
    fits = tmp_path / "fit"
    result = scorer.score(source, source, "3class", "p2", fits)
    monkeypatch.setattr(reviewer, "prepare", lambda *args: data)
    raw = dict(choice_jsd=.06, accuracy_mae=.06, DT_mean_mae_s=.06, RT_mean_mae_s=.06, C_mean_mae=6.)
    monkeypatch.setattr(reviewer, "observer_replay", lambda *args: dict(raw=raw))
    proof = reviewer.review(fits, source, tmp_path / "review")
    assert proof["status"] == "verified" and proof["measurement_status"] == "measured_infeasible"
    assert proof["J"] == pytest.approx(.6) and not proof["choice_feasible"]
    exported = objective.read(tmp_path / "review/actual_measurements.json")
    assert exported["measurements"][0]["measurement"] == objective.bind(fits / "result.json")
    assert exported["measurements"][0]["independent_review"] == objective.bind(tmp_path / "review/review.json")
    assert proof["new_fits"] == 0 and not proof["held_human_outcomes_read"]


def test_independent_review_preserves_guard_only_no_J_record(tmp_path, monkeypatch):
    source, data = fixture(tmp_path, controls=False, guard_only=True)
    monkeypatch.setattr(scorer, "prepare", lambda *args: data)
    fits = tmp_path / "fit"
    scorer.score(source, source, "3class", "p2", fits)
    monkeypatch.setattr(reviewer, "prepare", lambda *args: data)
    proof = reviewer.review(fits, source, tmp_path / "review")
    assert proof["J"] is None and proof["choice_guard_deltas"] is None
    assert proof["ownTRAIN_images"] == 0 and not proof["native_controls_eligible"]
