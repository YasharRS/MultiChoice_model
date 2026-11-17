"""Verify held-curve plotting and trial export with synthetic immutable receipts."""

from dataclasses import replace
import json
import sys

import numpy as np
import pytest

from behavioral.research.roshan_native_protocol import at_threshold, make_protocol
from behavioral.research.wang_accuracy_dt_stage import activity_identity, compact_plan
from decision.synaptic_precision import SynapticCircuit
from tools import deploy_wang_accuracy_dt as deploy
from tools import plot_wang500_held_fit as plot
from tools.final_wang_kaggle_gpu import GEOMETRY_SCHEMA, digest, trial_identity
from tools.propose_final_wang_fit import bind, checked, save


def synthetic_fit(root, task, *, accepted=True, include_confidence=False):
    k = int(task[0])
    classes = [chr(ord("A")+c) for c in range(k)]
    center = SynapticCircuit()
    candidate = replace(center, tau_nmda_ms=111.)
    protocol = make_protocol()
    geometry = dict(schema=GEOMETRY_SCHEMA, task=task, total_neurons=k*1000, center=center.to_dict())
    geometry["geometry_sha256"] = digest(geometry)
    capsule = root / "synthetic_frozen_inputs.bin"
    capsule.write_bytes(b"synthetic binary capsule")
    split = dict(train_sources=[], held_sources=[], train_image_ids=[], held_image_ids=[])
    items = []
    for label in range(k):
        for source in range(36):
            key = "train" if source < 28 else "held"
            source_id = f"{label}/{source}"
            split[f"{key}_sources"].append(source_id)
            for noise in plot.NOISES:
                index = len(items)
                split[f"{key}_image_ids"].append(index)
                items.append(dict(index=index, label=label, source_id=source_id, noise_level=noise))
    registration = save(root/"registration.json", dict(tasks={task: dict(
        geometry=geometry, native_protocol=protocol, split=split, capsule=bind(capsule))}))
    full = [dict(repeat=rep, seed=100+rep, batches=[[
        dict(item, repeat=rep, expected_slot=slot) for slot, item in enumerate(items[i:i+20])]
        for i in range(0, len(items), 20)]) for rep in plot.R10]
    plan = compact_plan(dict(repeats=full, anchors={}), task, split, registration["sha256"])
    plan_pin = save(root/"paired_plan.json", plan)
    preflight = save(root/"preflight.json", dict(registration=registration))
    target = save(root/"train_target.json", dict(classes=classes, noise_levels=plot.NOISES))
    locked = save(root/"train_lock.json", dict(schema=plot.LOCK_SCHEMA, status="train_choice_frozen", task=task,
        registration=registration, preflight=preflight, paired_plan=plan_pin, train_target=target,
        split=split, geometry_sha256=geometry["geometry_sha256"], reference_parameters=center.to_dict(),
        reference_threshold_hz=25., candidate_parameters=candidate.to_dict(), candidate_threshold_hz=22.5,
        DT_offset_s=.14, confidence_in_selection=False, held_human_outcomes_used=False))
    request = save(root/"synthetic_r10_requests.json", dict(task=task, phase="all"))

    def bank(label, instance, threshold):
        parameters = instance.to_dict()
        logical = at_threshold(protocol, threshold)
        return save(root/f"{label}_bank.json", dict(schema=plot.BANK_SCHEMA, status="independently_verified_native_bank",
            native_controls_eligible=True, task=task, phase="all", image_ids=list(range(len(items))),
            registration=registration, paired_plan=plan_pin, repeat_ids=list(plot.R10),
            geometry_sha256=geometry["geometry_sha256"], protocol_sha256=logical["protocol_sha256"],
            parameters=parameters, threshold_hz=threshold, trial_identity=trial_identity(parameters, geometry, logical),
            physical_trial_identity=activity_identity(parameters, geometry, protocol, plan["phase_manifest_sha256"]),
            endpoints=save(root/f"{label}_endpoints.json", []), requests=request))

    groups = [(label, noise) for label in range(k) for noise in plot.NOISES]
    data = {}
    reported = {}
    for arm, accuracy, dt in (("human", .82, .53), ("reference", .73, .58), ("candidate", .80, .54),
                               ("no_image", .25, .56)):
        actual_accuracy = [float(accuracy + .009 * (label - 1) - .025 * n) for label in range(k) for n in range(5)]
        actual_dt = [float(dt + .003*label + .025*n) for label in range(k) for n in range(5)]
        data[arm] = dict(accuracy=table(actual_accuracy, k, plot.BLOCK_LIMITS[arm], .02),
                         DT_s=table(actual_dt, k, plot.BLOCK_LIMITS[arm], .013))
        if arm == "human":
            human_accuracy, human_dt = actual_accuracy, actual_dt
        else:
            reported[arm] = {"conditions": [dict(label=label, noise_level=noise,
                human_accuracy=h, model_accuracy=m, human={"DT": td}, model={"DT": md})
                for (label, noise), h, m, td, md in zip(groups, human_accuracy, actual_accuracy, human_dt, actual_dt,
                                                        strict=True)]}

    report = save(root/"held_accuracy_dt.json", dict(schema=plot.FINAL_SCHEMA,
        status="held_wang_fit_accepted" if accepted else "held_wang_fit_rejected", accepted=accepted,
        task=task, train_lock=locked, actual_repeats=list(plot.R10), held_human_outcomes_used=True,
        training_selection_reopened=False, independent_population_validation=False,
        parameters=candidate.to_dict(), threshold_hz=22.5, DT_offset_s=.14,
        held_stimuli=len(split["held_image_ids"]), held_arms=reported,
        reference=bank("reference", center, 25.), candidate=bank("candidate", candidate, 22.5),
        comparison=dict(J=.73, endpoints_within_pooled_human_margins=dict(accuracy_mae=accepted, DT_mean_mae_s=True),
            matched_reference_choice_guards=dict(accuracy_mae=True), joint_better_than=dict(no_image=True))))

    confidence_pin = None
    if include_confidence:
        choice = save(root/"confidence_choice_lock.json", dict(schema=plot.confidence.CHOICE_SCHEMA,
            train_lock=locked, confidence_used_in_selection=False, parameters=candidate.to_dict(), threshold_hz=22.5,
            held_native_sha256="a"*64))
        map_pin = save(root/"confidence_lock.json", dict(schema=plot.confidence.CONFIDENCE_SCHEMA,
            status="confidence_locked", task=task, choice_lock=choice, map=dict(kind="parametric", theta=[1., 2., 3.])))
        h = [float(70. + label - .5*n) for label in range(k) for n in range(5)]
        c = [None, *[float(65. + label - .5*n) for label in range(k) for n in range(5)][1:]]
        for arm, values in (("human", h), ("candidate", c)):
            data[arm]["confidence"] = table(values, k, plot.BLOCK_LIMITS[arm], 1.05)
        confidence_pin = save(root/"held_confidence.json", dict(schema=plot.confidence.SCORE_SCHEMA,
            task=task, confidence_lock=map_pin, choice_lock=choice, held_native_sha256="a"*64,
            selection_reopened=False, native_choices_modified=False, map_family="parametric",
            held_identity={"image_indices": split["held_image_ids"]}, status="incomplete_held_confidence_cell_coverage",
            summary={"cells": [dict(label=label, noise_level=noise, human_mean=hm, model_mean=cm)
                               for (label, noise), hm, cm in zip(groups, h, c, strict=True)]}))
    curves = save(root/"held_curves.json", dict(schema=plot.CURVES_SCHEMA, task=task, classes=classes,
        noise_levels=plot.NOISES, train_lock=locked, held_accuracy_dt=report, confidence=confidence_pin,
        arms=data, uncertainty=plot.UNCERTAINTY))
    return curves


def table(values, k, blocks, sem):
    by_class = np.asarray(values, dtype=float).reshape(k, 5)
    means = np.concatenate((by_class.mean(axis=0, keepdims=True), by_class))
    present = np.isfinite(means)
    return dict(mean=np.where(present, means, None).tolist(),
        sem=np.where(present & (blocks > 1), sem, None).tolist(), blocks=np.where(present, blocks, 0).tolist())


def test_accepted_fit_releases_plots_and_compatible_r10_trials(tmp_path, monkeypatch):
    source = synthetic_fit(tmp_path, "3class", include_confidence=True)
    destination = tmp_path / "presentation"
    result = checked(plot.export(source["path"], destination, expected_sha256=source["sha256"]))
    assert result["accepted"] and result["status"] == "held_wang_fit_accepted"
    assert result["held_curves"] == source
    assert result["confidence"]["status"] == "incomplete_held_confidence_cell_coverage"
    assert result["threshold_hz"] == 22.5 and result["selected_readout"]["threshold_hz"] == 22.5
    assert result["native_protocol"]["threshold_hz"] == 25.0 and result["geometry"]["total_neurons"] == 3000
    for ref in result["plots"].values():
        path = plot.Path(ref["path"])
        assert path.read_bytes()[:4] == bytes([137])+b"PNG"
        assert bind(path) == ref
    assert set(result["plots"]) == {"accuracy_dt", "confidence"}
    trials = checked(result["native_R10_trials"])
    assert [trial["id"] for trial in trials] == ["reference", "candidate"]
    assert all(trial["repeat_ids"] == list(range(10)) for trial in trials)
    assert trials[1]["parameters"] == result["parameters"] and trials[1]["thresholds_hz"] == [22.5]
    received = {}

    def build(preflight, task, root, **options):
        received.update(preflight=preflight, task=task, **options)
        return "local synthetic package"

    monkeypatch.setattr(deploy, "build", build)
    command = result["local_prepare_argv"]
    monkeypatch.setattr(sys, "argv", [command[2], *command[3:-1], str(tmp_path/"new_local_request")])
    deploy.main()
    assert received["phase"] == "all" and received["trials"] == trials and received["task"] == "3class"


def test_rejected_fit_writes_comparison_but_no_runnable_release(tmp_path):
    source = synthetic_fit(tmp_path, "4class", accepted=False)
    output = tmp_path / "presentation"
    rejected = plot.export(source["path"], output)
    result = checked(rejected)
    assert rejected["path"].endswith("W0_wang500_rejected_setting.json")
    assert not result["accepted"] and result["status"] == "held_wang_fit_rejected"
    assert result["confidence"] == {"status": "unavailable"}
    assert set(result["plots"]) == {"accuracy_dt"}
    assert "native_R10_trials" not in result and "local_prepare_argv" not in result
    assert not list(output.glob("*_trials.json"))


def test_refuses_unsealed_centers_and_impossible_sem(tmp_path):
    source = synthetic_fit(tmp_path, "3class")
    with pytest.raises(ValueError, match="SHA256"):
        plot.load_fit(source["path"], "0"*64)
    other = json.loads(plot.Path(source["path"]).read_text(encoding="utf-8"))
    other["arms"]["candidate"]["DT_s"]["mean"][1][0] += .01
    other["arms"]["candidate"]["DT_s"]["mean"][0][0] += .01 / 3
    edited = save(tmp_path/"edited_held_curves.json", other)
    with pytest.raises(ValueError, match="means disagree"):
        plot.load_fit(edited["path"])
    other = checked(source)
    other["arms"]["human"]["accuracy"]["blocks"][0][0] = 1
    edited_uncertainty = save(tmp_path/"edited_sem.json", other)
    with pytest.raises(ValueError, match="SEM requires"):
        plot.load_fit(edited_uncertainty["path"])
