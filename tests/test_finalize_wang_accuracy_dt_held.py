from dataclasses import replace

import pytest

from behavioral.research.wang_accuracy_dt_stage import compact_plan, phase_batches
from decision.synaptic_precision import SynapticCircuit
from tools import finalize_wang_accuracy_dt_held as final
from tools import plan_wang_accuracy_dt_search as search
from tools import score_wang_accuracy_dt as scoring
from tools.final_wang_kaggle_gpu import digest
from tools.prepare_wang_accuracy_dt_study import aggregate_training
from tools.propose_final_wang_fit import checked, save


NOISES = [.68, .74, .80, .86, .92]
CLASSES = ["A", "B", "C"]


def fixture(root):
    task = "3class"
    params = SynapticCircuit()
    candidate = replace(params, tau_nmda_ms=111.)
    geometry = dict(total_neurons=3000, geometry_sha256="f"*64, center=params.to_dict())
    items, human = [], []
    split = dict(train_image_ids=[], held_image_ids=[], train_sources=[], held_sources=[])
    for label, name in enumerate(CLASSES):
        for source in range(36):
            stage = "train" if source < 28 else "held"
            source_id = f"{name}/{source}"
            split[f"{stage}_sources"].append(source_id)
            for noise in NOISES:
                index = len(items)
                readout = dict(index=index, source_id=source_id, label=label, noise_level=noise)
                items.append(readout)
                split[f"{stage}_image_ids"].append(index)
                delay = .6 if stage == "train" else .7
                human.extend(dict(task=task, vision_sample_index=index, subject_id=str(person),
                    trial_id=f"person{person}-image{index}", source_id=source_id, noise_level=noise,
                    true_label_vision=label, choice_vision=label, decision_time_s=delay,
                    confidence_0_100=80. if stage == "train" else 70.+source/8.,
                    valid_DT=True, valid_choice=True, valid_C=True, source_context_valid=True)
                    for person in range(20))
    nested = []
    for rep in final.R10:
        fresh = [dict(row, repeat=rep, expected_slot=i%20) for i, row in enumerate(items)]
        nested.append(dict(repeat=rep, seed=10+rep, batches=[fresh[i:i+20] for i in range(0,len(fresh),20)]))
    ref = save(root/"reg.json", dict(pooled_provenance=save(root/"pool.json", {"trials":{"unused":True}}), tasks={task:{
        "split": split, "geometry":geometry, "native_protocol":{"threshold_hz":25.}}}))
    train_ids = set(split["train_image_ids"])
    training = [row for row in human if row["vision_sample_index"] in train_ids]
    full = aggregate_training(task, training, {"classes":CLASSES},
        {"accuracy_margin":.10, "norms":dict(DT=.11, RT=1., C=1., choice_jsd=1.)}, split, ref["sha256"])
    target = save(root/"target.json", full)
    preflight = save(root/"preflight.json", dict(registration=ref, files={task:{"train_target":target}}))
    phases = compact_plan(dict(repeats=nested, anchors=[]), task, split, ref["sha256"])
    plan = save(root/"plan.json", phases)

    def emit(name, physical, phase, repeats, time):
        n = phase_batches(phases, phase)
        rows = [dict(row, native_seed=rep["seed"], slot=row["expected_slot"], total_neurons=3000,
                    geometry_sha256=geometry["geometry_sha256"], choice=row["label"], tie=False, timeout=False,
                    L_s=time(row), gap_hz=float(row["label"]+1))
                for rep in phases["repeats"][:repeats] for batch in rep["batches"][:n] for row in batch]
        allowed = sorted(row["index"] for row in rows if row["repeat"] == 0)
        pin = save(root/f"{name}.json", dict(schema=search.BANK_SCHEMA, status="independently_verified_native_bank",
                    task=task, phase=phase, paired_plan=plan, registration=ref,
                    parameters=physical.to_dict(), threshold_hz=25., repeat_ids=list(range(repeats)),
                    image_ids=allowed, geometry_sha256=geometry["geometry_sha256"],
                    native_controls_eligible=True, physical_trial_identity=digest(physical.to_dict()),
                    endpoints=save(root/f"{name}-rows.json", rows)))
        return pin, rows

    ref_time = lambda row: .42 if row["noise_level"] > .8 else .34
    stage_ref, stage_rows = emit("train_ref", params, "train_full", 3, ref_time)
    offset = scoring.calibrate_dt_aggregate(full, [row for row in stage_rows if row["repeat"] == 0])
    candidate_time = lambda row: (.6 if row["index"] in train_ids else .7)-offset
    stage_fit, _ = emit("train_fit", candidate, "train_full", 3, candidate_time)
    train_target = search.make_stage_target(full, [row for row in items if row["index"] in train_ids],
                                            human, dt_offset_s=offset)
    stage_target = save(root/"stage_target.json", train_target)
    nominal = search.measure(train_target, [stage_ref], [stage_fit])
    training_measure = save(root/"training_measure.json", nominal)
    freeze = final.freeze(preflight, task, plan, stage_target, training_measure, root/"frozen.json")
    ref_r10, _ = emit("all_ref", params, "all", 10, ref_time)
    fit_r10, _ = emit("all_fit", candidate, "all", 10, candidate_time)
    return task, human, freeze, ref_r10, fit_r10


def test_held_r10_uses_original_training_no_image_control_and_cannot_reopen(tmp_path, monkeypatch):
    task, human, lock, reference, candidate = fixture(tmp_path)
    published = tmp_path/"out"
    monkeypatch.setattr(final, "trials", lambda _: {task:human})
    pin = final.evaluate(lock, reference, candidate, published, fit_confidence=False)
    result = checked(pin)
    assert result["accepted"] and result["status"] == "held_wang_fit_accepted"
    assert result["held_stimuli"] == 120 and result["observed_held_rows"] == 2400
    assert result["held_arms"]["candidate"]["metrics"]["DT_mean_mae_s"] == pytest.approx(0, abs=1e-12)
    for row in result["held_arms"]["no_image"]["conditions"]:
        assert row["model"]["DT"] == pytest.approx(.6)
        assert row["human"]["DT"] == pytest.approx(.7)
    monkeypatch.setattr(final, "trials", lambda _: pytest.fail("Held responses must not be read again"))
    assert final.evaluate(lock, reference, candidate, published, fit_confidence=False) == pin
    with pytest.raises(ValueError, match="exact frozen circuits"):
        final.evaluate(lock, candidate, candidate, published, fit_confidence=False)


def test_confidence_pairing_controls_class_noise_only():
    samples = []
    for label in range(3):
        for source in range(5):
            for n, noise in enumerate(NOISES):
                samples.append(dict(label=label, source_id=f"{label}/{source}", noise_level=noise,
                    human_mean=label*20+n*8+source, model_mean=15+label*9+n*2+source))
    report = final.confidence_conditional(samples)
    assert report["correlation"] == pytest.approx(1.)
    assert report["permutation_p_value"] <= .002 and report["complete_sources"] == 15
    for row in samples:
        row["model_mean"] = row["noise_level"]
    result = final.confidence_conditional(samples)
    assert result["status"] == "zero_residual_variance"

def test_reference_can_be_selected_and_identical_plan_bytes_can_use_another_path(tmp_path, monkeypatch):
    task, human, existing, reference, _ = fixture(tmp_path)
    profile = checked(existing)
    center = final.freeze_reference(profile["preflight"], task, profile["paired_plan"],
                                    profile["train_target"], profile["reference_R3"], tmp_path/"ref_frozen.json")
    assert checked(center)["reference_parameters"] == checked(center)["candidate_parameters"]
    from shutil import copyfile
    from tools.propose_final_wang_fit import bind
    copied_plan = tmp_path/"copied_plan.json"
    copyfile(profile["paired_plan"]["path"], copied_plan)
    received = checked(reference)
    received["paired_plan"] = bind(copied_plan)
    same = save(tmp_path/"matching_ref_receipt.json", received)
    monkeypatch.setattr(final, "trials", lambda _: {task:human})
    report = checked(final.evaluate(center, same, same, tmp_path/"ref_eval", fit_confidence=False))
    assert report["accepted"] and report["reference"] == report["candidate"]
