"""Prepare the 500 ms Wang accuracy–DT study from the original source fold."""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from behavioral.research import pooled_observation, pooled_protocol
from behavioral.research.roshan_native_protocol import make_protocol
from decision.synaptic_precision import SynapticCircuit
from tools import score_final_wang_fit as preserved
from tools import score_wang_accuracy_dt as scoring
from tools.final_wang_kaggle_gpu import coverage, digest, native_geometry
from tools.propose_final_wang_fit import bind, checked, require, save


ROOT = Path(__file__).resolve().parents[1]
TASKS = {"3class": 3000, "4class": 4000}
SCHEMA = "wang_accuracy_dt_study_preparation_v1"
BEHAVIOR_FIELDS = (
    "subject_id", "source_id", "noise_level", "true_label_vision", "source_context_valid",
    "choice_vision", "valid_choice", "decision_time_s", "valid_DT",
)


def frozen_inputs(handoff_ref, task):
    item = checked(handoff_ref)["tasks"][task]
    capsule = item["input_capsule"]
    require(bind(capsule["path"]) == capsule, "The original frozen sensory capsule changed")
    with ZipFile(capsule["path"]) as archive:
        manifest = json.loads(archive.read("hosted_manifest.json"))
        require(manifest["task"] == task and manifest["raw_human_records_included"] is False
                and manifest["image_level_human_outcomes_included"] is False,
                "Use the verified frozen sensory capsule")

        def member(name):
            data = archive.read(name)
            require(hashlib.sha256(data).hexdigest() == manifest["files"][name],
                    f"Frozen native input changed: {name}")
            return json.loads(data)

        job = member("base_job.json")
        plan = member("paired_plan.json")
        sensory = job["descriptive_evidence"]["relative_directory"]
        sensory_manifest = member(f"{sensory}/manifest.json")
    require(job["tasks"] == [task] and sensory_manifest["task"] == task
            and sensory_manifest["raw_human_rows_included"] is False
            and manifest["files"][f"{sensory}/manifest.json"] == job["descriptive_evidence"]["manifest_sha256"]
            and manifest["files"][f"{sensory}/evidence.npz"] == sensory_manifest["evidence_sha256"],
            "Native model and original frozen sensory evidence identity differ")
    coverage(plan["repeats"], task)
    return capsule, job, plan, sensory_manifest


def source_split(human, task, spec, fold, plan):
    originals = preserved.verify_human(human, task, spec["classes"])
    train, held = set(fold["train_ids"]), set(fold["validation_ids"])
    require(fold["fold"] == 0 and not train & held and train | held == {row[0] for row in originals.values()},
            "Use the original disjoint source fold with all five noise levels per source")
    rows = [row for row in human if row["source_id"] in train]
    require(len(rows) == fold["train_rows"] and len(human) - len(rows) == fold["validation_rows"]
            and pooled_protocol.training_signature(rows) == fold["train_signature"],
            "The original training split or observed outcomes changed")
    realized = {row["index"]: (row["source_id"], row["noise_level"], row["label"])
                for batch in plan["repeats"][0]["batches"] for row in batch}
    require(originals == realized, "Native stimuli must match every original human image and class")
    train_ids = sorted(i for i, row in originals.items() if row[0] in train)
    held_ids = sorted(i for i, row in originals.items() if row[0] in held)
    require(len(train_ids) == 5 * len(train) and len(held_ids) == 5 * len(held),
            "Every source must contribute all of its noise levels")
    return rows, dict(train_sources=sorted(train), held_sources=sorted(held),
                      train_image_ids=train_ids, held_image_ids=held_ids)


def aggregate_training(task, human_rows, spec, fold, split, registration_sha256):
    # The uploaded object contains neither confidence outcomes nor held human data.
    reduced = [{name: row[name] for name in BEHAVIOR_FIELDS if name in row} for row in human_rows]
    target = pooled_observation.make_target(reduced, len(spec["classes"]), norms=fold["norms"])
    require(np.isfinite(target.matrix).all() and np.isfinite(target.means["DT"]).all()
            and all(np.isnan(target.means[name]).all() for name in ("C", "RT")),
            "All training cells need valid choice and DT with other endpoints excluded")
    cells = [dict(noise_level=noise, label=label, choice=target.matrix[i].tolist(), DT=float(target.means["DT"][i]),
                  valid_observations={name: int(target.counts[name][i]) for name in ("choice", "DT")})
             for i, (noise, label) in enumerate(target.groups)]
    image_ids = split["train_image_ids"]
    return dict(schema=scoring.SCHEMA, scope=scoring.SCOPE, task=task, classes=spec["classes"],
                images=len(image_ids), observations=len(human_rows), image_ids=image_ids,
                noise_levels=sorted({row["noise_level"] for row in cells}), cells=cells,
                margins={"accuracy": fold["accuracy_margin"], "DT": fold["norms"]["DT"]},
                choice_guards=list(scoring.CHOICE_GUARDS), error_keys=scoring.ERROR_KEYS,
                tolerance=scoring.TOLERANCE, DT_offset_s=None, registration_sha256=registration_sha256,
                contains_individual_or_image_level_human_outcomes=False)


def prepare(handoff_path, output, *, positive_control=None, superseded_preflight=None):
    handoff_ref = bind(handoff_path)
    handoff = checked(handoff_ref)
    require(handoff["schema"] == "sized_wang_full_fit_handoff_v1", "Use the previously prepared sized inputs")
    previous_objective = checked(handoff["objective"])
    pooled_ref = previous_objective["pooled_registration"]
    pooled = checked(pooled_ref)
    protocol_ref = pooled["protocol"]
    original_protocol = checked(protocol_ref)
    human_by_task = preserved.trials(pooled["trials"])
    prior = None
    if superseded_preflight is not None:
        prior = bind(superseded_preflight)
        prior_record = checked(prior)
        require(prior_record["schema"] == SCHEMA, "Control revision requires the previous prepared study")
    contexts = {}
    for task, size in TASKS.items():
        capsule, job, plan, sensory = frozen_inputs(handoff_ref, task)
        spec = pooled["tasks"][task]
        fold = original_protocol["tasks"][task]["folds"]["source"][0]
        require(spec["classes"] == original_protocol["tasks"][task]["classes"],
                "Training classes differ from the original protocol")
        rows, split = source_split(human_by_task[task], task, spec, fold, plan)
        # A neutral physical start avoids importing parameters selected by the old confidence cost.
        geometry = dict(schema="sized_wang_native_geometry_v1", task=task, total_neurons=size,
                        center=SynapticCircuit().to_dict())
        geometry["geometry_sha256"] = digest(geometry)
        native_protocol = make_protocol(threshold_hz=25.0, rate_dose="preserve_expected_events",
                                        positive_control=positive_control)
        if prior is not None:
            older = checked(checked(prior)["registration"])["tasks"][task]
            require(older["split"] == split and older["geometry"] == geometry and older["capsule"] == capsule
                    and native_protocol["rate_dose"] == older["native_protocol"]["rate_dose"],
                    "A positive-control revision cannot change the existing task or presented image stream")
        job.update(geometry=geometry, native_protocol=native_protocol)
        require(native_geometry(job, task) == geometry, "Prepared geometry is not supported by the native runner")
        contexts[task] = (spec, fold, rows, job, dict(
            split=split, training_signature=fold["train_signature"], capsule=capsule, sensory=sensory,
            geometry=geometry, native_protocol=native_protocol, reference_policy="fresh_default_circuit"))

    output.mkdir(parents=True, exist_ok=False)
    lock = save(output / "registration.json", dict(schema=SCHEMA, status="prepared_offline",
        source=bind(__file__), scorer=bind(scoring.__file__), sensory_handoff=handoff_ref,
        original_protocol=protocol_ref, pooled_provenance=pooled_ref, objective=scoring.FORMULA,
        threshold_policy="first strict crossing; initial 25 Hz; select with training accuracy and DT",
        DT_calibration="one empirical additive offset from the fresh reference on TRAIN only",
        confidence_in_cost=False, confidence_selection="inner source TRAIN validation after circuit and threshold lock",
        held_scope="original source_0 holdout reused in an adaptive historical project",
        superseded_preflight=prior, control_revision=positive_control,
        tasks={task: values[-1] for task, values in contexts.items()}))

    files = {}
    for task, (spec, fold, rows, job, saved) in contexts.items():
        directory = output / task
        directory.mkdir()
        target = aggregate_training(task, rows, spec, fold, saved["split"], lock["sha256"])
        scoring.checked_target(target, allow_uncalibrated=True)
        files[task] = dict(train_target=save(directory / "train_target.json", target),
                           native_job=save(directory / "base_job.json", job),
                           train_images=target["images"], held_images=len(saved["split"]["held_image_ids"]))
    return save(output / "preflight.json", dict(schema=SCHEMA, status="new_protocol_prepared_locally",
        registration=lock, files=files, optimizer_stage="requires fresh reference outcomes",
        native_executions=0, remote_submissions=0, accepted_fits=0))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--handoff", dest="handoff_path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--positive-control", choices=("preferred_240_hz_rivals_40_hz",))
    parser.add_argument("--superseded-preflight", type=Path)
    print(prepare(**vars(parser.parse_args())))
