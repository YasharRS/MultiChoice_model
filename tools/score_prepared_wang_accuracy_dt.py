"""Score the revised TRAIN study and seal a circuit before confidence fitting."""

from argparse import ArgumentParser
from pathlib import Path
from zipfile import ZipFile
import json

from behavioral.research.roshan_native_protocol import make_protocol
from tools import fit_postlock_wang_confidence as confidence
from tools import score_wang_accuracy_dt as scorer
from tools.final_wang_kaggle_gpu import coverage, native_tags, trial_identity
from tools.prepare_wang_accuracy_dt_study import SCHEMA
from tools.propose_final_wang_fit import bind, checked, circuit, require, save
from tools.sized_wang_hosted_entry import verify_rows


BANK_SCHEMA = "verified_wang_accuracy_dt_native_bank_v1"
R10 = tuple(range(10))


def training_bank(reference, registration, task, base, streams):
    bank = checked(reference)
    protocol = make_protocol(threshold_hz=bank["threshold_hz"], rate_dose=base["native_protocol"]["rate_dose"])
    parameters = circuit(bank["parameters"]).to_dict()
    require(bank["schema"] == BANK_SCHEMA and bank["status"] == "independently_verified_native_bank"
            and bank["task"] == task and bank["registration"] == registration
            and bank["native_controls_eligible"] is True and tuple(bank["repeat_ids"]) == R10
            and bank["geometry_sha256"] == base["geometry"]["geometry_sha256"]
            and bank["protocol_sha256"] == protocol["protocol_sha256"]
            and bank["trial_identity"] == trial_identity(parameters, base["geometry"], protocol),
            "Require one independently verified R10 bank from the registered physical protocol")
    rows = verify_rows(checked(bank["endpoints"]), streams, base["geometry"], R10)
    tags = native_tags(base["geometry"], protocol)
    require(all(all(row.get(key) == value for key, value in tags.items()) for row in rows),
            "Native endpoint protocol identity changed")
    allowed = set(base["split"]["train_image_ids"])
    training = [row for row in rows if row["index"] in allowed]
    held_digest = confidence.native_signature([row for row in rows if row["index"] not in allowed])
    return bank, training, held_digest


def run(preflight, task, reference, candidates, output):
    preparation = checked(bind(preflight))
    require(preparation["schema"] == SCHEMA and preparation["status"] == "new_protocol_prepared_locally",
            "Use the prepared accuracy and DT protocol")
    registration = preparation["registration"]
    base = checked(registration)["tasks"][task]
    target = checked(preparation["files"][task]["train_target"])
    require(target["registration_sha256"] == registration["sha256"] and target["task"] == task
            and target["image_ids"] == base["split"]["train_image_ids"],
            "Training target changed its registered source split")
    capsule = base["capsule"]
    require(bind(capsule["path"]) == capsule, "Original paired stimulus and stream capsule changed")
    with ZipFile(capsule["path"]) as archive:
        plan = json.loads(archive.read("paired_plan.json"))["repeats"]
    coverage(plan, task)
    streams = {(rep["repeat"], item["index"]): (item, rep["seed"])
               for rep in plan for batch in rep["batches"] for item in batch}
    reference_pin = bind(reference)
    center, rows, center_held = training_bank(reference_pin, registration, task, base, streams)
    require(center["parameters"] == base["geometry"]["center"]
            and center["threshold_hz"] == base["native_protocol"]["threshold_hz"],
            "DT alignment must start from the registered fresh reference")
    target["DT_offset_s"] = scorer.calibrate_dt_aggregate(target, [row for row in rows if row["repeat"] == 0])
    target["reference_arms"] = {"10": scorer.native_arm(target, rows, R10)}
    reference_score = scorer.score_reference(target, 10)
    records, winning = [], []
    if reference_score["reference_acceptance_thresholds_met"]:
        winning.append((reference_score["J"], False, center, rows, reference_pin, center_held))
    for source in candidates:
        pin = bind(source)
        candidate, training, held_digest = training_bank(pin, registration, task, base, streams)
        outcome = scorer.score(target, training, 10)
        records.append(dict(bank=pin, trial_identity=candidate["trial_identity"], score=outcome))
        if outcome["pooled_fit_accepted"]:
            winning.append((outcome["J"], True, candidate, training, pin, held_digest))

    output.mkdir(parents=True, exist_ok=False)
    report = save(output / "train_accuracy_DT_scores.json", dict(
        registration=registration, task=task, DT_offset_s=target["DT_offset_s"],
        reference=reference_pin, reference_score=reference_score, candidates=records,
        held_human_outcomes_used=False, confidence_used_in_selection=False))
    if not winning:
        return dict(status="no_train_candidate_passed", training_scores=report)
    _, _, selected, training, source, held_digest = min(
        winning, key=lambda row: (row[0], row[1], row[2]["trial_identity"]))
    lock = save(output / "choice_lock.json", dict(schema=confidence.CHOICE_SCHEMA, task=task,
        status="train_wang_choice_locked", objective="accuracy_and_DT", confidence_used_in_selection=False,
        split=base["split"], parameters=selected["parameters"], threshold_hz=selected["threshold_hz"],
        native_protocol_sha256=selected["protocol_sha256"], evidence=source, training_scores=report,
        train_native_sha256=confidence.native_signature(training), held_native_sha256=held_digest))
    return dict(status="train_wang_choice_locked", training_scores=report, choice_lock=lock)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--preflight", type=Path, required=True)
    cli.add_argument("--task", choices=("3class", "4class"), required=True)
    cli.add_argument("--reference", type=Path, required=True)
    cli.add_argument("--candidates", nargs="*", type=Path, default=[])
    cli.add_argument("--output", type=Path, required=True)
    print(run(**vars(cli.parse_args())))
