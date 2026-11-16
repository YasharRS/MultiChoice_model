"""Convert independently replayed t11 editor results into local Wang score inputs."""

from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from behavioral.research.final_wang_native import STEPS, load_capsule
from tools import control_final_wang_feedback as feedback
from tools import score_final_wang_additive_dt as objective
from tools.collect_goal38_descriptive_native import write_rows
from tools.final_wang_kaggle_gpu import digest
from tools.prepare_goal47_regional_rates import bind, checked, read, require
from tools.compare_goal38_sensory_reporting import save_new


def rows_for(archive, parameters, plan, reference, input_hz, receipt, tiers):
    rows = {}
    compiled_trial = digest(parameters)
    offset = 0
    for repeat in tiers:
        group = plan[repeat]
        parent = f"wang_fit/native/trials/{compiled_trial}/repeat-{repeat:02d}"
        measured = json.loads(archive.read(f"{parent}/complete.json"))
        require(measured["identity"] == compiled_trial and measured["repeat"] == repeat
                and measured["eligible"] is True, "Missing audited native measurement")
        endpoints = {row["index"]: row for row in measured["rows"]}
        planned_images = sum(map(len, group["batches"]))
        require(len(endpoints) == len(measured["rows"]) == planned_images,
                "Complete planned image coverage required")
        for batch, items in enumerate(group["batches"]):
            for slot, item in enumerate(items):
                key = item["index"], repeat
                old = reference[key]
                actual = endpoints[item["index"]]
                require(key not in rows and all(actual[name] == value for name, value in item.items())
                        and actual["native_seed"] == group["seed"] == old["native_seed"]
                        and actual["slot"] == item["expected_slot"] == old["slot"] == slot
                        and all(actual[name] == old[name] for name in objective.fixed.old.STIMULUS_KEYS),
                        "Editor endpoint changed stimulus or its paired physical stream")
                np.testing.assert_allclose(input_hz[key[0]], old["input_mean_hz"], rtol=0, atol=1e-9)
                setting = dict(old["setting"], id=f"editor-{compiled_trial[:16]}", circuit=parameters)
                ordinal = offset + batch
                rows[key] = dict(old, **{name: actual[name] for name in ("choice", "tie", "timeout", "L_s", "gap_hz")})
                rows[key].update(candidate=setting["id"], setting=setting, batch=ordinal,
                                 physical_native_path=dict(ref=receipt["ref"], version=receipt["version_number"],
                                                           batch=ordinal, slot=slot, seed=group["seed"]),
                                 hosted_batch=dict(member=f"{parent}/batch-{batch:04d}/verified.json",
                                                   local_batch=batch, repeat=repeat),
                                 paired_baseline_native_path=old["physical_native_path"])
        offset += len(group["batches"])
    return rows


def compare(independent, report):
    np.testing.assert_allclose(report["J"], independent["J"], rtol=0, atol=1e-12)
    for key in ("matched_reference_choice_guards", "endpoints_within_pooled_human_margins", "joint_better_than"):
        require(report[key] == independent[key], f"Recomputed pooled {key} changed")
    for name, delta in report["guard_deltas"].items():
        np.testing.assert_allclose(delta, independent["guard_deltas"][name], rtol=0, atol=1e-12)
    for name, arm in report["arms"].items():
        for key, value in arm["metrics"].items():
            np.testing.assert_allclose(value, independent["arms"][name]["metrics"][key], rtol=0, atol=1e-12)


def import_reports(package, inventory, review, registration, t11_reference, output):
    inv, evidence, frozen = (bind(p) for p in (inventory, review, package))
    source, verified = read(checked(inv)), read(checked(evidence))
    saved, = [row for row in source["files"] if row["name"] == "t11_wang_fit_outputs.zip"]
    archive_binding = dict(path=saved["local_path"], sha256=saved["sha256"])
    reference_receipt, cert = feedback.read_t11_certificate(t11_reference)
    args = objective.open_lock(registration)
    lock, _, _, pooled = args
    require(source["ref"].startswith("yasharrshahir/") and source["backup_complete"] is True
            and source["session_status"] == "COMPLETE" and source["version_number"] >= 1
            and saved["backup_status"] == "downloaded" and cert["repeats_per_image"] == 3
            and verified["task"] == "3class" and verified["objective"] == lock["sha256"]
            and frozen["sha256"] == verified["package_sha256"]
            and archive_binding["sha256"] == verified["snapshot_archive_sha256"],
            "Exact terminal t11 backup, replay and objective are required")
    task = "3class"
    spec, identities, _, _ = objective.fixed.pooled_spec(pooled, task)
    reference = objective.fixed.old.reference_rows(spec, identities, task, 3, cert["endpoints"])
    r1, r3 = [], []
    output.mkdir(exist_ok=False)
    with TemporaryDirectory() as temp, ZipFile(checked(frozen)) as bundle, ZipFile(checked(archive_binding)) as archive:
        bundle.extractall(temp)
        job = read(Path(temp) / "base_job.json")
        plan = read(Path(temp) / "paired_plan.json")["repeats"]
        capsule = load_capsule(job, Path(temp))
        duration = np.diff(STEPS) / (STEPS[-1] - STEPS[0])
        input_hz = np.einsum("t,itk->ik", duration, capsule.evidence * capsule.gain)
        for record in verified["measured_reports"]:
            ids = record["repeat_ids"]
            if ids not in ([0], [0, 1, 2]) or not record["actual_native_objective"]:
                continue
            parameters = record["parameters"]
            folder = output / f"{digest(parameters)[:16]}_R{len(ids)}"
            folder.mkdir()
            rows = rows_for(archive, parameters, plan, reference, input_hz, source, ids)
            endpoints = write_rows(folder / "endpoints.jsonl", rows)
            bank = save_new(folder / "bank.json", dict(
                schema="final_wang_hosted_editor_replayed_bank_v1", status="verified", task=task,
                native_controls_eligible=True, repeats_per_image=len(ids), native_data_paths=len(rows),
                physical_parameters=parameters, reference_endpoints=cert["endpoints"], endpoints=endpoints,
                inventory=inv, independent_review=evidence, frozen_package=frozen, remote_archive=archive_binding,
                paired_reference_certificate=reference_receipt, ref=source["ref"], version=source["version_number"],
                physical_batch_numbering="native order within repeat, concatenated across repeats",
            ))
            if len(ids) == 1:
                report = objective.score(*args, task, 1, bank=read(checked(bank)))
                compare(record, report)
                r1.append(save_new(folder / "score.json", dict(report, bank=bank)))
            else:
                proof = feedback.review_R3(registration, checked(bank), folder / "R3_review.json")
                r3.append(proof)
                replay = read(checked(proof))
                compare(record, replay["pooled_score"])
                np.testing.assert_allclose(record["per_repeat_J_delta"],
                    [x["paired_J_delta"] for x in replay["per_repeat_comparisons"]], rtol=0, atol=1e-12)
    require(r1 and r3, "Expected scored R1 and paired R3 editor outcomes")
    return save_new(output / "imported_results.json", dict(
        task=task, objective=lock, r1_scores=r1, paired_r3_reviews=r3,
        remote_submissions=0, used_current_canonical_history=False,
    ))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("package", "inventory", "review", "registration", "t11-reference", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    print(json.dumps(import_reports(**vars(parser.parse_args()))))
